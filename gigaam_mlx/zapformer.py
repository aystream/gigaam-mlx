"""GigaAM v4 & Multilingual-v2 — Zapformer encoder (full-context + streaming) + CTC/RNNT on Apple MLX."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .audio import HOP_LENGTH, SAMPLE_RATE, WIN_LENGTH, compute_mel
from .language import (
    MULTILINGUAL_V2_LANGUAGES,
    LanguageEmbedding,
    LanguageFiLM,
    LanguageLateFusion,
    LanguageSpec,
)
from .model import (
    CTCHead,
    RNNTDecoder,
    RNNTJoint,
    ctc_greedy_decode,
    ctc_greedy_decode_batch,
    ctc_greedy_decode_step_with_frames,
    rnnt_greedy_decode,
    rnnt_greedy_decode_batch,
    rnnt_greedy_decode_step_with_frames,
)
from .timestamps import frames_to_words, token_to_piece

# Exact 145-character e2e CTC vocabulary from ai-sage/GigaAM-v4 (ctc/config.json)
V4_E2E_CTC_VOCAB: List[str] = [
    " ", "!", '"', "%", "&", "'", "+", ",", "-", ".", "/",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "?",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "°", "Ё", "А", "Б", "В", "Г", "Д", "Е", "Ж", "З", "И", "Й", "К",
    "Л", "М", "Н", "О", "П", "Р", "С", "Т", "У", "Ф", "Х", "Ц", "Ч",
    "Ш", "Щ", "Ъ", "Ы", "Ь", "Э", "Ю", "Я", "а", "б", "в", "г", "д",
    "е", "ж", "з", "и", "й", "к", "л", "м", "н", "о", "п", "р", "с",
    "т", "у", "ф", "х", "ц", "ч", "ш", "щ", "ъ", "ы", "ь", "э", "ю",
    "я", "ё", "—", "№",
]

V4_CTC_CLASSES = len(V4_E2E_CTC_VOCAB) + 1  # 146 (blank = 145)
V4_RNNT_CLASSES = 1025  # blank = 1024

STREAMING_CONTEXTS_MS = (160, 320, 640)
STREAMING_LEFT_CONTEXT = 32
FRAME_SHIFT_MS = 40  # 16000 Hz / 160 hop / 4x subsampling = 25 fps -> 40 ms/frame


class CharTokenizer:
    """Character-level tokenizer duck-type compatible with SentencePieceProcessor."""

    def __init__(self, vocab: Sequence[str] = V4_E2E_CTC_VOCAB):
        self.vocab = list(vocab)

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self.vocab[tok] for tok in token_ids if 0 <= tok < len(self.vocab))

    def id_to_str(self, token_id: int) -> str:
        return self.vocab[token_id]

    def __len__(self) -> int:
        return len(self.vocab)


# ── Zapformer Activations, Norms, Projections & Interleaved RoPE ──

def swish_l(x: mx.array) -> mx.array:
    return (
        nn.silu(0.639521598815918 * x - 2.087040662765503)
        - 0.021007252857089043 * x
        + 0.2303316444158554
    )


def swish_r(x: mx.array) -> mx.array:
    return (
        nn.silu(0.683202862739563 * x - 0.31602001190185547)
        - 0.012898006476461887 * x
        + 0.133248575988922
    )


def _zap_activation(name: str, variant: str = "r") -> Callable[[mx.array], mx.array]:
    if name.lower() == "silu":
        return nn.silu
    return swish_l if variant == "l" else swish_r


class RMSNorm(nn.Module):
    """Per-feature RMSNorm matching PyTorch RMSNormTorch."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class ScalarRmsNorm(nn.Module):
    """Scalar-parameterized RMSNorm matching PyTorch RmsNorm (encoder out_norm)."""

    def __init__(self):
        super().__init__()
        self.scale = mx.array(0.2)
        self.eps = mx.array(0.1)

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        eps = self.eps.astype(mx.float32)
        scale = self.scale.astype(mx.float32)
        x_sq = mx.mean(x_f * x_f, axis=-1, keepdims=True) + eps * eps
        return (x_f * (scale * mx.rsqrt(x_sq))).astype(x.dtype)


class OrthogonalLinear(nn.Module):
    """Scaled linear layer reused in forward and transposed bypass paths."""

    def __init__(self, in_channels: int, out_channels: int, weight_rms: float = 0.3):
        super().__init__()
        self.weight = mx.zeros((out_channels, in_channels))
        self.weight_scale = (in_channels ** -0.5) / weight_rms

    def __call__(self, x: mx.array, transpose: bool = False) -> mx.array:
        weight = self.weight * self.weight_scale
        return x @ weight if transpose else x @ weight.T


_ROPE_CACHE: dict[Tuple[int, float], Tuple[mx.array, mx.array]] = {}


def create_zapformer_rope(
    length: int, dim: int = 32, base: float = 10000.0
) -> Tuple[mx.array, mx.array]:
    """Return cached F16-rounded interleaved RoPE tables (cos, sin) of shape (1, 1, length, dim // 2)."""
    key = (dim, base)
    cached = _ROPE_CACHE.get(key)
    if cached is None or cached[0].shape[2] < length:
        alloc_len = max(length, 2048 if cached is None else cached[0].shape[2] * 2)
        inv_freq = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        t = mx.arange(alloc_len, dtype=mx.float32)
        freqs = mx.outer(t, inv_freq)
        # Round through float16 to match ai-sage/GigaAM-v4 checkpoint rope_bank tables
        cos = mx.cos(freqs).astype(mx.float16).astype(mx.float32)[None, None, :, :]
        sin = mx.sin(freqs).astype(mx.float16).astype(mx.float32)[None, None, :, :]
        mx.eval(cos, sin)
        cached = (cos, sin)
        _ROPE_CACHE[key] = cached
    return cached[0][:, :, :length, :], cached[1][:, :, :length, :]


def apply_zapformer_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply interleaved RoPE to tensor of shape (B, H, S, D)."""
    B, H, S, D = x.shape
    c = cos[:, :, :S, :].astype(x.dtype)
    s = sin[:, :, :S, :].astype(x.dtype)
    x_pair = x.reshape(B, H, S, D // 2, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return mx.stack([y0, y1], axis=-1).reshape(B, H, S, D)


# ── Zapformer Streaming Cache States ─────────────────────────────

@dataclass
class ZapformerLayerStreamState:
    query: Optional[mx.array] = None
    value: Optional[mx.array] = None
    mean: Optional[mx.array] = None
    convolution: Optional[mx.array] = None

    def arrays(self) -> List[mx.array]:
        return [x for x in (self.query, self.value, self.mean, self.convolution) if x is not None]


@dataclass
class ZapformerStreamState:
    chunk_size: int
    left_context: int = STREAMING_LEFT_CONTEXT
    position: int = 0
    pending: Optional[mx.array] = None
    frontend: List[mx.array] = field(default_factory=list)
    layers: List[ZapformerLayerStreamState] = field(default_factory=list)


# ── Zapformer Frontend & Layer Blocks ────────────────────────────

class ZapformerConvNeXt(nn.Module):
    """Causal 2D ConvNeXt block operating on NHWC tensors."""

    def __init__(self, channels: int = 64, activation: str = "silu"):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(channels, channels, kernel_size=3, groups=channels, padding=0)
        self.pointwise_conv1 = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.pointwise_conv2 = nn.Conv2d(channels * 3, channels, kernel_size=1)
        self._act = _zap_activation(activation, "l")

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        x = mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)])
        x = self.depthwise_conv(x)
        x = self._act(self.pointwise_conv1(x))
        return residual + self.pointwise_conv2(x)

    def stream_forward(self, x: mx.array, past: mx.array) -> mx.array:
        joined = mx.concatenate([past, x], axis=1)
        y = self.depthwise_conv(mx.pad(joined, [(0, 0), (0, 0), (1, 1), (0, 0)]))
        y = self._act(self.pointwise_conv1(y))
        return x + self.pointwise_conv2(y)


class ZapformerFrontend(nn.Module):
    """Causal 2D Conv + ConvNeXt 4x time-frequency subsampling frontend."""

    def __init__(
        self,
        feat_in: int = 64,
        dim: int = 768,
        channels: Tuple[int, int, int] = (16, 32, 64),
        activation: str = "silu",
    ):
        super().__init__()
        c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=(1, 0))
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=(1, 0))
        self.convnext = ZapformerConvNeXt(c3, activation=activation)
        freq_out = ((feat_in - 1) // 2 - 1) // 2
        self.out = nn.Linear(c3 * freq_out, dim)
        self._act = _zap_activation(activation, "r")

    def _flatten_nhwc(self, x: mx.array) -> mx.array:
        B, T, F, C = x.shape
        return mx.transpose(x, (0, 1, 3, 2)).reshape(B, T, C * F)

    def __call__(
        self, x: mx.array, lengths: Optional[mx.array] = None
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        if lengths is None:
            x = mx.expand_dims(x, axis=-1)  # (B, T, 64, 1)
            x = self._act(self.conv1(mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)])))
            x = self._act(self.conv2(x))
            x = self._act(self.conv3(x))
            x = self.convnext(x)
            x = self._flatten_nhwc(x)
            return self.out(x), x.shape[1]

        cur_len = mx.maximum(lengths.astype(mx.int32), 0)
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = mx.expand_dims(x * valid[..., None].astype(x.dtype), axis=-1)

        x = self._act(self.conv1(mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)])))
        x = x * valid[:, :, None, None].astype(x.dtype)

        x = self._act(self.conv2(x))
        cur_len = (cur_len + 1) // 2
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = x * valid[:, :, None, None].astype(x.dtype)

        x = self._act(self.conv3(x))
        cur_len = (cur_len + 1) // 2
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = x * valid[:, :, None, None].astype(x.dtype)

        x = self.convnext(x)
        x = self._flatten_nhwc(x)
        return self.out(x) * valid[..., None].astype(x.dtype), cur_len

    def stream_forward(
        self, x: mx.array, length: int, state: ZapformerStreamState
    ) -> Tuple[mx.array, int]:
        valid = mx.arange(x.shape[1]) < length
        x = (x * valid[None, :, None].astype(x.dtype))[..., None]
        L = length
        caches: List[mx.array] = []

        for i, conv in enumerate((self.conv1, self.conv2, self.conv3)):
            ctx = 2 if i == 0 else 1
            past = (
                state.frontend[i]
                if state.frontend
                else mx.zeros((1, ctx, x.shape[2], x.shape[3]), dtype=x.dtype)
            )
            joined = mx.concatenate([past, x], axis=1)
            caches.append(joined[:, L : L + ctx, :, :])

            if i == 0:
                x = conv(mx.pad(joined, [(0, 0), (0, 0), (1, 1), (0, 0)]))
            else:
                # Past frame replaces PyTorch's temporal padding=1; keep spatial padding=0.
                x = mx.conv2d(joined, conv.weight, stride=(2, 2), padding=(0, 0)) + conv.bias
            x = self._act(x)
            if i > 0:
                L = (L + 1) // 2
            valid = mx.arange(x.shape[1]) < L
            x = x * valid[None, :, None, None].astype(x.dtype)

        past_cn = (
            state.frontend[3]
            if state.frontend
            else mx.zeros((1, 2, x.shape[2], x.shape[3]), dtype=x.dtype)
        )
        joined_cn = mx.concatenate([past_cn, x], axis=1)
        caches.append(joined_cn[:, L : L + 2, :, :])
        x = self.convnext.stream_forward(x, past_cn)
        state.frontend = caches

        x = self.out(self._flatten_nhwc(x)) * valid[None, :, None].astype(x.dtype)
        return x, L


class ZapformerFeedForward(nn.Module):
    def __init__(self, dim: int, multiple: int, activation: str = "silu"):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * multiple)
        self.out_proj = nn.Linear(dim * multiple, dim)
        self._act = _zap_activation(activation, "r")

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_proj(self._act(self.in_proj(x)))


class ZapformerAttention(nn.Module):
    """Gated multi-head self-attention with RMSNorm + interleaved RoPE on Q/K."""

    def __init__(self, dim: int, heads: int, qdim: int = 32, vdim: int = 32):
        super().__init__()
        self.heads = heads
        self.qdim = qdim
        self.vdim = vdim
        self.scale = qdim ** -0.5
        self.in_norm = RMSNorm(dim)
        self.qk_in_proj = nn.Linear(dim, 2 * heads * qdim)
        self.vg_in_proj = nn.Linear(dim, 3 * heads * vdim)
        self.out_proj = nn.Linear(heads * vdim, dim)

    def __call__(
        self,
        x_qk: mx.array,
        x_vg: mx.array,
        cos: mx.array,
        sin: mx.array,
        attn_mask: Optional[mx.array] = None,
        offset: int = 0,
        all_masked: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, _ = x_qk.shape
        q, k = mx.split(self.qk_in_proj(self.in_norm(x_qk)), 2, axis=-1)
        q = apply_zapformer_rope(
            q.reshape(B, T, self.heads, self.qdim).transpose(0, 2, 1, 3), cos, sin
        )
        k = apply_zapformer_rope(
            k.reshape(B, T, self.heads, self.qdim).transpose(0, 2, 1, 3), cos, sin
        )

        v, gate_in, gate_out = mx.split(self.vg_in_proj(x_vg), 3, axis=-1)
        v = (v * mx.sigmoid(gate_in)).reshape(B, T, self.heads, self.vdim).transpose(0, 2, 1, 3)

        q_slice = q[:, :, offset:, :]
        if all_masked is not None:
            q_slice = mx.where(all_masked, 0.0, q_slice)
            if attn_mask is not None:
                attn_mask = attn_mask | all_masked

        out = mx.fast.scaled_dot_product_attention(
            q_slice, k, v, scale=self.scale, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, T - offset, self.heads * self.vdim)
        return self.out_proj(out * mx.sigmoid(gate_out[:, offset:, :]))


class ZapformerConvolution(nn.Module):
    """Depthwise Conv1d + context-weighted mean pooling + gated activation projection."""

    def __init__(self, dim: int, kernel: int = 5, activation: str = "silu"):
        super().__init__()
        self.radius = (kernel - 1) // 2
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = nn.Conv1d(
            dim, dim, kernel_size=kernel, padding=self.radius, groups=dim
        )
        self.weighted_mean_weights = mx.zeros((dim,))
        self.out_proj = nn.Linear(dim, dim)
        self._act = _zap_activation(activation, "r")

    def __call__(self, x: mx.array, valid: mx.array) -> mx.array:
        x, gate = mx.split(self.in_proj(x), 2, axis=-1)
        x = x * valid[..., None].astype(x.dtype)

        valid_f = valid.astype(mx.float32)
        denom = mx.maximum(mx.sum(valid_f, axis=1, keepdims=True), 1.0)[..., None]
        mean = (
            mx.sum(x.astype(mx.float32), axis=1, keepdims=True) / denom
        ).astype(x.dtype) * self.weighted_mean_weights

        y = self.depthwise_conv(x)
        return self.out_proj(self._act((y + mean) * mx.sigmoid(gate)))

    def stream_forward(
        self,
        x: mx.array,
        valid: mx.array,
        context: mx.array,
        cache: ZapformerLayerStreamState,
        cache_len: int,
        conv_chunk: int,
        position: int,
    ) -> mx.array:
        x, gate = mx.split(self.in_proj(x), 2, axis=-1)
        x = x * valid[..., None].astype(x.dtype)

        history = x if cache.mean is None else mx.concatenate([cache.mean, x], axis=1)
        cache.mean = history[:, -cache_len:, :] if cache_len else history[:, :0, :]

        ctx_f = context.astype(mx.float32)
        denom = mx.maximum(mx.sum(ctx_f, axis=-1, keepdims=True), 1.0)
        mean = ((ctx_f @ history.astype(mx.float32)) / denom).astype(x.dtype) * self.weighted_mean_weights

        radius = self.radius
        T_s = x.shape[1]
        past = (
            cache.convolution
            if cache.convolution is not None
            else mx.zeros((1, radius, x.shape[-1]), dtype=x.dtype)
        )
        joined = mx.concatenate([past, x], axis=1)
        cache.convolution = joined[:, -radius:, :] if radius else joined[:, :0, :]

        w = self.depthwise_conv.weight  # (C, K, 1)
        y = mx.conv1d(joined, w[:, : radius + 1, :], groups=x.shape[-1]) + self.depthwise_conv.bias
        padded = mx.concatenate([x, mx.zeros((1, radius, x.shape[-1]), dtype=x.dtype)], axis=1)
        phase = (position + mx.arange(T_s)) % conv_chunk
        for j in range(1, radius + 1):
            visible = (phase + j < conv_chunk).astype(x.dtype)[None, :, None]
            y = y + padded[:, j : j + T_s, :] * w[:, radius + j, 0][None, None, :] * visible

        return self.out_proj(self._act((y + mean) * mx.sigmoid(gate)))


class ZapformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        qdim: int,
        vdim: int,
        multiple: int,
        kernel: int,
        activation: str = "silu",
    ):
        super().__init__()
        self.feed_forward1 = ZapformerFeedForward(dim, multiple, activation=activation)
        self.self_attn = ZapformerAttention(dim, heads, qdim, vdim)
        self.conv_module = (
            ZapformerConvolution(dim, kernel, activation=activation) if kernel > 0 else None
        )
        self.feed_forward2 = (
            ZapformerFeedForward(dim, multiple, activation=activation) if kernel > 0 else None
        )
        self.norm = RMSNorm(dim)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        valid: mx.array,
        attn_mask: Optional[mx.array],
        all_masked: Optional[mx.array] = None,
    ) -> mx.array:
        residual = x
        qk = x
        x = x + self.feed_forward1(x)
        x = x + self.self_attn(qk, x, cos, sin, attn_mask, all_masked=all_masked)
        if self.conv_module is not None:
            x = x + self.conv_module(x, valid)
        if self.feed_forward2 is not None:
            x = x + self.feed_forward2(x)
        return self.norm(residual + 0.25 * (x - residual))

    def stream_forward(
        self,
        x: mx.array,
        cache: ZapformerLayerStreamState,
        state: ZapformerStreamState,
        ds: int,
        valid: mx.array,
    ) -> mx.array:
        cache_len = state.left_context // ds
        T_s = x.shape[1]
        original = x
        qk = x
        x = x + self.feed_forward1(x)

        history_q = qk if cache.query is None else mx.concatenate([cache.query, qk], axis=1)
        history_v = x if cache.value is None else mx.concatenate([cache.value, x], axis=1)
        history_frames = history_q.shape[1]
        n_past = history_frames - T_s

        qpos = state.position + mx.arange(T_s)[:, None] * ds
        kpos = state.position - n_past * ds + mx.arange(history_frames)[None, :] * ds
        allowed = ((qpos // state.chunk_size) == (kpos // state.chunk_size)) | (
            (kpos >= qpos - state.left_context) & (kpos <= qpos)
        )
        key_valid = mx.concatenate([mx.ones((1, n_past), dtype=mx.bool_), valid], axis=1)
        context = allowed[None, :, :] & key_valid[:, None, :]  # (1, T_s, history_frames)

        all_masked = (~mx.any(context, axis=-1, keepdims=True))[:, None, :, :]
        attn_mask = context[:, None, :, :]  # (1, 1, T_s, history_frames) bool

        cos, sin = create_zapformer_rope(history_frames, self.self_attn.qdim)
        x = x + self.self_attn(
            history_q, history_v, cos, sin, attn_mask, offset=n_past, all_masked=all_masked
        )

        cache.query = history_q[:, -cache_len:, :] if cache_len else history_q[:, :0, :]
        cache.value = history_v[:, -cache_len:, :] if cache_len else history_v[:, :0, :]

        if self.conv_module is not None:
            x = x + self.conv_module.stream_forward(
                x, valid, context, cache, cache_len, state.chunk_size // ds, state.position // ds
            )
        if self.feed_forward2 is not None:
            x = x + self.feed_forward2(x)
        return self.norm(original + 0.25 * (x - original))


class ZapformerStack(nn.Module):
    def __init__(
        self,
        input_dim: int,
        dim: int,
        n_layers: int,
        heads: int,
        qdim: int,
        vdim: int,
        multiple: int,
        kernel: int,
        activation: str = "silu",
    ):
        super().__init__()
        self.proj = OrthogonalLinear(input_dim, dim)
        self.layers = [
            ZapformerLayer(dim, heads, qdim, vdim, multiple, kernel, activation=activation)
            for _ in range(n_layers)
        ]
        self.residual_scales = mx.zeros((n_layers + 1,))
        self.input_scale = mx.ones((1,))

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        valid: mx.array,
        attn_mask: Optional[mx.array],
        all_masked: Optional[mx.array] = None,
        layer_hook: Optional[Callable[[mx.array, int], mx.array]] = None,
    ) -> mx.array:
        residual = x
        x = self.proj(x)
        bypass = self.residual_scales[0] * x
        x = self.input_scale * x
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, valid, attn_mask, all_masked=all_masked)
            if layer_hook is not None:
                x = layer_hook(x, i)
            bypass = bypass + self.residual_scales[i + 1] * x
        return residual + self.proj(bypass, transpose=True)


# ── Zapformer Encoder ────────────────────────────────────────────

DEFAULT_ZAPFORMER_STAGES = (
    # (downsampling, dim, layers, heads, qdim, vdim, mult, conv_kernel)
    (1, 768, 4, 12, 32, 32, 4, 5),
    (2, 1024, 11, 16, 32, 32, 4, 0),
    (1, 768, 4, 12, 32, 32, 4, 5),
)

MULTILINGUAL_V2_FRONTEND_CHANNELS = (16, 64, 128)
MULTILINGUAL_V2_EMBED_DIM = 1024
MULTILINGUAL_V2_STAGES = (
    (1, 1024, 7, 16, 64, 64, 4, 5),
    (2, 1280, 12, 20, 64, 64, 3, 3),
    (1, 1024, 6, 16, 64, 64, 4, 5),
)
MULTILINGUAL_V2_RNNT_CLASSES = 4027
MULTILINGUAL_V2_MAX_SYMBOLS = 3


class ZapformerEncoder(nn.Module):
    """3-stage Zapformer encoder supporting full-context and causal chunked streaming."""

    def __init__(
        self,
        feat_in: int = 64,
        frontend_channels: Tuple[int, int, int] = (16, 32, 64),
        embed_dim: int = 768,
        stages: Tuple[Tuple[int, int, int, int, int, int, int, int], ...] = DEFAULT_ZAPFORMER_STAGES,
        activation: str = "silu",
        language_film: Optional[LanguageFiLM] = None,
    ):
        super().__init__()
        self.feat_in = feat_in
        self.feat_out = embed_dim
        self.downsampling_factor = tuple(s[0] for s in stages)
        self.qdims = tuple(s[4] for s in stages)
        self.layer_dims = [dim for (_, dim, layers, _, _, _, _, _) in stages for _ in range(layers)]
        self.language_film = language_film

        self.encoder_embed = ZapformerFrontend(
            feat_in, embed_dim, frontend_channels, activation=activation
        )
        self.encoders = [
            ZapformerStack(
                ds * embed_dim, dim, layers, heads, qdim, vdim, mult, kernel, activation=activation
            )
            for (ds, dim, layers, heads, qdim, vdim, mult, kernel) in stages
        ]
        self.out_norm = ScalarRmsNorm()

    def __call__(
        self,
        features: mx.array,
        lengths: Optional[mx.array] = None,
        lang_embedding: Optional[mx.array] = None,
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        """Encode mel spectrogram (B, T, 64). Pass `lengths` for variable-length batches."""
        features = features.astype(self.out_norm.scale.dtype)
        B = features.shape[0]
        if features.shape[1] < 1:
            out = mx.zeros((B, self.feat_out, 0), dtype=features.dtype)
            return (out, 0) if lengths is None else (out, mx.zeros((B,), dtype=mx.int32))

        has_lengths = lengths is not None
        if has_lengths:
            if not isinstance(lengths, mx.array):
                lengths = mx.array(lengths, dtype=mx.int32)
            x, out_lengths = self.encoder_embed(features, lengths=lengths)
        else:
            x, original = self.encoder_embed(features)

        original_t = x.shape[1]
        max_ds = max(self.downsampling_factor)
        pad_t = (-original_t) % max_ds
        if pad_t > 0:
            x = mx.pad(x, [(0, 0), (0, pad_t), (0, 0)])

        T_pad = x.shape[1]
        if has_lengths:
            valid_full = mx.arange(T_pad)[None, :] < out_lengths[:, None]
        else:
            valid_full = mx.arange(T_pad)[None, :] < original_t

        layer_offset = 0
        film = self.language_film
        for ds, qdim, stack in zip(self.downsampling_factor, self.qdims, self.encoders):
            if ds > 1:
                x = x * valid_full[..., None].astype(x.dtype)
            x = x.reshape(B, -1, x.shape[-1] * ds)
            valid = valid_full[:, ::ds]
            cos, sin = create_zapformer_rope(x.shape[1], qdim)
            if has_lengths:
                all_masked = (~mx.any(valid, axis=-1, keepdims=True))[:, None, :, None]
                attn_mask = valid[:, None, None, :]
            else:
                all_masked = None
                attn_mask = valid[:, None, None, :] if (pad_t > 0 and ds == 1) else None
            hook = (
                (lambda value, index, off=layer_offset: film(value, off + index, lang_embedding))
                if film is not None and lang_embedding is not None
                else None
            )
            x = stack(x, cos, sin, valid, attn_mask, all_masked=all_masked, layer_hook=hook)
            layer_offset += len(stack.layers)
            x = x.reshape(B, -1, x.shape[-1] // ds)

        out = self.out_norm(x[:, :original_t, :])
        return mx.transpose(out, (0, 2, 1)), (out_lengths if has_lengths else original_t)

    def create_stream_state(
        self, chunk_size: int, left_context: int = STREAMING_LEFT_CONTEXT
    ) -> ZapformerStreamState:
        layer_states = [
            ZapformerLayerStreamState()
            for stack in self.encoders
            for _ in stack.layers
        ]
        return ZapformerStreamState(
            chunk_size=chunk_size, left_context=left_context, layers=layer_states
        )

    def stream_forward(
        self,
        mel_chunk: mx.array,
        state: ZapformerStreamState,
        final: bool = False,
        lang_embedding: Optional[mx.array] = None,
    ) -> Tuple[mx.array, int, ZapformerStreamState]:
        dtype = self.out_norm.scale.dtype
        mel_chunk = mel_chunk.astype(dtype)
        if mel_chunk.shape[1] > 0:
            state.pending = (
                mel_chunk
                if state.pending is None
                else mx.concatenate([state.pending, mel_chunk], axis=1)
            )

        size = 4 * state.chunk_size
        total = 0 if state.pending is None else state.pending.shape[1]
        count = total if final else (total // size) * size
        if count == 0:
            return mx.zeros((1, self.feat_out, 0), dtype=dtype), 0, state

        assert state.pending is not None
        ready = state.pending[:, :count, :]
        state.pending = state.pending[:, count:, :]
        if state.pending.shape[1] == 0:
            state.pending = None

        pad_len = (-count) % size
        if pad_len > 0:
            ready = mx.pad(ready, [(0, 0), (0, pad_len), (0, 0)])

        x, encoded_len = self.encoder_embed.stream_forward(ready, count, state)
        valid_full = mx.arange(x.shape[1])[None, :] < encoded_len

        idx = 0
        film = self.language_film
        for ds, stack in zip(self.downsampling_factor, self.encoders):
            if ds > 1:
                x = x * valid_full[..., None].astype(x.dtype)
            x = x.reshape(1, -1, x.shape[-1] * ds)
            original = x
            x = stack.proj(x)
            bypass = stack.residual_scales[0] * x
            x = stack.input_scale * x
            valid_ds = valid_full[:, ::ds]
            for i, layer in enumerate(stack.layers):
                x = layer.stream_forward(x, state.layers[idx], state, ds, valid_ds)
                if film is not None and lang_embedding is not None:
                    x = film(x, idx, lang_embedding)
                bypass = bypass + stack.residual_scales[i + 1] * x
                idx += 1
            x = original + stack.proj(bypass, transpose=True)
            x = x.reshape(1, -1, x.shape[-1] // ds)

        x = self.out_norm(x)[:, :encoded_len, :]
        state.position += encoded_len

        to_eval = [x] + state.frontend
        if state.pending is not None:
            to_eval.append(state.pending)
        for ls in state.layers:
            to_eval.extend(ls.arrays())
        mx.eval(*to_eval)

        return mx.transpose(x, (0, 2, 1)), encoded_len, state


# ── Stateful Streaming Wrapper ───────────────────────────────────

class GigaAMStream:
    """Stateful mono PCM streaming recognizer for GigaAM-v4 and Multilingual-v2."""

    def __init__(
        self,
        model: "GigaAMv4MLX",
        tokenizer,
        future_context_ms: int = 320,
        word_timestamps: bool = False,
        language=None,
    ):
        if future_context_ms not in STREAMING_CONTEXTS_MS:
            raise ValueError(
                f"future_context_ms must be one of {STREAMING_CONTEXTS_MS}, got {future_context_ms}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.future_context_ms = future_context_ms
        self.word_timestamps = word_timestamps
        self.language = language
        self._chunk_size = future_context_ms // FRAME_SHIFT_MS
        self._warn_if_unsupported_language(language)
        self.reset()

    def _warn_if_unsupported_language(self, language) -> None:
        if language is not None and self.model.language_embedding is None:
            warnings.warn(
                f"language='{language}' is only supported for multilingual_v2 models; ignoring.",
                stacklevel=3,
            )

    def set_language(self, language: Optional[LanguageSpec]) -> None:
        """Set target language tag/mixture (e.g. 'auto', 'ru', 'en', 'kk') and reset state."""
        self._warn_if_unsupported_language(language)
        self._reset_with_language(language)

    def reset(self) -> None:
        self._reset_with_language(self.language)

    def _reset_with_language(self, language: Optional[LanguageSpec]) -> None:
        lang_emb = self.model.encode_language(language, 1)
        encoder_state = self.model.encoder.create_stream_state(
            self._chunk_size, STREAMING_LEFT_CONTEXT
        )
        self.language = language
        self.encoder_state = encoder_state
        self._lang_embedding = lang_emb
        self._wave = np.empty(0, dtype=np.float32)
        self._samples = 0
        self._tokens: List[int] = []
        self._token_frames: List[int] = []
        self._frame_offset = 0
        self._published = ""
        self._published_words = 0
        self._words: List[dict] = []
        self._last_words: List[dict] = []
        self._finished = False

        # CTC decoder state
        self._ctc_prev = self.model.num_classes - 1

        # RNNT decoder state
        self._rnnt_last_label: Optional[int] = None
        self._rnnt_state = None
        self._rnnt_pred_p = None
        self._rnnt_new_state = None

    @property
    def text(self) -> str:
        return self._published

    @property
    def words(self) -> List[dict]:
        """All committed words emitted so far with start/end timestamps in seconds."""
        return list(self._words)

    @property
    def last_words(self) -> List[dict]:
        """Newly committed words from the most recent transcribe_partial/flush call."""
        return list(self._last_words)

    def _packet_mel(self, pcm_chunk: Union[np.ndarray, mx.array, Sequence[float]]) -> mx.array:
        if isinstance(pcm_chunk, mx.array):
            if not mx.issubdtype(pcm_chunk.dtype, mx.floating):
                raise ValueError(f"Expected floating-point PCM audio, got {pcm_chunk.dtype}")
            arr = np.asarray(pcm_chunk, dtype=np.float32)
        elif isinstance(pcm_chunk, np.ndarray):
            if not np.issubdtype(pcm_chunk.dtype, np.floating):
                raise ValueError(
                    f"Expected floating-point PCM audio normalized to [-1, 1], got {pcm_chunk.dtype}"
                )
            arr = pcm_chunk.astype(np.float32, copy=False)
        else:
            arr = np.asarray(pcm_chunk, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono PCM chunk, got shape {arr.shape}")
        if arr.size > 0:
            self._samples += arr.size
            self._wave = np.concatenate([self._wave, arr]) if self._wave.size else arr.copy()

        frames = max(0, (self._wave.size - WIN_LENGTH) // HOP_LENGTH + 1)
        if frames == 0:
            return mx.zeros((1, 0, self.model.encoder.feat_in), dtype=mx.float32)

        count = (frames - 1) * HOP_LENGTH + WIN_LENGTH
        mel = compute_mel(self._wave[:count], sr=SAMPLE_RATE)
        self._wave = self._wave[frames * HOP_LENGTH :].copy()
        return mx.array(mel[np.newaxis])

    def _word_boundary_token_count(self) -> int:
        count = len(self._tokens)
        for index in range(count - 1, -1, -1):
            piece = token_to_piece(self.tokenizer, self._tokens[index])
            if piece == " " or piece.startswith("\u2581"):
                return index + 1 if piece == " " else index
        return 0

    def transcribe_partial(
        self, pcm_chunk: Union[np.ndarray, mx.array], final: bool = False
    ) -> str:
        """Feed 16 kHz mono float32 PCM audio and return newly decoded text."""
        if self._finished:
            self._last_words = []
            return ""

        mel_mx = self._packet_mel(pcm_chunk)
        encoded, seq_len, self.encoder_state = self.model.encoder.stream_forward(
            mel_mx, self.encoder_state, final=final, lang_embedding=self._lang_embedding
        )
        if seq_len > 0 and self.model.language_fusion is not None and self._lang_embedding is not None:
            encoded = self.model.language_fusion(encoded, self._lang_embedding)
        if seq_len > 0:
            if self.model.model_type == "ctc":
                new_tokens, new_frames, self._ctc_prev = ctc_greedy_decode_step_with_frames(
                    self.model.head,
                    encoded,
                    seq_len,
                    self.model.num_classes - 1,
                    self._ctc_prev,
                )
            else:
                (
                    new_tokens,
                    new_frames,
                    self._rnnt_last_label,
                    self._rnnt_state,
                    self._rnnt_pred_p,
                    self._rnnt_new_state,
                ) = rnnt_greedy_decode_step_with_frames(
                    self.model.decoder,
                    self.model.joint,
                    encoded,
                    seq_len,
                    max_symbols=self.model.max_symbols_per_step,
                    last_label=self._rnnt_last_label,
                    state=self._rnnt_state,
                    pred_p=self._rnnt_pred_p,
                    new_state=self._rnnt_new_state,
                )
            self._tokens.extend(new_tokens)
            self._token_frames.extend(f + self._frame_offset for f in new_frames)
            self._frame_offset += seq_len

        self._finished = final
        if self.word_timestamps:
            count = len(self._tokens) if final else self._word_boundary_token_count()
            all_words = frames_to_words(
                self.tokenizer,
                self._tokens[:count],
                self._token_frames[:count],
                FRAME_SHIFT_MS / 1000.0,
            )
            raw_new_words = all_words[self._published_words :]
            self._published_words += len(raw_new_words)
            audio_dur = self._samples / SAMPLE_RATE
            formatted: List[dict] = []
            for w in raw_new_words:
                start_sec = round(w["start"], 3)
                end_sec = round(w["end"], 3)
                if final:
                    end_sec = min(end_sec, audio_dur)
                    start_sec = min(start_sec, end_sec)
                formatted.append({"text": w["text"], "start": start_sec, "end": end_sec})
            self._last_words = formatted
            self._words.extend(formatted)
            full_text = self.tokenizer.decode(self._tokens[:count])
        else:
            self._last_words = []
            full_text = self.tokenizer.decode(self._tokens)
            if not final:
                full_text = full_text.rstrip("\ufffd")

        delta = full_text[len(self._published) :]
        self._published = full_text
        return delta

    def flush(self) -> str:
        """Flush buffered audio/frames and return any remaining text."""
        return self.transcribe_partial(np.empty(0, dtype=np.float32), final=True)


# ── Full v4 & Multilingual-v2 Models ─────────────────────────────

class GigaAMv4MLX(nn.Module):
    """
    GigaAM v4 e2e on Apple MLX.

    235M-236M parameter Zapformer encoder for Russian & English ASR.
    Supports full-context and streaming (160/320/640 ms) with CTC or RNNT heads.
    """

    def __init__(
        self,
        model_type: str = "ctc",
        *,
        frontend_channels: Tuple[int, int, int] = (16, 32, 64),
        embed_dim: int = 768,
        stages: Tuple[Tuple[int, int, int, int, int, int, int, int], ...] = DEFAULT_ZAPFORMER_STAGES,
        activation: str = "silu",
        num_classes: Optional[int] = None,
        max_symbols_per_step: int = 10,
        language_conditioning: bool = False,
        default_language: Optional[LanguageSpec] = None,
    ):
        super().__init__()
        self.model_type = model_type
        self.max_symbols_per_step = max_symbols_per_step
        self.default_language = default_language

        layer_dims = [dim for (_, dim, layers, _, _, _, _, _) in stages for _ in range(layers)]
        language_film = (
            LanguageFiLM(layer_dims, embedding_dim=128, every_n=4, placement="every_n")
            if language_conditioning
            else None
        )
        self.encoder = ZapformerEncoder(
            frontend_channels=frontend_channels,
            embed_dim=embed_dim,
            stages=stages,
            activation=activation,
            language_film=language_film,
        )
        if language_conditioning:
            self.language_embedding: Optional[LanguageEmbedding] = LanguageEmbedding(
                languages=MULTILINGUAL_V2_LANGUAGES,
                num_slots=32,
                embedding_dim=128,
                default_tag=default_language,
            )
            self.language_fusion: Optional[LanguageLateFusion] = LanguageLateFusion(
                width=embed_dim,
                embedding_dim=128,
                hidden=2048,
            )
        else:
            self.language_embedding = None
            self.language_fusion = None

        if model_type == "ctc":
            self.num_classes = V4_CTC_CLASSES if num_classes is None else num_classes
            self.head = CTCHead(feat_in=embed_dim, num_classes=self.num_classes)
        elif model_type == "rnnt":
            self.num_classes = V4_RNNT_CLASSES if num_classes is None else num_classes
            self.decoder = RNNTDecoder(pred_hidden=320, num_classes=self.num_classes)
            self.joint = RNNTJoint(
                enc_hidden=embed_dim,
                pred_hidden=320,
                joint_hidden=320,
                num_classes=self.num_classes,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Use 'ctc' or 'rnnt'.")

    def encode_language(self, language=None, batch_size: int = 1) -> Optional[mx.array]:
        """Encode language tag(s)/mixtures if the model is language-conditioned."""
        if self.language_embedding is None:
            return None
        resolved = self.default_language if language is None else language
        return self.language_embedding(resolved, batch_size=batch_size)

    def encode(
        self,
        features: mx.array,
        lengths: Optional[mx.array] = None,
        language=None,
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        """Run Zapformer encoder in full-context mode. Input: (B, T, 64) mel spectrogram."""
        lang_emb = self.encode_language(language, features.shape[0])
        encoded, out_lens = self.encoder(features, lengths=lengths, lang_embedding=lang_emb)
        if self.language_fusion is not None and lang_emb is not None and encoded.shape[2] > 0:
            encoded = self.language_fusion(encoded, lang_emb)
        return encoded, out_lens

    def decode(self, encoded: mx.array, seq_len: int) -> List[int]:
        """Decode using the model's head (CTC or RNNT)."""
        if self.model_type == "ctc":
            return ctc_greedy_decode(self.head, encoded, seq_len, self.num_classes - 1)
        return rnnt_greedy_decode(
            self.decoder, self.joint, encoded, seq_len, max_symbols=self.max_symbols_per_step
        )

    def decode_with_timestamps(
        self, encoded: mx.array, seq_len: int
    ) -> Tuple[List[int], List[int]]:
        """Decode (batch=1) returning (token_ids, token_frames)."""
        if self.model_type == "ctc":
            tokens, frames, _ = ctc_greedy_decode_step_with_frames(
                self.head, encoded, seq_len, self.num_classes - 1, self.num_classes - 1
            )
            return tokens, frames
        tokens, frames, _, _, _, _ = rnnt_greedy_decode_step_with_frames(
            self.decoder, self.joint, encoded, seq_len, max_symbols=self.max_symbols_per_step
        )
        return tokens, frames

    def decode_batch(
        self, encoded: mx.array, seq_lens: Sequence[int]
    ) -> List[Tuple[List[int], List[int]]]:
        """Decode a batch returning (token_ids, token_frames) per sample."""
        if self.model_type == "ctc":
            return ctc_greedy_decode_batch(
                self.head, encoded, seq_lens, self.num_classes - 1
            )
        return rnnt_greedy_decode_batch(
            self.decoder, self.joint, encoded, seq_lens, max_symbols=self.max_symbols_per_step
        )

    def create_stream(
        self,
        tokenizer,
        future_context_ms: int = 320,
        word_timestamps: bool = False,
        language=None,
    ) -> GigaAMStream:
        """Create a stateful streaming recognizer for 16 kHz mono PCM chunks."""
        return GigaAMStream(
            self,
            tokenizer,
            future_context_ms=future_context_ms,
            word_timestamps=word_timestamps,
            language=language,
        )

    def ctc_decode(self, encoded: mx.array, seq_len: int) -> List[int]:
        return ctc_greedy_decode(self.head, encoded, seq_len, self.num_classes - 1)


class GigaAMMultilingualV2MLX(GigaAMv4MLX):
    """
    GigaAM Multilingual v2 e2e on Apple MLX.

    771M active parameter (774M upstream checkpoint) Zapformer RNN-T supporting 21
    languages with FiLM + late-fusion language conditioning and 160/320/640 ms streaming.
    """

    def __init__(self, default_language: Optional[LanguageSpec] = None):
        super().__init__(
            model_type="rnnt",
            frontend_channels=MULTILINGUAL_V2_FRONTEND_CHANNELS,
            embed_dim=MULTILINGUAL_V2_EMBED_DIM,
            stages=MULTILINGUAL_V2_STAGES,
            activation="swish",
            num_classes=MULTILINGUAL_V2_RNNT_CLASSES,
            max_symbols_per_step=MULTILINGUAL_V2_MAX_SYMBOLS,
            language_conditioning=True,
            default_language=default_language,
        )
