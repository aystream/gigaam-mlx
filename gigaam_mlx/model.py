"""GigaAM v3 e2e — Conformer encoder + shared CTC/RNNT greedy decoding on Apple MLX."""

from typing import List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn


# ── Rotary Positional Encoding ──────────────────────────────────

def create_rotary_pe(
    length: int, dim: int, base: int = 5000
) -> Tuple[mx.array, mx.array]:
    """Create rotary positional embeddings (cos, sin)."""
    inv_freq = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    t = mx.arange(length, dtype=mx.float32)
    freqs = mx.outer(t, inv_freq)
    emb = mx.concatenate([freqs, freqs], axis=-1)
    return mx.cos(emb), mx.sin(emb)


def _rotate_half(x: mx.array) -> mx.array:
    d = x.shape[-1] // 2
    return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)


def _apply_rotary(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> Tuple[mx.array, mx.array]:
    """Apply RoPE to q, k. Input shape: (T, B, H, D)."""
    T = q.shape[0]
    cos = cos[:T, None, None, :].astype(q.dtype)
    sin = sin[:T, None, None, :].astype(q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


# ── Conformer Building Blocks ───────────────────────────────────

class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear2(nn.silu(self.linear1(x)))


class ConformerConvolution(nn.Module):
    def __init__(self, d_model: int, kernel_size: int):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=padding, groups=d_model,
        )
        self.batch_norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def __call__(
        self, x: mx.array, valid: Optional[mx.array] = None
    ) -> mx.array:
        x = self.pointwise_conv1(x)
        a, b = mx.split(x, 2, axis=-1)
        x = a * mx.sigmoid(b)  # GLU
        if valid is not None:
            x = x * valid[..., None].astype(x.dtype)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = nn.silu(x)
        return self.pointwise_conv2(x)


class RotaryMultiHeadAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int):
        super().__init__()
        self.h = n_head
        self.d_k = n_feat // n_head
        self.scale = self.d_k ** -0.5
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)

    def __call__(
        self, query: mx.array, key: mx.array, value: mx.array,
        cos: mx.array, sin: mx.array,
        attn_mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, D = query.shape

        # Apply RoPE to raw input before linear projections
        q_raw = mx.transpose(query.reshape(B, T, self.h, self.d_k), (1, 0, 2, 3))
        k_raw = mx.transpose(key.reshape(B, T, self.h, self.d_k), (1, 0, 2, 3))
        v_raw = mx.transpose(value.reshape(B, T, self.h, self.d_k), (1, 0, 2, 3))
        q_raw, k_raw = _apply_rotary(q_raw, k_raw, cos, sin)
        query = mx.transpose(q_raw, (1, 0, 2, 3)).reshape(B, T, D)
        key = mx.transpose(k_raw, (1, 0, 2, 3)).reshape(B, T, D)
        value = mx.transpose(v_raw, (1, 0, 2, 3)).reshape(B, T, D)

        # Project and compute attention
        q = mx.transpose(self.linear_q(query).reshape(B, T, self.h, self.d_k), (0, 2, 1, 3))
        k = mx.transpose(self.linear_k(key).reshape(B, T, self.h, self.d_k), (0, 2, 1, 3))
        v = mx.transpose(self.linear_v(value).reshape(B, T, self.h, self.d_k), (0, 2, 1, 3))

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attn_mask
        )

        out = mx.transpose(out, (0, 2, 1, 3)).reshape(B, T, self.h * self.d_k)
        return self.linear_out(out)


# ── Conformer Layer & Encoder ───────────────────────────────────

class ConformerLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, conv_kernel_size: int):
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(d_model, d_ff)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvolution(d_model, conv_kernel_size)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiHeadAttention(n_heads, d_model)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        valid: Optional[mx.array] = None,
        attn_mask: Optional[mx.array] = None,
    ) -> mx.array:
        residual = x
        x = self.feed_forward1(self.norm_feed_forward1(x))
        residual = residual + x * self.fc_factor

        norm_att = self.norm_self_att(residual)
        x = self.self_attn(norm_att, norm_att, norm_att, cos, sin, attn_mask=attn_mask)
        residual = residual + x

        x = self.conv(self.norm_conv(residual), valid=valid)
        residual = residual + x

        x = self.feed_forward2(self.norm_feed_forward2(residual))
        residual = residual + x * self.fc_factor

        return self.norm_out(residual)


class Conv1dSubsampling(nn.Module):
    """2x Conv1d with stride 2 each → 4x subsampling."""

    def __init__(self, feat_in: int, feat_out: int, kernel_size: int = 5):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.kernel_size = kernel_size
        self.padding = padding
        self.conv1 = nn.Conv1d(feat_in, feat_out, kernel_size=kernel_size, stride=2, padding=padding)
        self.conv2 = nn.Conv1d(feat_out, feat_out, kernel_size=kernel_size, stride=2, padding=padding)

    def _mask_time(self, x: mx.array, lengths: mx.array) -> mx.array:
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        return x * valid[..., None].astype(x.dtype)

    def _stage_out_len(self, lengths: mx.array) -> mx.array:
        add_pad = float(2 * self.padding - self.kernel_size)
        return mx.maximum(
            mx.floor((lengths.astype(mx.float32) + add_pad) / 2.0 + 1.0), 0.0
        ).astype(mx.int32)

    def __call__(
        self, x: mx.array, lengths: Optional[mx.array] = None
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        if lengths is None:
            x = nn.relu(self.conv1(x))
            x = nn.relu(self.conv2(x))
            return x, x.shape[1]

        cur_len = lengths.astype(mx.int32)
        x = self._mask_time(x, cur_len)
        x = nn.relu(self.conv1(x))
        cur_len = self._stage_out_len(cur_len)
        x = self._mask_time(x, cur_len)
        x = nn.relu(self.conv2(x))
        cur_len = self._stage_out_len(cur_len)
        x = self._mask_time(x, cur_len)
        return x, cur_len


class ConformerEncoder(nn.Module):
    def __init__(
        self, feat_in: int = 64, n_layers: int = 16, d_model: int = 768,
        n_heads: int = 16, ff_expansion_factor: int = 4,
        conv_kernel_size: int = 5, subs_kernel_size: int = 5,
        rope_base: int = 5000,
    ):
        super().__init__()
        self.feat_in = feat_in
        self.feat_out = d_model
        self.rope_base = rope_base
        self.pre_encode = Conv1dSubsampling(feat_in, d_model, subs_kernel_size)
        self.layers = [
            ConformerLayer(d_model, d_model * ff_expansion_factor, n_heads, conv_kernel_size)
            for _ in range(n_layers)
        ]
        self.rope_dim = d_model // n_heads

    def __call__(
        self, features: mx.array, lengths: Optional[mx.array] = None
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        B = features.shape[0]
        if features.shape[1] < 1:
            zero_dtype = self.pre_encode.conv1.weight.dtype
            out = mx.zeros((B, self.feat_out, 0), dtype=zero_dtype)
            return (out, 0) if lengths is None else (out, mx.zeros((B,), dtype=mx.int32))

        features = features.astype(self.pre_encode.conv1.weight.dtype)
        if lengths is None:
            x, seq_len = self.pre_encode(features)
            cos, sin = create_rotary_pe(seq_len, self.rope_dim, base=self.rope_base)
            for layer in self.layers:
                x = layer(x, cos, sin)
            return mx.transpose(x, (0, 2, 1)), seq_len

        if not isinstance(lengths, mx.array):
            lengths = mx.array(lengths, dtype=mx.int32)
        x, out_lengths = self.pre_encode(features, lengths)
        max_len = x.shape[1]
        if max_len < 1:
            return mx.transpose(x, (0, 2, 1)), mx.zeros((B,), dtype=mx.int32)
        cos, sin = create_rotary_pe(max_len, self.rope_dim, base=self.rope_base)
        valid = mx.arange(max_len)[None, :] < out_lengths[:, None]
        all_masked = (~mx.any(valid, axis=-1, keepdims=True))[:, None, :, None]
        attn_mask = valid[:, None, None, :] | all_masked
        for layer in self.layers:
            x = layer(x, cos, sin, valid=valid, attn_mask=attn_mask)
        return mx.transpose(x, (0, 2, 1)), out_lengths


# ── CTC Head ────────────────────────────────────────────────────

class CTCHead(nn.Module):
    def __init__(self, feat_in: int = 768, num_classes: int = 257):
        super().__init__()
        self.decoder_layers = nn.Conv1d(feat_in, num_classes, kernel_size=1)

    def __call__(self, encoder_output: mx.array) -> mx.array:
        x = mx.transpose(encoder_output.astype(self.decoder_layers.weight.dtype), (0, 2, 1))
        logits = self.decoder_layers(x)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


# ── RNNT Decoder & Joint ────────────────────────────────────────

class RNNTDecoder(nn.Module):
    def __init__(self, pred_hidden: int = 320, num_classes: int = 1025):
        super().__init__()
        self.pred_hidden = pred_hidden
        self.blank_id = num_classes - 1
        self.embed = nn.Embedding(num_classes, pred_hidden)
        self.lstm = nn.LSTM(pred_hidden, pred_hidden)

    def predict(
        self, x: Optional[mx.array], state: Optional[Tuple[mx.array, mx.array]]
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        if x is not None:
            emb = self.embed(x)
        else:
            emb = mx.zeros((1, 1, self.pred_hidden), dtype=self.embed.weight.dtype)
        if state is not None:
            h, c = state
            all_hidden, all_cell = self.lstm(emb, h, c)
        else:
            all_hidden, all_cell = self.lstm(emb)
        return all_hidden, (all_hidden[:, -1, :], all_cell[:, -1, :])


class RNNTJoint(nn.Module):
    def __init__(
        self, enc_hidden: int = 768, pred_hidden: int = 320,
        joint_hidden: int = 320, num_classes: int = 1025,
    ):
        super().__init__()
        self.enc_proj = nn.Linear(enc_hidden, joint_hidden)
        self.pred_proj = nn.Linear(pred_hidden, joint_hidden)
        self.out = nn.Linear(joint_hidden, num_classes)

    def __call__(self, enc: mx.array, pred: mx.array) -> mx.array:
        e = mx.expand_dims(self.enc_proj(enc), axis=2)
        p = mx.expand_dims(self.pred_proj(pred), axis=1)
        joint = nn.relu(e + p)
        logits = self.out(joint)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


# ── Shared Greedy Decoding Helpers (v3 & v4, offline & stream) ──

def _collapse_ctc_row(
    labels_row: Sequence[int], limit: int, blank_id: int, prev: int
) -> Tuple[List[int], List[int], int]:
    """Collapse blank/repeated CTC labels up to `limit`, tracking emission frames."""
    token_ids: List[int] = []
    token_frames: List[int] = []
    for frame_idx, tok in enumerate(labels_row[:limit]):
        if tok != blank_id and tok != prev:
            token_ids.append(tok)
            token_frames.append(frame_idx)
        prev = tok
    return token_ids, token_frames, prev


def ctc_greedy_decode_step_with_frames(
    head: CTCHead,
    encoded: mx.array,
    seq_len: int,
    blank_id: int,
    prev: int,
) -> Tuple[List[int], List[int], int]:
    """Run vectorized CTC argmax (batch=1) returning tokens, emission frames, and prev."""
    if encoded.shape[0] != 1:
        raise ValueError(f"Greedy decoding expects batch size 1, got {encoded.shape[0]}")
    if seq_len <= 0:
        return [], [], prev
    x = mx.transpose(encoded[:, :, :seq_len].astype(head.decoder_layers.weight.dtype), (0, 2, 1))
    logits = head.decoder_layers(x)
    labels = mx.argmax(logits[0], axis=-1)
    mx.eval(labels)
    return _collapse_ctc_row(labels.tolist(), seq_len, blank_id, prev)


def ctc_greedy_decode_step(
    head: CTCHead,
    encoded: mx.array,
    seq_len: int,
    blank_id: int,
    prev: int,
) -> Tuple[List[int], int]:
    """Run vectorized CTC argmax (batch=1) and collapse repeats across chunk boundaries."""
    token_ids, _, prev = ctc_greedy_decode_step_with_frames(
        head, encoded, seq_len, blank_id, prev
    )
    return token_ids, prev


def ctc_greedy_decode(
    head: CTCHead, encoded: mx.array, seq_len: int, blank_id: int
) -> List[int]:
    """CTC greedy decoding — fully vectorized."""
    tokens, _ = ctc_greedy_decode_step(head, encoded, seq_len, blank_id, blank_id)
    return tokens


def ctc_greedy_decode_batch(
    head: CTCHead,
    encoded: mx.array,
    seq_lens: Sequence[int],
    blank_id: int,
) -> List[Tuple[List[int], List[int]]]:
    """Batched CTC greedy decoding returning (token_ids, token_frames) per sample."""
    B, _, T = encoded.shape
    if len(seq_lens) != B:
        raise ValueError(f"Expected {B} seq_lens, got {len(seq_lens)}")
    if B == 0:
        return []
    if T == 0:
        return [([], []) for _ in range(B)]

    x = mx.transpose(encoded.astype(head.decoder_layers.weight.dtype), (0, 2, 1))
    logits = head.decoder_layers(x)
    labels = mx.argmax(logits, axis=-1)
    mx.eval(labels)

    results: List[Tuple[List[int], List[int]]] = []
    for row, length in zip(labels.tolist(), seq_lens):
        limit = max(0, min(int(length), T))
        tokens, frames, _ = _collapse_ctc_row(row, limit, blank_id, blank_id)
        results.append((tokens, frames))
    return results


def rnnt_greedy_decode_step_with_frames(
    decoder: RNNTDecoder,
    joint: RNNTJoint,
    encoded: mx.array,
    seq_len: int,
    max_symbols: int = 10,
    last_label: Optional[int] = None,
    state: Optional[Tuple[mx.array, mx.array]] = None,
    pred_p: Optional[mx.array] = None,
    new_state: Optional[Tuple[mx.array, mx.array]] = None,
    window: int = 32,
) -> Tuple[
    List[int],
    List[int],
    Optional[int],
    Optional[Tuple[mx.array, mx.array]],
    Optional[mx.array],
    Optional[Tuple[mx.array, mx.array]],
]:
    """RNNT greedy decoding (batch=1) returning tokens, emission frames, and decoder state."""
    if encoded.shape[0] != 1:
        raise ValueError(f"Greedy decoding expects batch size 1, got {encoded.shape[0]}")
    if seq_len <= 0 or max_symbols <= 0:
        return [], [], last_label, state, pred_p, new_state

    blank_id = decoder.blank_id
    enc_frames = encoded[0, :, :seq_len].T.astype(joint.enc_proj.weight.dtype)
    enc_proj = joint.enc_proj(enc_frames)
    mx.eval(enc_proj)

    tokens: List[int] = []
    token_frames: List[int] = []
    t = 0
    symbols = 0
    while t < seq_len:
        if pred_p is None:
            x_tok = mx.array([[last_label]]) if last_label is not None else None
            g, new_state = decoder.predict(x_tok, state)
            pred_p = joint.pred_proj(g)[0, 0]
            mx.eval(pred_p, new_state[0], new_state[1])

        end = min(t + window, seq_len)
        logits = joint.out(nn.relu(enc_proj[t:end] + pred_p))
        ks = mx.argmax(logits, axis=-1).tolist()

        found = -1
        for delta, k in enumerate(ks):
            if k != blank_id:
                found = delta
                break

        if found == -1:
            t = end
            symbols = 0
        else:
            t += found
            symbols = 1 if found > 0 else symbols + 1
            k = ks[found]
            tokens.append(k)
            token_frames.append(t)
            last_label = k
            state = new_state
            pred_p = None
            if symbols >= max_symbols:
                t += 1
                symbols = 0

    return tokens, token_frames, last_label, state, pred_p, new_state


def rnnt_greedy_decode_step(
    decoder: RNNTDecoder,
    joint: RNNTJoint,
    encoded: mx.array,
    seq_len: int,
    max_symbols: int = 10,
    last_label: Optional[int] = None,
    state: Optional[Tuple[mx.array, mx.array]] = None,
    pred_p: Optional[mx.array] = None,
    new_state: Optional[Tuple[mx.array, mx.array]] = None,
    window: int = 32,
) -> Tuple[
    List[int],
    Optional[int],
    Optional[Tuple[mx.array, mx.array]],
    Optional[mx.array],
    Optional[Tuple[mx.array, mx.array]],
]:
    """RNNT greedy decoding (batch=1) with cached projections and frame-window lookahead."""
    tokens, _, last_label, state, pred_p, new_state = rnnt_greedy_decode_step_with_frames(
        decoder,
        joint,
        encoded,
        seq_len,
        max_symbols=max_symbols,
        last_label=last_label,
        state=state,
        pred_p=pred_p,
        new_state=new_state,
        window=window,
    )
    return tokens, last_label, state, pred_p, new_state


def rnnt_greedy_decode(
    decoder: RNNTDecoder,
    joint: RNNTJoint,
    encoded: mx.array,
    seq_len: int,
    max_symbols: int = 10,
) -> List[int]:
    """RNNT greedy decoding for a standalone chunk."""
    tokens, _, _, _, _ = rnnt_greedy_decode_step(
        decoder, joint, encoded, seq_len, max_symbols=max_symbols
    )
    return tokens


def rnnt_greedy_decode_batch(
    decoder: RNNTDecoder,
    joint: RNNTJoint,
    encoded: mx.array,
    seq_lens: Sequence[int],
    max_symbols: int = 10,
    window: int = 16,
) -> List[Tuple[List[int], List[int]]]:
    """Batched RNNT greedy decoding returning (token_ids, token_frames) per sample."""
    B, _, T = encoded.shape
    if len(seq_lens) != B:
        raise ValueError(f"Expected {B} seq_lens, got {len(seq_lens)}")
    if B == 0:
        return []
    if T == 0 or max_symbols <= 0:
        return [([], []) for _ in range(B)]
    if B == 1:
        tokens, frames, _, _, _, _ = rnnt_greedy_decode_step_with_frames(
            decoder, joint, encoded, min(max(0, int(seq_lens[0])), T), max_symbols=max_symbols
        )
        return [(tokens, frames)]

    blank_id = decoder.blank_id
    enc_frames = mx.transpose(encoded, (0, 2, 1)).astype(joint.enc_proj.weight.dtype)
    enc_proj = joint.enc_proj(enc_frames)  # (B, T, joint_hidden)
    mx.eval(enc_proj)

    limits = [max(0, min(int(L), T)) for L in seq_lens]
    hyps: List[List[int]] = [[] for _ in range(B)]
    token_frames: List[List[int]] = [[] for _ in range(B)]
    positions = [0] * B
    repeats = [0] * B
    last_label: List[Optional[int]] = [None] * B
    dec_state: List[Optional[Tuple[mx.array, mx.array]]] = [None] * B
    pred_p: List[Optional[mx.array]] = [None] * B
    new_state: List[Optional[Tuple[mx.array, mx.array]]] = [None] * B

    fresh_cache: Optional[Tuple[mx.array, Tuple[mx.array, mx.array]]] = None
    offsets = mx.arange(window, dtype=mx.int32)
    active = [i for i, lim in enumerate(limits) if lim > 0]

    while active:
        to_eval: List[mx.array] = []
        fresh = [i for i in active if pred_p[i] is None and last_label[i] is None]
        stateful = [i for i in active if pred_p[i] is None and last_label[i] is not None]

        if fresh:
            if fresh_cache is None:
                g0, (h0, c0) = decoder.predict(None, None)
                pred_p0 = joint.pred_proj(g0)[0, 0]
                fresh_cache = (pred_p0, (h0[0], c0[0]))
                to_eval.extend((pred_p0, h0, c0))
            pred_p0, state0 = fresh_cache
            for i in fresh:
                pred_p[i] = pred_p0
                new_state[i] = state0

        if stateful:
            labels_mx = mx.array([[last_label[i]] for i in stateful], dtype=mx.int32)
            h_in = mx.stack([dec_state[i][0] for i in stateful], axis=0)  # type: ignore[index]
            c_in = mx.stack([dec_state[i][1] for i in stateful], axis=0)  # type: ignore[index]
            g, (h_out, c_out) = decoder.predict(labels_mx, (h_in, c_in))
            pred_batch = joint.pred_proj(g)[:, 0, :]
            to_eval.extend((pred_batch, h_out, c_out))
            for batch_idx, i in enumerate(stateful):
                pred_p[i] = pred_batch[batch_idx]
                new_state[i] = (h_out[batch_idx], c_out[batch_idx])

        rows = mx.array(active, dtype=mx.int32)[:, None]
        starts = mx.array([positions[i] for i in active], dtype=mx.int32)[:, None]
        frames = mx.minimum(starts + offsets[None, :], T - 1)
        enc_win = enc_proj[rows, frames]  # (A, W, joint_hidden)
        pred_mat = mx.stack([pred_p[i] for i in active], axis=0)[:, None, :]  # type: ignore[arg-type]
        ks_batch = mx.argmax(joint.out(nn.relu(enc_win + pred_mat)), axis=-1)

        mx.eval(ks_batch, *to_eval)
        ks_rows = ks_batch.tolist()

        for row_idx, i in enumerate(active):
            row_ks = ks_rows[row_idx]
            count = min(window, limits[i] - positions[i])
            found = -1
            for delta, tok in enumerate(row_ks[:count]):
                if tok != blank_id:
                    found = delta
                    break

            if found == -1:
                positions[i] += count
                repeats[i] = 0
            else:
                tok = row_ks[found]
                positions[i] += found
                repeats[i] = 1 if found > 0 else repeats[i] + 1
                hyps[i].append(tok)
                token_frames[i].append(positions[i])
                last_label[i] = tok
                dec_state[i] = new_state[i]
                pred_p[i] = None
                new_state[i] = None
                if repeats[i] >= max_symbols:
                    positions[i] += 1
                    repeats[i] = 0

        active = [i for i in active if positions[i] < limits[i]]

    return list(zip(hyps, token_frames))


# ── Full Model (v3) ─────────────────────────────────────────────

CTC_CLASSES = 257
RNNT_CLASSES = 1025


class GigaAMMLX(nn.Module):
    """
    GigaAM v3 e2e on Apple MLX.

    220M parameter Conformer encoder for Russian ASR.
    Supports CTC (fast) and RNNT (higher quality) decoding.
    """

    def __init__(self, model_type: str = "ctc"):
        super().__init__()
        self.model_type = model_type
        self.encoder = ConformerEncoder()

        if model_type == "ctc":
            self.num_classes = CTC_CLASSES
            self.head = CTCHead(num_classes=CTC_CLASSES)
        elif model_type == "rnnt":
            self.num_classes = RNNT_CLASSES
            self.decoder = RNNTDecoder(pred_hidden=320, num_classes=RNNT_CLASSES)
            self.joint = RNNTJoint(
                enc_hidden=768, pred_hidden=320,
                joint_hidden=320, num_classes=RNNT_CLASSES,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Use 'ctc' or 'rnnt'.")

    def encode(
        self, features: mx.array, lengths: Optional[mx.array] = None
    ) -> Tuple[mx.array, Union[int, mx.array]]:
        """Run conformer encoder. Input: (B, T, 64) mel spectrogram."""
        return self.encoder(features, lengths=lengths)

    def decode(self, encoded: mx.array, seq_len: int) -> List[int]:
        """Decode using the model's head (CTC or RNNT)."""
        if self.model_type == "ctc":
            return ctc_greedy_decode(self.head, encoded, seq_len, self.num_classes - 1)
        return rnnt_greedy_decode(self.decoder, self.joint, encoded, seq_len)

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
            self.decoder, self.joint, encoded, seq_len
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
        return rnnt_greedy_decode_batch(self.decoder, self.joint, encoded, seq_lens)

    # Keep backward compat
    def ctc_decode(self, encoded: mx.array, seq_len: int) -> List[int]:
        return ctc_greedy_decode(self.head, encoded, seq_len, self.num_classes - 1)
