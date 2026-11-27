"""Pure-MLX Conformer Voice Activity Detection (GigaAM-VAD) and segmentation."""

import math
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .audio import HOP_LENGTH, N_MELS, SAMPLE_RATE, WIN_LENGTH, compute_mel
from .model import CTCHead, ConformerEncoder

VAD_CKPT_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/vad.ckpt"
VAD_CKPT_MD5 = "de4f63d34555b07278c7e3022e2b4b7f"
VAD_WINDOW_SEC = 10.0
VAD_SUBSAMPLING_FACTOR = 4
VAD_STEP_SEC = VAD_SUBSAMPLING_FACTOR * HOP_LENGTH / SAMPLE_RATE


class GigaAMVADMLX(nn.Module):
    """Pure-MLX 1.33M Conformer VAD operating on independent 10-second windows."""

    def __init__(self):
        super().__init__()
        self.encoder = ConformerEncoder(
            feat_in=N_MELS,
            n_layers=5,
            d_model=128,
            n_heads=4,
            ff_expansion_factor=2,
            conv_kernel_size=15,
            subs_kernel_size=3,
            rope_base=10000,
        )
        self.head = CTCHead(feat_in=128, num_classes=1)
        self.window_sec = VAD_WINDOW_SEC
        self.subsampling_factor = VAD_SUBSAMPLING_FACTOR
        self.step_sec = VAD_STEP_SEC

    def __call__(
        self, features: mx.array, lengths: Optional[mx.array] = None
    ) -> mx.array:
        """Compute per-step raw speech logits of shape (B, T_out)."""
        encoded, _ = self.encoder(features, lengths=lengths)
        x = mx.transpose(
            encoded.astype(self.head.decoder_layers.weight.dtype), (0, 2, 1)
        )
        return self.head.decoder_layers(x)[..., 0]

    def speech_probs(self, audio: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Compute frame-level speech probabilities (at 40ms step) for 16kHz mono PCM."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        wav = np.ascontiguousarray(audio, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError(f"Expected 1D mono audio, got shape {wav.shape}")
        if wav.size < WIN_LENGTH:
            return np.empty(0, dtype=np.float32)

        frames = (wav.size - WIN_LENGTH) // HOP_LENGTH + 1
        step_samples = self.subsampling_factor * HOP_LENGTH
        window_steps = round(self.window_sec * SAMPLE_RATE / step_samples)
        window = window_steps * self.subsampling_factor
        complete, tail_frames = divmod(frames, window)

        def feature_frames(start: int, count: int) -> np.ndarray:
            sample_start = start * HOP_LENGTH
            sample_count = (count - 1) * HOP_LENGTH + WIN_LENGTH
            return compute_mel(
                wav[sample_start : sample_start + sample_count], sr=SAMPLE_RATE
            )

        probs: List[np.ndarray] = []
        for begin in range(0, complete, batch_size):
            n_win = min(batch_size, complete - begin)
            mel = feature_frames(begin * window, n_win * window)
            batch = np.ascontiguousarray(mel.reshape(n_win, window, N_MELS))
            p = mx.sigmoid(self(mx.array(batch))).reshape(-1)
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))

        if tail_frames:
            tail = feature_frames(complete * window, tail_frames)
            p = mx.sigmoid(self(mx.array(tail[np.newaxis]))).reshape(-1)
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))

        if not probs:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(probs).astype(np.float32, copy=False)


def speech_timestamps(
    probs: np.ndarray,
    step_sec: float,
    duration: float,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> List[Tuple[float, float]]:
    """Speech intervals in seconds using hysteresis and the native model step grid."""
    min_silence_steps = math.ceil(min_silence_duration / step_sec - 1e-9)
    steps_per_sec = 1.0 / step_sec

    speeches: List[Tuple[float, float]] = []
    triggered, start, temp_end = False, 0, None
    for step, prob in enumerate(np.asarray(probs).tolist()):
        if prob >= threshold:
            temp_end = None
            if not triggered:
                triggered, start = True, step
            continue
        if prob < neg_threshold and triggered:
            if temp_end is None:
                temp_end = step
            if step - temp_end + 1 < min_silence_steps:
                continue
            if (temp_end - start) * step_sec > min_speech_duration:
                speeches.append((start / steps_per_sec, temp_end / steps_per_sec))
            temp_end, triggered = None, False

    if triggered and duration - start / steps_per_sec > min_speech_duration:
        speeches.append((start / steps_per_sec, duration))
    return speeches


def _min_prob_cuts(
    start: float,
    end: float,
    probs: np.ndarray,
    steps_per_sec: float,
    limit: float,
    margin: float,
) -> List[float]:
    """Split long speech at minimum-probability steps while respecting margins."""
    if end - start <= limit:
        return []
    parts = math.ceil((end - start) / limit)
    n_probs = len(probs)
    steps = [
        k
        for k in range(
            math.ceil((start + margin) * steps_per_sec - 1e-9),
            math.ceil((end - margin) * steps_per_sec - 1e-9),
        )
        if 0 <= k < n_probs
        and math.ceil((k / steps_per_sec - start) / limit)
        + math.ceil((end - k / steps_per_sec) / limit)
        == parts
    ]
    if not steps:
        return [start + (end - start) * q / parts for q in range(1, parts)]
    cut = min(steps, key=lambda k: probs[k]) / steps_per_sec
    return [
        *_min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin),
        cut,
        *_min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin),
    ]


def segment_audio_vad(
    audio: np.ndarray,
    vad_model: GigaAMVADMLX,
    sr: int = SAMPLE_RATE,
    merge_gap: float = 0.7,
    pad: float = 0.2,
    strict_limit_duration: float = 30.0,
    vad_batch_size: int = 32,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> List[dict]:
    """Merge padded speech segments and split long spans at pauses or min speech prob."""
    if strict_limit_duration <= max(2 * pad, merge_gap) + 0.1:
        raise ValueError(
            f"strict_limit_duration ({strict_limit_duration}) must exceed max(2*pad, merge_gap) + 0.1"
        )

    wav = np.asarray(audio, dtype=np.float32)
    total_samples = int(wav.shape[0])
    if total_samples < WIN_LENGTH:
        return []

    probs = vad_model.speech_probs(wav, batch_size=vad_batch_size)
    step_sec = vad_model.step_sec
    total = total_samples / sr

    speech = speech_timestamps(
        probs,
        step_sec,
        total,
        threshold=threshold,
        neg_threshold=neg_threshold,
        min_speech_duration=min_speech_duration,
        min_silence_duration=min_silence_duration,
    )
    if not speech:
        return []

    inner = strict_limit_duration - max(2 * pad, merge_gap) - 1e-3
    margin = 0.1 * strict_limit_duration

    segs: List[Tuple[float, float]] = []
    for start, end in speech:
        cuts = _min_prob_cuts(start, end, probs, 1.0 / step_sec, inner, margin)
        edges = [start, *cuts, end]
        segs.extend(zip(edges, edges[1:]))

    groups: List[List[int]] = []
    for q in range(len(segs)):
        if groups and segs[q][0] - segs[q - 1][1] <= merge_gap + 1e-9:
            groups[-1][1] = q
        else:
            groups.append([q, q])

    boundaries: List[Tuple[float, float]] = []
    for i, j in groups:
        start, end = max(0.0, segs[i][0] - pad), min(total, segs[j][1] + pad)
        k = i
        while end - start > strict_limit_duration + 1e-9:
            cands = []
            for m in range(k, j):
                mid = (segs[m][1] + segs[m + 1][0]) / 2.0
                if mid - start > strict_limit_duration + 1e-9:
                    break
                cands.append((segs[m + 1][0] - segs[m][1], mid, m))
            if not cands:
                mid = min(start + strict_limit_duration, end)
                boundaries.append((start, mid))
                start = mid
                continue
            _, mid, m = max(cands)
            boundaries.append((start, mid))
            start, k = mid, m + 1
        boundaries.append((start, end))

    chunks: List[dict] = []
    for s, e in boundaries:
        start_sample = max(0, min(total_samples, round(s * sr)))
        end_sample = max(start_sample, min(total_samples, round(e * sr)))
        if end_sample <= start_sample:
            continue
        chunks.append(
            {
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_sec": start_sample / sr,
                "end_sec": end_sample / sr,
            }
        )
    return chunks
