"""Audio loading, silence chunking, and mel spectrogram computation (pure NumPy + ffmpeg)."""

import shutil
import subprocess

import numpy as np

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 320
HOP_LENGTH = 160
WIN_LENGTH = 320

_MEL_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    win_length: int = WIN_LENGTH,
    n_mels: int = N_MELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build and cache periodic Hann window + HTK mel basis matching librosa/torchaudio."""
    key = (sr, n_fft, win_length, n_mels)
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached

    window = (
        0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float64) / win_length)
    ).astype(np.float32)

    m_min = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
    m_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mels = np.linspace(m_min, m_max, n_mels + 2)
    f_pts = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / f_diff[:-1, None]
    upper = ramps[2:] / f_diff[1:, None]
    mel_basis = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)

    cached = (window, mel_basis)
    _MEL_CACHE[key] = cached
    return cached


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Load audio from any file (video, audio) via ffmpeg.

    Returns 16kHz mono float32 numpy array normalized to [-1, 1].
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg not found. Install it: brew install ffmpeg (macOS) "
            "or apt install ffmpeg (Linux)"
        )

    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0",
        "-i", path,
        "-vn", "-sn", "-dn",
        "-f", "s16le", "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(sr), "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed to load audio: {e.stderr[:200]}") from e

    return np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def compute_mel(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Compute log-mel spectrogram matching GigaAM's FeatureExtractor.

    Returns (T, 64) float32 array.
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if len(audio) < WIN_LENGTH:
        return np.zeros((0, N_MELS), dtype=np.float32)

    window, mel_basis = _get_mel_filterbank(sr=sr)
    frames = np.lib.stride_tricks.sliding_window_view(audio, WIN_LENGTH)[::HOP_LENGTH]
    spec = np.fft.rfft(frames * window, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = power @ mel_basis.T
    return np.log(np.clip(mel, 1e-9, 1e9)).astype(np.float32)


def split_audio(
    audio: np.ndarray, max_chunk_sec: float = 20.0, sr: int = SAMPLE_RATE
) -> list[dict]:
    """Split audio at silence points into chunks <= max_chunk_sec."""
    chunk_samples = int(max_chunk_sec * sr)
    min_silence = int(0.3 * sr)
    total = len(audio)
    chunks = []
    start = 0

    while start < total:
        end = min(start + chunk_samples, total)
        if end < total:
            search_start = max(start + chunk_samples // 2, start)
            window = np.abs(audio[search_start:end])
            if len(window) > min_silence:
                csum = np.empty(len(window) + 1, dtype=np.float64)
                csum[0] = 0.0
                np.cumsum(window, out=csum[1:])
                energy = csum[min_silence:] - csum[:-min_silence]
                best = int(np.argmin(energy))
                end = search_start + best + min_silence // 2

        chunks.append({
            "start_sample": start,
            "end_sample": end,
            "start_sec": start / sr,
            "end_sec": end / sr,
        })
        start = end

    return chunks
