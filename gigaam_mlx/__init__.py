"""GigaAM-MLX: Fast Russian & English speech recognition on Apple Silicon."""

from typing import Optional, Tuple, Union
import warnings

import mlx.core as mx

from .audio import compute_mel, load_audio
from .model import GigaAMMLX
from .transcribe import transcribe_file
from .zapformer import CharTokenizer, GigaAMStream, GigaAMv4MLX, V4_E2E_CTC_VOCAB

__version__ = "0.2.1"

__all__ = [
    "GigaAMMLX",
    "GigaAMv4MLX",
    "GigaAMStream",
    "CharTokenizer",
    "load_audio",
    "compute_mel",
    "transcribe_file",
    "load_model",
    "transcribe",
    "REPOS",
]

REPOS = {
    "ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
    "rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v4_e2e_ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
    "v4_e2e_rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v3_e2e_ctc": "aystream/GigaAM-v3-e2e-ctc-mlx",
    "v3_e2e_rnnt": "aystream/GigaAM-v3-e2e-rnnt-mlx",
}

ALIASES = {
    "ctc": "v4_e2e_ctc",
    "rnnt": "v4_e2e_rnnt",
    "v4_ctc": "v4_e2e_ctc",
    "v4_rnnt": "v4_e2e_rnnt",
    "v3_ctc": "v3_e2e_ctc",
    "v3_rnnt": "v3_e2e_rnnt",
}


def _resolve_model_spec(model_type: str) -> Tuple[str, str, str]:
    """Resolve alias or canonical variant into (canonical, version, head_type)."""
    canonical = ALIASES.get(model_type, model_type)
    if canonical not in REPOS or canonical in ("ctc", "rnnt"):
        valid = ", ".join(list(ALIASES) + [k for k in REPOS if k not in ("ctc", "rnnt")])
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from: {valid}")
    version = "v4" if canonical.startswith("v4_") else "v3"
    head_type = "ctc" if canonical.endswith("_ctc") else "rnnt"
    return canonical, version, head_type


def _find_weights_path(model_dir: str, canonical: str, version: str, head_type: str) -> str:
    import os

    candidates = [
        f"weights_{canonical}.safetensors",
        f"weights_{version}_{head_type}.safetensors",
    ]
    if version == "v3":
        candidates.append(f"weights_{head_type}.safetensors")
    candidates.append("weights.safetensors")

    for name in candidates:
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Weights not found in {model_dir} (checked {candidates})")


def _find_tokenizer_path(model_dir: str, canonical: str, version: str, head_type: str) -> str:
    import os

    candidates = [
        f"tokenizer_{canonical}.model",
        f"tokenizer_{version}_{head_type}.model",
    ]
    if version == "v3":
        candidates.append(f"tokenizer_{head_type}.model")
    candidates.extend(["e2e_tokenizer.model", "tokenizer.model"])

    for name in candidates:
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Tokenizer not found in {model_dir} (checked {candidates})")


def _parse_dtype(dtype: Optional[Union[str, mx.Dtype]]) -> mx.Dtype:
    if dtype is None or dtype == "float32" or dtype == mx.float32:
        return mx.float32
    if dtype == "float16" or dtype == mx.float16:
        return mx.float16
    raise ValueError(f"Unsupported dtype '{dtype}'. Use 'float32', 'float16', mx.float32, or mx.float16.")


def load_model(
    model_type: str = "ctc",
    repo_id: Optional[str] = None,
    dtype: Optional[Union[str, mx.Dtype]] = None,
):
    """
    Load GigaAM MLX model and tokenizer.

    Args:
        model_type: Variant or alias:
            "ctc" / "rnnt" (GigaAM-v4 defaults),
            "v4_ctc", "v4_rnnt", "v4_e2e_ctc", "v4_e2e_rnnt",
            "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt".
        repo_id: HuggingFace repo ID or local path (auto-selected if None)
        dtype: Optional runtime compute dtype ("float32" / mx.float32 or "float16" / mx.float16).
            Defaults to "float32" for exact numerical parity with PyTorch.

    Returns:
        tuple: (model, tokenizer)
    """
    import json
    import os
    from sentencepiece import SentencePieceProcessor

    canonical, version, head_type = _resolve_model_spec(model_type)
    explicit_repo = repo_id is not None
    if repo_id is None:
        repo_id = REPOS[canonical]

    if os.path.isdir(repo_id):
        model_dir = repo_id
    else:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(repo_id)

    weights_path = _find_weights_path(model_dir, canonical, version, head_type)
    weights = mx.load(weights_path)

    cfg = {}
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)

    # Auto-detect architecture when pointing at a custom repo_id/local directory
    if explicit_repo:
        detected_version = version
        detected_head = head_type
        if "encoder.encoder_embed.conv1.weight" in weights:
            detected_version = "v4"
        elif "encoder.pre_encode.conv1.weight" in weights:
            detected_version = "v3"
        elif cfg.get("version") in ("v3", "v4"):
            detected_version = cfg["version"]
        if "head.decoder_layers.weight" in weights:
            detected_head = "ctc"
        elif "decoder.embed.weight" in weights:
            detected_head = "rnnt"

        if detected_version != version or detected_head != head_type:
            warnings.warn(
                f"Requested model_type='{model_type}' ({version}_{head_type}), but weights in "
                f"'{weights_path}' match {detected_version}_{detected_head}; loading {detected_version}_{detected_head}.",
                stacklevel=2,
            )
            version = detected_version
            head_type = detected_head

    target_mx_dtype = _parse_dtype(dtype)
    cast_weights = [
        (
            k,
            v.astype(target_mx_dtype)
            if mx.issubdtype(v.dtype, mx.floating) and v.dtype != target_mx_dtype
            else v,
        )
        for k, v in weights.items()
    ]

    model = GigaAMv4MLX(model_type=head_type) if version == "v4" else GigaAMMLX(model_type=head_type)
    model.load_weights(cast_weights)
    mx.eval(model.parameters())

    if version == "v4" and head_type == "ctc":
        vocab = cfg.get("vocabulary") if cfg.get("version") == "v4" else None
        tokenizer = CharTokenizer(vocab if vocab else V4_E2E_CTC_VOCAB)
    else:
        tokenizer_path = _find_tokenizer_path(model_dir, canonical, version, head_type)
        tokenizer = SentencePieceProcessor()
        tokenizer.load(tokenizer_path)

    return model, tokenizer


def transcribe(model, tokenizer, audio_path: str) -> str:
    """
    Transcribe an audio or video file of any duration (chunked at silence points).

    Args:
        model: GigaAMMLX or GigaAMv4MLX model instance
        tokenizer: SentencePieceProcessor or CharTokenizer
        audio_path: Path to audio/video file (any format ffmpeg supports)

    Returns:
        Transcribed text
    """
    segments = transcribe_file(
        audio_path, model=model, tokenizer=tokenizer, verbose=False
    )
    return " ".join(s["text"].strip() for s in segments if s["text"].strip())
