"""GigaAM-MLX: Fast Russian & English speech recognition on Apple Silicon."""

from typing import Optional, Tuple, Union
import warnings

import mlx.core as mx

from .audio import compute_mel, load_audio
from .language import (
    MULTILINGUAL_V2_LANGUAGES,
    LanguageEmbedding,
    LanguageFiLM,
    LanguageLateFusion,
    LanguageSpec,
)
from .model import GigaAMMLX
from .timestamps import compute_frame_shift, frames_to_words
from .transcribe import transcribe_file
from .vad import GigaAMVADMLX, segment_audio_vad, speech_timestamps
from .zapformer import (
    CharTokenizer,
    GigaAMMultilingualV2MLX,
    GigaAMStream,
    GigaAMv4MLX,
    V4_E2E_CTC_VOCAB,
)

__version__ = "0.4.1"

__all__ = [
    "GigaAMMLX",
    "GigaAMv4MLX",
    "GigaAMMultilingualV2MLX",
    "GigaAMVADMLX",
    "GigaAMStream",
    "CharTokenizer",
    "LanguageEmbedding",
    "LanguageFiLM",
    "LanguageLateFusion",
    "MULTILINGUAL_V2_LANGUAGES",
    "load_audio",
    "compute_mel",
    "compute_frame_shift",
    "frames_to_words",
    "segment_audio_vad",
    "speech_timestamps",
    "transcribe_file",
    "load_model",
    "load_vad_model",
    "transcribe",
    "REPOS",
    "VAD_REPO",
]

VAD_REPO = "aystream/GigaAM-VAD-mlx"

REPOS = {
    "ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
    "rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v4_e2e_ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
    "v4_e2e_rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v3_e2e_ctc": "aystream/GigaAM-v3-e2e-ctc-mlx",
    "v3_e2e_rnnt": "aystream/GigaAM-v3-e2e-rnnt-mlx",
    "multilingual_v2_rnnt": "aystream/GigaAM-Multilingual-v2-mlx",
}

ALIASES = {
    "ctc": "v4_e2e_ctc",
    "rnnt": "v4_e2e_rnnt",
    "v4_ctc": "v4_e2e_ctc",
    "v4_rnnt": "v4_e2e_rnnt",
    "v3_ctc": "v3_e2e_ctc",
    "v3_rnnt": "v3_e2e_rnnt",
    "multilingual": "multilingual_v2_rnnt",
    "multilingual_rnnt": "multilingual_v2_rnnt",
    "multilingual_v2": "multilingual_v2_rnnt",
    "v2_multilingual_rnnt": "multilingual_v2_rnnt",
}


def _resolve_model_spec(model_type: str) -> Tuple[str, str, str]:
    """Resolve alias or canonical variant into (canonical, version, head_type)."""
    canonical = ALIASES.get(model_type, model_type)
    if canonical not in REPOS or canonical in ("ctc", "rnnt"):
        valid = ", ".join(list(ALIASES) + [k for k in REPOS if k not in ("ctc", "rnnt")])
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from: {valid}")
    if canonical == "multilingual_v2_rnnt":
        version = "multilingual_v2"
    elif canonical.startswith("v4_"):
        version = "v4"
    else:
        version = "v3"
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


def _find_tokenizer_path(
    model_dir: str,
    canonical: str,
    version: str,
    head_type: str,
    *,
    weights_path: Optional[str] = None,
    cfg: Optional[dict] = None,
) -> str:
    import os

    is_generic = weights_path is not None and os.path.basename(weights_path) == "weights.safetensors"
    candidates: list[str] = []

    if is_generic:
        tok_cfg = cfg.get("tokenizer") if isinstance(cfg, dict) else None
        if isinstance(tok_cfg, str) and tok_cfg.strip():
            candidates.append(os.path.basename(tok_cfg))
        candidates.extend(["tokenizer.model", "e2e_tokenizer.model"])
        candidates.extend([
            f"tokenizer_{canonical}.model",
            f"tokenizer_{version}_{head_type}.model",
        ])
        if version == "v3":
            candidates.append(f"tokenizer_{head_type}.model")
    else:
        if weights_path is not None:
            base = os.path.basename(weights_path)
            if base.startswith("weights_") and base.endswith(".safetensors"):
                stem = base.removeprefix("weights_").removesuffix(".safetensors")
                if stem:
                    candidates.append(f"tokenizer_{stem}.model")
        candidates.extend([
            f"tokenizer_{canonical}.model",
            f"tokenizer_{version}_{head_type}.model",
        ])
        if version == "v3":
            candidates.append(f"tokenizer_{head_type}.model")
        candidates.extend(["e2e_tokenizer.model", "tokenizer.model"])

    ordered = list(dict.fromkeys(candidates))
    for name in ordered:
        path = os.path.join(model_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Tokenizer not found in {model_dir} (checked {ordered})")


def _parse_dtype(dtype: Optional[Union[str, mx.Dtype]]) -> mx.Dtype:
    if dtype is None or dtype == "float32" or dtype == mx.float32:
        return mx.float32
    if dtype == "float16" or dtype == mx.float16:
        return mx.float16
    raise ValueError(f"Unsupported dtype '{dtype}'. Use 'float32', 'float16', mx.float32, or mx.float16.")


_KEEP_FP32_PREFIXES = ("language_embedding.", "language_fusion.")


def _cast_weights(weights: dict, dtype: Optional[Union[str, mx.Dtype]]) -> list[tuple[str, mx.array]]:
    target_mx_dtype = _parse_dtype(dtype)
    casted = []
    for k, v in weights.items():
        # Keep language embedding & FP32 late fusion in float32 (matching upstream fp16_encoder).
        desired = mx.float32 if k.startswith(_KEEP_FP32_PREFIXES) else target_mx_dtype
        if mx.issubdtype(v.dtype, mx.floating) and v.dtype != desired:
            casted.append((k, v.astype(desired)))
        else:
            casted.append((k, v))
    return casted


def load_model(
    model_type: str = "ctc",
    repo_id: Optional[str] = None,
    dtype: Optional[Union[str, mx.Dtype]] = None,
    language: Optional[LanguageSpec] = None,
):
    """
    Load GigaAM MLX model and tokenizer.

    Args:
        model_type: Variant or alias:
            "ctc" / "rnnt" (GigaAM-v4 defaults),
            "v4_ctc", "v4_rnnt", "v4_e2e_ctc", "v4_e2e_rnnt",
            "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt",
            "multilingual", "multilingual_rnnt", "multilingual_v2", "multilingual_v2_rnnt".
        repo_id: HuggingFace repo ID or local path (auto-selected if None)
        dtype: Optional runtime compute dtype ("float32" / mx.float32 or "float16" / mx.float16).
            Defaults to "float32" for exact numerical parity with PyTorch.
        language: Optional default language tag/mixture for Multilingual-v2
            (e.g. "auto", "ru", "en", "kk", ...).

    Returns:
        tuple: (model, tokenizer)
    """
    import json
    import os
    from sentencepiece import SentencePieceProcessor

    canonical, version, head_type = _resolve_model_spec(model_type)
    _parse_dtype(dtype)
    explicit_repo = repo_id is not None
    if language is not None and (version == "multilingual_v2" or explicit_repo):
        LanguageEmbedding(default_tag=language)
    if repo_id is None:
        repo_id = REPOS[canonical]

    if os.path.isdir(repo_id):
        model_dir = repo_id
    else:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(repo_id)

    weights_path = _find_weights_path(model_dir, canonical, version, head_type)
    weights = mx.load(weights_path)
    is_generic_weights = os.path.basename(weights_path) == "weights.safetensors"

    cfg = {}
    if is_generic_weights:
        cfg_path = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)

    # Auto-detect architecture when pointing at a custom repo_id/local directory.
    # Prefer decisive tensor keys over generic config.json hints.
    if explicit_repo:
        detected_version = version
        detected_head = head_type
        if "language_embedding.weight" in weights:
            detected_version = "multilingual_v2"
        elif "encoder.encoder_embed.conv1.weight" in weights:
            detected_version = "v4"
        elif "encoder.pre_encode.conv1.weight" in weights:
            detected_version = "v3"
        elif cfg.get("version") in ("v3", "v4", "multilingual_v2"):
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

    resolved_canonical = (
        "multilingual_v2_rnnt"
        if version == "multilingual_v2"
        else f"{version}_e2e_{head_type}"
    )

    if language is not None and version != "multilingual_v2":
        warnings.warn(
            f"language='{language}' is only supported for multilingual_v2 models; ignoring.",
            stacklevel=2,
        )

    if version == "multilingual_v2":
        model = GigaAMMultilingualV2MLX(default_language=language)
    elif version == "v4":
        model = GigaAMv4MLX(model_type=head_type)
    else:
        model = GigaAMMLX(model_type=head_type)

    model.load_weights(_cast_weights(weights, dtype))
    mx.eval(model.parameters())

    if version == "v4" and head_type == "ctc":
        vocab = cfg.get("vocabulary") if cfg.get("version") == "v4" else None
        tokenizer = CharTokenizer(vocab if vocab else V4_E2E_CTC_VOCAB)
    else:
        tokenizer_path = _find_tokenizer_path(
            model_dir,
            resolved_canonical,
            version,
            head_type,
            weights_path=weights_path,
            cfg=cfg,
        )
        tokenizer = SentencePieceProcessor()
        tokenizer.load(tokenizer_path)
        expected_vocab = model.num_classes - 1
        actual_vocab = tokenizer.get_piece_size()
        if actual_vocab != expected_vocab:
            raise ValueError(
                f"Tokenizer '{tokenizer_path}' has {actual_vocab} pieces, expected "
                f"{expected_vocab} for {version}_{head_type} ({weights_path})."
            )

    return model, tokenizer


def load_vad_model(
    repo_id: Optional[str] = None,
    dtype: Optional[Union[str, mx.Dtype]] = None,
) -> GigaAMVADMLX:
    """Load pure-MLX GigaAM Conformer VAD weights from file, directory, HF repo, or local cache."""
    import json
    import os

    candidates = ("weights_vad.safetensors", "weights.safetensors")

    if repo_id is None:
        cache_dir = os.path.expanduser("~/.cache/gigaam-mlx")
        cache_hit = (
            next(
                (os.path.join(cache_dir, name) for name in candidates if os.path.isfile(os.path.join(cache_dir, name))),
                None,
            )
            if os.path.isdir(cache_dir)
            else None
        )
        if cache_hit is not None:
            model_dir = cache_dir
            weights_path = cache_hit
        else:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(VAD_REPO)
            weights_path = next(
                (os.path.join(model_dir, name) for name in candidates if os.path.isfile(os.path.join(model_dir, name))),
                None,
            )
            if weights_path is None:
                raise FileNotFoundError(f"VAD weights not found in {model_dir} (checked {candidates})")
    else:
        expanded = os.path.expanduser(repo_id)
        if os.path.isfile(expanded):
            model_dir = os.path.dirname(expanded) or "."
            weights_path = expanded
        elif os.path.isdir(expanded):
            model_dir = expanded
            weights_path = next(
                (os.path.join(model_dir, name) for name in candidates if os.path.isfile(os.path.join(model_dir, name))),
                None,
            )
            if weights_path is None:
                raise FileNotFoundError(f"VAD weights not found in {model_dir} (checked {candidates})")
        elif (
            os.path.isabs(expanded)
            or repo_id.startswith(("./", "../", "~"))
            or expanded.endswith(".safetensors")
        ):
            raise FileNotFoundError(f"VAD path not found: {repo_id}")
        else:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(repo_id)
            weights_path = next(
                (os.path.join(model_dir, name) for name in candidates if os.path.isfile(os.path.join(model_dir, name))),
                None,
            )
            if weights_path is None:
                raise FileNotFoundError(f"VAD weights not found in {model_dir} (checked {candidates})")

    if os.path.basename(weights_path) == "weights.safetensors":
        cfg_path = os.path.join(model_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            model_type = cfg.get("model_type")
            if model_type is not None and model_type != "gigaam_vad_mlx":
                raise ValueError(
                    f"Directory '{model_dir}' contains model_type={model_type!r}, not 'gigaam_vad_mlx'."
                )

    weights = mx.load(weights_path)
    model = GigaAMVADMLX()
    model.load_weights(_cast_weights(weights, dtype))
    mx.eval(model.parameters())
    return model


def transcribe(
    model,
    tokenizer,
    audio_path: str,
    *,
    batch_size: int = 4,
    vad: Union[bool, GigaAMVADMLX] = False,
    vad_model: Optional[str] = None,
    language: Optional[LanguageSpec] = None,
) -> str:
    """
    Transcribe an audio or video file of any duration.

    Args:
        model: GigaAMMLX, GigaAMv4MLX, or GigaAMMultilingualV2MLX model instance
        tokenizer: SentencePieceProcessor or CharTokenizer
        audio_path: Path to audio/video file (any format ffmpeg supports)
        batch_size: Number of chunks encoded/decoded in parallel
        vad: Enable Conformer VAD segmentation (bool or preloaded GigaAMVADMLX)
        vad_model: Optional path or HF repo ID for VAD weights
        language: Optional language tag/mixture for Multilingual-v2 ("auto", "ru", "en", ...)

    Returns:
        Transcribed text
    """
    segments = transcribe_file(
        audio_path,
        model=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        vad=vad,
        vad_model=vad_model,
        language=language,
        verbose=False,
    )
    return " ".join(s["text"].strip() for s in segments if s["text"].strip())
