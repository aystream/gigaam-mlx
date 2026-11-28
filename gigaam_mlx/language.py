"""Language conditioning layers for GigaAM-Multilingual-v2 on Apple MLX."""

from collections.abc import Mapping
import json
import math
from typing import Dict, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MULTILINGUAL_V2_LANGUAGES: tuple[str, ...] = (
    "ru",
    "en",
    "kk",
    "ky",
    "uz",
    "be",
    "fr",
    "es",
    "ba",
    "ka",
    "hy",
    "ro",
    "tk",
    "az",
    "tg",
    "de",
    "it",
    "nl",
    "pl",
    "pt",
    "tt",
)

LanguageSpec = Union[str, Sequence[str], Mapping[str, float]]


class LanguageEmbedding(nn.Module):
    """Map language tag(s) or mixtures onto learned slot embeddings."""

    def __init__(
        self,
        languages: Sequence[str] = MULTILINGUAL_V2_LANGUAGES,
        num_slots: int = 32,
        embedding_dim: int = 128,
        default_tag: Optional[LanguageSpec] = None,
    ):
        super().__init__()
        self.languages = tuple(languages)
        self.num_slots = num_slots
        self.embedding_dim = embedding_dim
        self.slots: Dict[str, int] = {
            "auto": 0,
            **{code: i + 1 for i, code in enumerate(self.languages)},
        }
        if default_tag is not None and not isinstance(default_tag, (str, Mapping)):
            raise ValueError(
                "Default language must be a string (e.g. 'ru', 'ru-en') or mapping (e.g. {'ru': 0.5, 'en': 0.5})."
            )
        self.default: LanguageSpec = "auto" if default_tag is None else default_tag
        self.weight = mx.zeros((num_slots, embedding_dim), dtype=mx.float32)
        self._vector(self.default)

    def _vector(self, tag: LanguageSpec) -> np.ndarray:
        if isinstance(tag, str):
            stripped = tag.lstrip()
            if stripped.startswith("{"):
                parsed = json.loads(stripped)
                if not isinstance(parsed, Mapping):
                    raise ValueError("JSON object expected for language weights.")
                tag = parsed
            elif stripped.startswith("["):
                values = json.loads(stripped)
                if not isinstance(values, list):
                    raise ValueError("JSON list expected for language tags.")
            else:
                values = [tag]
        elif not isinstance(tag, Mapping):
            if not isinstance(tag, Sequence):
                raise ValueError(f"Invalid language specification: {tag!r}")
            values = tag

        if not isinstance(tag, Mapping):
            codes: Dict[str, float] = {}
            for value in values:
                if not isinstance(value, str):
                    raise ValueError(f"Language code must be a string, got {value!r}")
                for code in value.strip().lower().split("-"):
                    if code:
                        codes[code] = 1.0
            tag = codes
        if not tag:
            raise ValueError("Language specification cannot be empty.")

        vec = [0.0] * self.num_slots
        for raw_code, value in tag.items():
            if not isinstance(raw_code, str):
                raise ValueError(f"Language code must be a string, got {raw_code!r}")
            code = raw_code.strip().lower()
            if code == "kz":
                code = "kk"
            if code not in self.slots:
                valid = ", ".join(["auto", *self.languages])
                raise ValueError(f"Unknown language '{raw_code}'. Choose from: {valid}")
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    f"Language weight for '{raw_code}' must be finite and >= 0, got {value!r}"
                )
            try:
                weight = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Language weight for '{raw_code}' must be finite and >= 0, got {value!r}"
                ) from exc
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"Language weight for '{raw_code}' must be finite and >= 0, got {value!r}"
                )
            vec[self.slots[code]] += weight

        total = sum(vec)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("Language weights must sum to a finite value > 0.")
        return np.asarray([v / total for v in vec], dtype=np.float32)

    def encode_tags(
        self,
        language: Optional[Union[LanguageSpec, Sequence[LanguageSpec]]],
        batch_size: int = 1,
    ) -> mx.array:
        """Convert language tag or per-item sequence into normalized one-hot/mixture vectors."""
        resolved = self.default if language is None else language
        tags: Sequence[LanguageSpec] = (
            [resolved] * batch_size
            if isinstance(resolved, (str, Mapping))
            else resolved
        )
        if isinstance(tags, (str, Mapping)) or not isinstance(tags, Sequence):
            raise ValueError(f"Invalid language specification: {resolved!r}")
        if len(tags) != batch_size:
            raise ValueError(f"Expected {batch_size} language tags, got {len(tags)}")
        stacked = np.stack([self._vector(t) for t in tags], axis=0)
        return mx.array(stacked, dtype=mx.float32)

    def __call__(
        self,
        language: Optional[Union[LanguageSpec, Sequence[LanguageSpec]]] = None,
        batch_size: int = 1,
    ) -> mx.array:
        vectors = self.encode_tags(language, batch_size=batch_size)
        return vectors @ self.weight.astype(mx.float32)


class LanguageFiLM(nn.Module):
    """Layer-wise feature-wise linear modulation conditioned on language embeddings."""

    def __init__(
        self,
        layer_dims: Sequence[int],
        embedding_dim: int = 128,
        every_n: int = 4,
        placement: str = "every_n",
        layers: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        if placement == "custom":
            if layers is None:
                raise ValueError("layers must be provided when placement='custom'")
            target_layers: Sequence[int] = layers
        elif placement == "all":
            target_layers = range(len(layer_dims))
        else:
            target_layers = range(every_n - 1, len(layer_dims), every_n)

        self.projections: Dict[str, nn.Linear] = {
            f"layer_{i}": nn.Linear(embedding_dim, 2 * layer_dims[i])
            for i in target_layers
        }

    def __call__(self, hidden: mx.array, index: int, embedding: mx.array) -> mx.array:
        proj = self.projections.get(f"layer_{index}")
        if proj is None:
            return hidden
        params = proj(embedding.astype(hidden.dtype)).astype(hidden.dtype)
        gamma, beta = mx.split(params[:, None, :], 2, axis=-1)
        return (hidden * (1.0 + gamma) + beta).astype(hidden.dtype)


class LanguageLateFusion(nn.Module):
    """Post-encoder residual MLP fusing frame states with language embeddings in FP32."""

    def __init__(
        self,
        width: int = 1024,
        embedding_dim: int = 128,
        hidden: int = 2048,
    ):
        super().__init__()
        self.fc1 = nn.Linear(width + embedding_dim, hidden)
        self.fc2 = nn.Linear(hidden, width)

    @staticmethod
    def _linear_f32(x: mx.array, layer: nn.Linear) -> mx.array:
        y = x @ layer.weight.astype(mx.float32).T
        if "bias" in layer:
            y = y + layer.bias.astype(mx.float32)
        return y

    def __call__(self, encoded: mx.array, embedding: mx.array) -> mx.array:
        enc_f = encoded.astype(mx.float32)
        frames = mx.transpose(enc_f, (0, 2, 1))  # (B, T, D)
        lang_f = mx.broadcast_to(
            embedding.astype(mx.float32)[:, None, :],
            (frames.shape[0], frames.shape[1], embedding.shape[-1]),
        )
        h = nn.relu(self._linear_f32(mx.concatenate([frames, lang_f], axis=-1), self.fc1))
        delta = self._linear_f32(h, self.fc2)
        return (enc_f + mx.transpose(delta, (0, 2, 1))).astype(encoded.dtype)
