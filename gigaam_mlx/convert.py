"""Convert GigaAM PyTorch / HuggingFace weights (v4 & v3) to MLX safetensors format.

GigaAM-v4 converts directly from HuggingFace safetensors (no PyTorch required).
GigaAM-v3 conversion requires: pip install gigaam-mlx[convert]
"""

import argparse
import hashlib
import json
import os
import shutil
from typing import Optional

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np


# ── v4 & Multilingual-v2 Converter (Direct from HF safetensors) ────

def _map_v4_tensor(key: str, tensor: mx.array, head: str):
    """Map one ai-sage/GigaAM-v4 or Multilingual-v2 tensor to MLX parameter layout."""
    if ".rope_bank." in key or key.startswith("model.preprocessor."):
        return None

    # Language conditioning (Multilingual-v2)
    if key == "model.language_embedding.weight":
        return "language_embedding.weight", tensor
    if key.startswith("model.encoder.language_film.projections."):
        rest = key.removeprefix("model.encoder.language_film.projections.")
        layer_idx, suffix = rest.split(".", 1)
        return f"encoder.language_film.projections.layer_{layer_idx}.{suffix}", tensor
    if key.startswith("model.encoder.language_film."):
        return key.removeprefix("model."), tensor
    if key == "model.language_fusion.kernel.0.weight":
        return "language_fusion.fc1.weight", tensor
    if key == "model.language_fusion.kernel.0.bias":
        return "language_fusion.fc1.bias", tensor
    if key == "model.language_fusion.kernel.3.weight":
        return "language_fusion.fc2.weight", tensor
    if key == "model.language_fusion.kernel.3.bias":
        return "language_fusion.fc2.bias", tensor

    # Frontend (NHWC Conv2d in MLX vs NCHW in PyTorch)
    if key.startswith("model.encoder.encoder_embed."):
        mlx_key = key.removeprefix("model.")
        if key.endswith(".weight") and (
            ".conv1." in key
            or ".conv2." in key
            or ".conv3." in key
            or ".convnext." in key
        ):
            tensor = mx.transpose(tensor, (0, 2, 3, 1))
        return mlx_key, tensor

    # Encoder stacks & out_norm
    if key.startswith("model.encoder.encoder."):
        mlx_key = key.removeprefix("model.encoder.")
        if mlx_key.endswith(".conv_module.weighted_mean.weights"):
            mlx_key = mlx_key.replace(
                ".conv_module.weighted_mean.weights",
                ".conv_module.weighted_mean_weights",
            )
        elif mlx_key.endswith(".conv_module.depthwise_conv.weight"):
            tensor = mx.transpose(tensor, (0, 2, 1))
        return mlx_key, tensor

    # Head (only extract requested head: e2e or raw)
    head_prefix = f"model.heads.{head}."
    if key.startswith(head_prefix):
        sub = key.removeprefix(head_prefix)
        if sub == "decoder_layers.0.weight":
            return "head.decoder_layers.weight", mx.transpose(tensor, (0, 2, 1))
        if sub == "decoder_layers.0.bias":
            return "head.decoder_layers.bias", tensor
        if sub == "decoder.embed.weight":
            return "decoder.embed.weight", tensor
        if sub == "decoder.lstm.weight_ih_l0":
            return "decoder.lstm.Wx", tensor
        if sub == "decoder.lstm.weight_hh_l0":
            return "decoder.lstm.Wh", tensor
        if sub in ("decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0"):
            return sub, tensor  # Combined below into decoder.lstm.bias
        if sub.startswith("joint.enc."):
            return sub.replace("joint.enc.", "joint.enc_proj."), tensor
        if sub.startswith("joint.pred."):
            return sub.replace("joint.pred.", "joint.pred_proj."), tensor
        if sub.startswith("joint.joint_net.1."):
            return sub.replace("joint.joint_net.1.", "joint.out."), tensor
        raise KeyError(f"Unrecognized Zapformer head tensor: {key}")

    return None


def _convert_zapformer_hf_repo(
    *,
    source_repo: str,
    revision: str,
    model_name: str,
    version: str,
    head: str,
    head_type: str,
    ref_model,
    num_classes: int,
    output_dir: str = ".",
    filename: str = "weights.safetensors",
    tokenizer_filename: Optional[str] = None,
) -> str:
    """Download Zapformer HF safetensors and convert directly to MLX without PyTorch."""
    from huggingface_hub import HfApi, hf_hub_download

    from .zapformer import STREAMING_CONTEXTS_MS, STREAMING_LEFT_CONTEXT

    if tokenizer_filename is None:
        if filename == "weights.safetensors":
            tokenizer_filename = "tokenizer.model"
        else:
            stem = filename.removeprefix("weights_").removesuffix(".safetensors")
            tokenizer_filename = f"tokenizer_{stem}.model"

    source_sha = HfApi().model_info(source_repo, revision=revision).sha
    print(f"Downloading {source_repo} (revision={revision}, sha={source_sha[:12]})...")
    sf_path = hf_hub_download(source_repo, "model.safetensors", revision=source_sha)
    cfg_path = hf_hub_download(source_repo, "config.json", revision=source_sha)
    tok_path = (
        hf_hub_download(source_repo, f"{head}_tokenizer.model", revision=source_sha)
        if head_type == "rnnt"
        else None
    )

    with open(cfg_path, encoding="utf-8") as f:
        pt_cfg = json.load(f)["cfg"]

    print("Converting Zapformer + head weights...")
    raw_weights = mx.load(sf_path)
    weights = {}
    lstm_biases = {}

    for k, v in raw_weights.items():
        mapped = _map_v4_tensor(k, v, head=head)
        if mapped is None:
            continue
        mlx_key, tensor = mapped
        if mlx_key in ("decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0"):
            lstm_biases[mlx_key] = tensor
        else:
            weights[mlx_key] = tensor

    if head_type == "rnnt":
        weights["decoder.lstm.bias"] = (
            lstm_biases["decoder.lstm.bias_ih_l0"].astype(mx.float32)
            + lstm_biases["decoder.lstm.bias_hh_l0"].astype(mx.float32)
        ).astype(lstm_biases["decoder.lstm.bias_ih_l0"].dtype)

    expected = dict(tree_flatten(ref_model.parameters()))
    missing = set(expected.keys()) - set(weights.keys())
    extra = set(weights.keys()) - set(expected.keys())
    if missing or extra:
        raise RuntimeError(
            f"Converted weights mismatch! Missing: {sorted(missing)}, Extra: {sorted(extra)}"
        )
    for k, exp_arr in expected.items():
        if weights[k].shape != exp_arr.shape:
            raise RuntimeError(
                f"Shape mismatch for {k}: got {weights[k].shape}, expected {exp_arr.shape}"
            )

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    print(f"Saving to {out_path}...")
    mx.save_safetensors(out_path, weights)

    if head_type == "rnnt":
        assert tok_path is not None
        shutil.copy2(tok_path, os.path.join(output_dir, tokenizer_filename))

    total = sum(v.size for v in weights.values())
    if filename == "weights.safetensors":
        enc_cfg = pt_cfg["encoder"]
        config_out = {
            "model_type": "gigaam_mlx",
            "version": version,
            "model_variant": model_name,
            "architecture": "zapformer",
            "framework": "mlx",
            "source_repo": source_repo,
            "source_branch": revision,
            "source_revision": source_sha,
            "encoder": {
                "in_channels": enc_cfg["in_channels"],
                "frontend_channels": enc_cfg["frontend_channels"],
                "downsampling_factor": enc_cfg["downsampling_factor"],
                "encoder_dim": enc_cfg["encoder_dim"],
                "num_encoder_layers": enc_cfg["num_encoder_layers"],
                "num_heads": enc_cfg["num_heads"],
                "query_head_dim": enc_cfg["query_head_dim"],
                "value_head_dim": enc_cfg["value_head_dim"],
                "feedforward_multiple": enc_cfg["feedforward_multiple"],
                "conv_params": enc_cfg["conv_params"],
                "activation": enc_cfg.get("activation", "swish"),
                "streaming_contexts_ms": list(STREAMING_CONTEXTS_MS),
                "left_context": STREAMING_LEFT_CONTEXT,
            },
            "head": {
                "type": head_type,
                "mode": head,
                "num_classes": num_classes,
            },
            "preprocessor": {
                "sample_rate": 16000,
                "n_mels": 64,
                "hop_length": 160,
                "win_length": 320,
                "n_fft": 320,
                "center": False,
            },
            "total_parameters": total,
        }
        if head_type == "ctc":
            config_out["vocabulary"] = pt_cfg["decodings"][head]["vocabulary"]
        else:
            config_out["tokenizer"] = tokenizer_filename
            max_syms = pt_cfg["decodings"][head].get("max_symbols_per_step")
            if max_syms is not None:
                config_out["head"]["max_symbols_per_step"] = int(max_syms)
        if "language_conditioning" in pt_cfg:
            config_out["language_conditioning"] = pt_cfg["language_conditioning"]

        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_out, f, ensure_ascii=False, indent=2)
            f.write("\n")

    print(f"Done! {len(weights)} tensors, {total:,} parameters")
    return out_path


def convert_v4_model(
    model_name: str = "v4_e2e_ctc",
    output_dir: str = ".",
    head: str = "e2e",
    filename: str = "weights.safetensors",
    tokenizer_filename: Optional[str] = None,
) -> str:
    """Download ai-sage/GigaAM-v4 safetensors and convert to MLX format."""
    from .zapformer import GigaAMv4MLX, V4_CTC_CLASSES, V4_RNNT_CLASSES

    head_type = "ctc" if "ctc" in model_name else "rnnt"
    return _convert_zapformer_hf_repo(
        source_repo="ai-sage/GigaAM-v4",
        revision=head_type,
        model_name=model_name,
        version="v4",
        head=head,
        head_type=head_type,
        ref_model=GigaAMv4MLX(model_type=head_type),
        num_classes=V4_CTC_CLASSES if head_type == "ctc" else V4_RNNT_CLASSES,
        output_dir=output_dir,
        filename=filename,
        tokenizer_filename=tokenizer_filename,
    )


def convert_multilingual_v2_model(
    output_dir: str = ".",
    head: str = "e2e",
    filename: str = "weights.safetensors",
    tokenizer_filename: Optional[str] = None,
) -> str:
    """Download ai-sage/GigaAM-Multilingual-v2 safetensors and convert to MLX format."""
    from .zapformer import GigaAMMultilingualV2MLX, MULTILINGUAL_V2_RNNT_CLASSES

    if head != "e2e":
        raise ValueError(f"Only head='e2e' is supported for multilingual_v2_rnnt, got {head!r}")

    return _convert_zapformer_hf_repo(
        source_repo="ai-sage/GigaAM-Multilingual-v2",
        revision="rnnt",
        model_name=f"multilingual_v2_{head}_rnnt" if head != "e2e" else "multilingual_v2_rnnt",
        version="multilingual_v2",
        head=head,
        head_type="rnnt",
        ref_model=GigaAMMultilingualV2MLX(),
        num_classes=MULTILINGUAL_V2_RNNT_CLASSES,
        output_dir=output_dir,
        filename=filename,
        tokenizer_filename=tokenizer_filename,
    )


# ── v3 Converter (PyTorch gigaam package) ────────────────────────

def _conv1d_weights(w) -> np.ndarray:
    """PyTorch Conv1d (C_out, C_in, K) → MLX Conv1d (C_out, K, C_in)."""
    return w.permute(0, 2, 1).detach().cpu().numpy()


def convert_encoder(pt_state: dict, n_layers: int = 16) -> dict:
    """Convert Conformer encoder weights (v3 ASR or VAD)."""
    weights = {}

    # Pre-encode (2x Conv1d subsampling)
    for i, conv_idx in enumerate([0, 2]):
        pt_pfx = f"encoder.pre_encode.conv.{conv_idx}"
        mlx_pfx = f"encoder.pre_encode.conv{i + 1}"
        weights[f"{mlx_pfx}.weight"] = _conv1d_weights(pt_state[f"{pt_pfx}.weight"])
        weights[f"{mlx_pfx}.bias"] = pt_state[f"{pt_pfx}.bias"].detach().cpu().numpy()

    # Conformer layers
    for layer_idx in range(n_layers):
        pt = f"encoder.layers.{layer_idx}"
        mlx = f"encoder.layers.{layer_idx}"

        for name in [
            "norm_feed_forward1", "norm_conv", "norm_self_att",
            "norm_feed_forward2", "norm_out",
        ]:
            for p in ["weight", "bias"]:
                weights[f"{mlx}.{name}.{p}"] = (
                    pt_state[f"{pt}.{name}.{p}"].detach().cpu().numpy()
                )

        for ff in ["feed_forward1", "feed_forward2"]:
            for lin in ["linear1", "linear2"]:
                for p in ["weight", "bias"]:
                    weights[f"{mlx}.{ff}.{lin}.{p}"] = (
                        pt_state[f"{pt}.{ff}.{lin}.{p}"].detach().cpu().numpy()
                    )

        for lin in ["linear_q", "linear_k", "linear_v", "linear_out"]:
            for p in ["weight", "bias"]:
                weights[f"{mlx}.self_attn.{lin}.{p}"] = (
                    pt_state[f"{pt}.self_attn.{lin}.{p}"].detach().cpu().numpy()
                )

        for conv_name in ["pointwise_conv1", "pointwise_conv2"]:
            weights[f"{mlx}.conv.{conv_name}.weight"] = _conv1d_weights(
                pt_state[f"{pt}.conv.{conv_name}.weight"]
            )
            weights[f"{mlx}.conv.{conv_name}.bias"] = (
                pt_state[f"{pt}.conv.{conv_name}.bias"].detach().cpu().numpy()
            )

        weights[f"{mlx}.conv.depthwise_conv.weight"] = _conv1d_weights(
            pt_state[f"{pt}.conv.depthwise_conv.weight"]
        )
        weights[f"{mlx}.conv.depthwise_conv.bias"] = (
            pt_state[f"{pt}.conv.depthwise_conv.bias"].detach().cpu().numpy()
        )

        weights[f"{mlx}.conv.batch_norm.weight"] = (
            pt_state[f"{pt}.conv.batch_norm.weight"].detach().cpu().numpy()
        )
        weights[f"{mlx}.conv.batch_norm.bias"] = (
            pt_state[f"{pt}.conv.batch_norm.bias"].detach().cpu().numpy()
        )

    return weights


def convert_ctc_head(pt_state: dict) -> dict:
    """Convert CTC head weights."""
    return {
        "head.decoder_layers.weight": _conv1d_weights(
            pt_state["head.decoder_layers.0.weight"]
        ),
        "head.decoder_layers.bias": (
            pt_state["head.decoder_layers.0.bias"].detach().cpu().numpy()
        ),
    }


def convert_rnnt_head(pt_state: dict) -> dict:
    """Convert RNNT head weights."""
    weights = {}
    weights["decoder.embed.weight"] = (
        pt_state["head.decoder.embed.weight"].detach().cpu().numpy()
    )
    weight_ih = pt_state["head.decoder.lstm.weight_ih_l0"].detach().cpu().numpy()
    weight_hh = pt_state["head.decoder.lstm.weight_hh_l0"].detach().cpu().numpy()
    bias_ih = pt_state["head.decoder.lstm.bias_ih_l0"].detach().cpu().numpy()
    bias_hh = pt_state["head.decoder.lstm.bias_hh_l0"].detach().cpu().numpy()
    weights["decoder.lstm.Wx"] = weight_ih
    weights["decoder.lstm.Wh"] = weight_hh
    weights["decoder.lstm.bias"] = bias_ih + bias_hh

    for pt_name, mlx_name in [
        ("head.joint.enc", "joint.enc_proj"),
        ("head.joint.pred", "joint.pred_proj"),
    ]:
        weights[f"{mlx_name}.weight"] = pt_state[f"{pt_name}.weight"].detach().cpu().numpy()
        weights[f"{mlx_name}.bias"] = pt_state[f"{pt_name}.bias"].detach().cpu().numpy()
    weights["joint.out.weight"] = pt_state["head.joint.joint_net.1.weight"].detach().cpu().numpy()
    weights["joint.out.bias"] = pt_state["head.joint.joint_net.1.bias"].detach().cpu().numpy()
    return weights


def convert_v3_model(model_name: str, output_dir: str) -> None:
    """Convert GigaAM-v3 PyTorch checkpoint via gigaam package."""
    import ssl
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
    ssl._create_default_https_context = lambda: ssl.create_default_context(
        cafile=certifi.where()
    )

    import gigaam

    model_type = "ctc" if "ctc" in model_name else "rnnt"

    print(f"Loading PyTorch GigaAM {model_name}...")
    pt_model = gigaam.load_model(model_name)
    pt_state = {k: v for k, v in pt_model.named_parameters()}
    for k, v in pt_model.named_buffers():
        pt_state[k] = v

    print("Converting encoder weights...")
    weights = convert_encoder(pt_state)

    print(f"Converting {model_type} head weights...")
    if model_type == "ctc":
        weights.update(convert_ctc_head(pt_state))
    else:
        weights.update(convert_rnnt_head(pt_state))

    mlx_weights = {k: mx.array(v) for k, v in weights.items()}

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "weights.safetensors")
    print(f"Saving to {out_path}...")
    mx.save_safetensors(out_path, mlx_weights)

    tokenizer_src = os.path.expanduser(
        f"~/.cache/gigaam/{model_name}_tokenizer.model"
    )
    tokenizer_dst = os.path.join(output_dir, "tokenizer.model")
    if os.path.exists(tokenizer_src):
        shutil.copy2(tokenizer_src, tokenizer_dst)
        print(f"Copied tokenizer: {tokenizer_dst}")

    total = sum(v.size for v in mlx_weights.values())
    print(f"Done! {len(mlx_weights)} tensors, {total:,} parameters")


def _download_vad_checkpoint(cache_dir: Optional[str] = None) -> str:
    """Download and checksum-verify upstream GigaAM vad.ckpt."""
    import ssl
    import urllib.request
    import certifi

    from .vad import VAD_CKPT_MD5, VAD_CKPT_URL

    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/gigaam-mlx")
    os.makedirs(cache_dir, exist_ok=True)
    ckpt_path = os.path.join(cache_dir, "vad.ckpt")

    def md5_hex(path: str) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        return h.hexdigest()

    if os.path.exists(ckpt_path):
        if md5_hex(ckpt_path) == VAD_CKPT_MD5:
            return ckpt_path
        os.remove(ckpt_path)

    tmp_path = ckpt_path + ".tmp"
    ctx = ssl.create_default_context(cafile=certifi.where())
    print(f"Downloading {VAD_CKPT_URL}...")
    try:
        with (
            urllib.request.urlopen(VAD_CKPT_URL, context=ctx, timeout=60) as src,
            open(tmp_path, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        os.replace(tmp_path, ckpt_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    actual = md5_hex(ckpt_path)
    if actual != VAD_CKPT_MD5:
        os.remove(ckpt_path)
        raise RuntimeError(
            f"VAD checkpoint MD5 mismatch: got {actual}, expected {VAD_CKPT_MD5}"
        )
    return ckpt_path


def _validate_vad_encoder_cfg(enc_cfg: dict) -> int:
    """Ensure PyTorch VAD encoder config matches hardcoded GigaAMVADMLX architecture."""
    rope_base = int(enc_cfg.get("rope_base") or enc_cfg["pos_emb_max_len"])
    checks = [
        ("conv_norm_type", enc_cfg.get("conv_norm_type", "batch_norm"), "layer_norm"),
        ("self_attention_model", enc_cfg.get("self_attention_model", "rotary"), "rotary"),
        ("subsampling", enc_cfg.get("subsampling", "conv1d"), "conv1d"),
        ("subsampling_factor", int(enc_cfg.get("subsampling_factor", 4)), 4),
        ("apply_rope_before_projections", enc_cfg.get("apply_rope_before_projections", True), True),
        ("feat_in", int(enc_cfg["feat_in"]), 64),
        ("n_layers", int(enc_cfg["n_layers"]), 5),
        ("d_model", int(enc_cfg["d_model"]), 128),
        ("n_heads", int(enc_cfg["n_heads"]), 4),
        ("ff_expansion_factor", int(enc_cfg["ff_expansion_factor"]), 2),
        ("conv_kernel_size", int(enc_cfg["conv_kernel_size"]), 15),
        ("subs_kernel_size", int(enc_cfg["subs_kernel_size"]), 3),
        ("rope_base", rope_base, 10000),
    ]
    mismatches = [
        f"{name}={actual!r} (expected {expected!r})"
        for name, actual, expected in checks
        if actual != expected
    ]
    if mismatches:
        raise ValueError("Incompatible VAD encoder config: " + ", ".join(mismatches))
    return rope_base


def convert_vad_model(
    output_dir: str = ".",
    ckpt_path: Optional[str] = None,
    filename: str = "weights.safetensors",
) -> str:
    """Convert GigaAM Conformer VAD PyTorch checkpoint to MLX safetensors."""
    import torch

    from .vad import (
        GigaAMVADMLX,
        VAD_CKPT_MD5,
        VAD_STEP_SEC,
        VAD_WINDOW_SEC,
    )

    if ckpt_path is None:
        ckpt_path = _download_vad_checkpoint()

    print(f"Loading PyTorch GigaAM VAD from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pt_state = ckpt["state_dict"]
    enc_cfg = ckpt["cfg"]["encoder"]
    rope_base = _validate_vad_encoder_cfg(enc_cfg)
    n_layers = int(enc_cfg["n_layers"])

    print("Converting VAD Conformer + head weights...")
    weights = convert_encoder(pt_state, n_layers=n_layers)
    weights.update(convert_ctc_head(pt_state))
    mlx_weights = {k: mx.array(v) for k, v in weights.items()}

    # Validate 1:1 parameter and shape alignment with GigaAMVADMLX
    ref_model = GigaAMVADMLX()
    expected = dict(tree_flatten(ref_model.parameters()))
    missing = set(expected.keys()) - set(mlx_weights.keys())
    extra = set(mlx_weights.keys()) - set(expected.keys())
    if missing or extra:
        raise RuntimeError(
            f"Converted VAD weights mismatch! Missing: {sorted(missing)}, Extra: {sorted(extra)}"
        )
    for k, exp_arr in expected.items():
        if mlx_weights[k].shape != exp_arr.shape:
            raise RuntimeError(
                f"Shape mismatch for {k}: got {mlx_weights[k].shape}, expected {exp_arr.shape}"
            )

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    print(f"Saving to {out_path}...")
    mx.save_safetensors(out_path, mlx_weights)

    if filename == "weights.safetensors":
        config_out = {
            "model_type": "gigaam_vad_mlx",
            "architecture": "conformer",
            "framework": "mlx",
            "source_md5": VAD_CKPT_MD5,
            "encoder": {
                "feat_in": int(enc_cfg["feat_in"]),
                "n_layers": n_layers,
                "d_model": int(enc_cfg["d_model"]),
                "n_heads": int(enc_cfg["n_heads"]),
                "ff_expansion_factor": int(enc_cfg["ff_expansion_factor"]),
                "conv_kernel_size": int(enc_cfg["conv_kernel_size"]),
                "subs_kernel_size": int(enc_cfg["subs_kernel_size"]),
                "subsampling_factor": int(enc_cfg["subsampling_factor"]),
                "rope_base": rope_base,
            },
            "vad": {
                "window_sec": VAD_WINDOW_SEC,
                "step_sec": VAD_STEP_SEC,
            },
            "total_parameters": sum(v.size for v in mlx_weights.values()),
        }
        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_out, f, ensure_ascii=False, indent=2)
            f.write("\n")

    total = sum(v.size for v in mlx_weights.values())
    print(f"Done! {len(mlx_weights)} tensors, {total:,} parameters")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Convert GigaAM weights → MLX")
    parser.add_argument(
        "--model",
        default="v4_e2e_ctc",
        choices=[
            "v4_e2e_ctc",
            "v4_e2e_rnnt",
            "v3_e2e_ctc",
            "v3_e2e_rnnt",
            "multilingual_v2_rnnt",
            "vad",
        ],
        help="GigaAM model name (default: v4_e2e_ctc)",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory for weights, config, and tokenizer",
    )
    parser.add_argument(
        "--filename",
        default="weights.safetensors",
        help="Output weights filename for v4/multilingual_v2/vad (default: weights.safetensors)",
    )
    parser.add_argument(
        "--tokenizer-filename",
        default=None,
        help="Output tokenizer filename for RNNT models",
    )
    args = parser.parse_args()

    if args.model.startswith("v4_"):
        convert_v4_model(
            args.model,
            args.output_dir,
            filename=args.filename,
            tokenizer_filename=args.tokenizer_filename,
        )
    elif args.model == "multilingual_v2_rnnt":
        convert_multilingual_v2_model(
            output_dir=args.output_dir,
            filename=args.filename,
            tokenizer_filename=args.tokenizer_filename,
        )
    elif args.model == "vad":
        convert_vad_model(output_dir=args.output_dir, filename=args.filename)
    else:
        convert_v3_model(args.model, args.output_dir)


if __name__ == "__main__":
    main()
