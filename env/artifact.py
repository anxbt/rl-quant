"""Data-only safetensors + manifest artifact serialization and validation."""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from . import quant_spec

VALID_TRANSFORM_TYPES = ("none", "hadamard", "signed_hadamard", "permute", "smooth_scale")


def _is_exempt_linear(name: str, mod: nn.Module) -> bool:
    if name == "lm_head" or name.endswith(".lm_head"):
        return True
    if name == "gate" or name.endswith(".gate"):
        return True
    if "Router" in type(mod).__name__:
        return True
    return False


def get_required_layer_specs(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Collect all required linear and fused 3D MoE expert weight shapes."""
    specs: dict[str, tuple[int, ...]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if _is_exempt_linear(name, mod):
                continue
            specs[name] = tuple(mod.weight.shape)
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            gup = getattr(mod, "gate_up_proj")
            dp = getattr(mod, "down_proj")
            if isinstance(gup, torch.Tensor) and isinstance(dp, torch.Tensor):
                specs[f"{name}.gate_up_proj"] = tuple(gup.shape)
                specs[f"{name}.down_proj"] = tuple(dp.shape)
    return specs


def _normalize_transforms(entry: dict[str, Any]) -> list[dict[str, Any]]:
    if "transforms" in entry and entry["transforms"] is not None:
        raw = entry["transforms"]
    elif "transform" in entry and entry["transform"] is not None:
        raw = entry["transform"]
    else:
        return []
    if isinstance(raw, dict):
        return [raw]
    if not isinstance(raw, list):
        raise ValueError(f"transforms must be a list or dict, got {type(raw).__name__}")
    return raw


def validate_transforms(
    transforms: list[dict[str, Any]] | dict[str, Any] | None,
    in_features: int,
    max_transforms: int = 2,
) -> list[dict[str, Any]]:
    """Validate online transform specs and tensor invariants."""
    if transforms is None:
        return []
    if isinstance(transforms, dict):
        transforms = [transforms]
    if not isinstance(transforms, list):
        raise ValueError(f"transforms must be a list, got {type(transforms).__name__}")
    if len(transforms) > max_transforms:
        raise ValueError(f"Too many transforms ({len(transforms)} > max_transforms={max_transforms}).")

    validated: list[dict[str, Any]] = []
    for idx, tr in enumerate(transforms):
        if not isinstance(tr, dict):
            raise ValueError(f"Transform[{idx}] must be a dict, got {type(tr).__name__}")
        ttype = tr.get("type", "none")
        if ttype not in VALID_TRANSFORM_TYPES:
            raise ValueError(f"Invalid transform type {ttype!r}; expected one of {VALID_TRANSFORM_TYPES}.")
        if ttype == "none":
            continue

        if ttype in ("hadamard", "signed_hadamard"):
            gs = int(tr.get("group_size", 0))
            if gs not in (16, 32, 64, 128):
                raise ValueError(f"{ttype} group_size must be in (16, 32, 64, 128), got {gs}.")
            if in_features % gs != 0:
                raise ValueError(f"in_features ({in_features}) not divisible by {ttype} group_size ({gs}).")
            clean: dict[str, Any] = {"type": ttype, "group_size": gs}
            if ttype == "signed_hadamard":
                signs = tr.get("signs")
                if not isinstance(signs, torch.Tensor) or signs.ndim != 1 or signs.shape[0] != in_features:
                    raise ValueError(f"signed_hadamard signs must be 1D tensor of length {in_features}.")
                sf = signs.detach().float().cpu()
                if not torch.all(torch.isfinite(sf)) or not torch.all((sf - 1.0).abs().lt(1e-5) | (sf + 1.0).abs().lt(1e-5)):
                    raise ValueError("signed_hadamard signs must be strictly in {-1, +1}.")
                clean["signs"] = torch.where(sf >= 0, 1.0, -1.0).to(torch.float32)
            validated.append(clean)
        elif ttype == "permute":
            perm = tr.get("perm")
            if not isinstance(perm, torch.Tensor) or perm.ndim != 1 or perm.shape[0] != in_features:
                raise ValueError(f"permute perm must be 1D tensor of length {in_features}.")
            if perm.dtype != torch.int64:
                raise ValueError(f"permute perm must have dtype torch.int64, got {perm.dtype}.")
            p_cpu = perm.detach().cpu()
            if not torch.equal(torch.sort(p_cpu).values, torch.arange(in_features, dtype=torch.int64)):
                raise ValueError("permute perm must be a valid bijection of 0..in_features-1.")
            validated.append({"type": "permute", "perm": p_cpu.contiguous()})
        elif ttype == "smooth_scale":
            inv_scale = tr.get("inv_scale")
            if not isinstance(inv_scale, torch.Tensor) or inv_scale.ndim != 1 or inv_scale.shape[0] != in_features:
                raise ValueError(f"smooth_scale inv_scale must be 1D tensor of length {in_features}.")
            sc = inv_scale.detach().float().cpu()
            if not torch.all(torch.isfinite(sc)) or not torch.all(sc > 0):
                raise ValueError("smooth_scale inv_scale must be finite and strictly > 0.")
            validated.append({"type": "smooth_scale", "inv_scale": sc.contiguous()})

    return validated


def save_quantized_artifact(
    artifact_dict: dict[str, Any],
    required_specs: dict[str, tuple[int, ...]],
    fmt: str,
    out_dir: str | Path,
    max_transforms: int = 2,
) -> dict[str, Any]:
    """Validate, pack, and serialize a quantized artifact to safetensors + manifest.json."""
    if not isinstance(artifact_dict, dict):
        raise ValueError(f"quantize_model must return a dict, got {type(artifact_dict).__name__}")
    if artifact_dict.get("format") != fmt:
        raise ValueError(f"Artifact format {artifact_dict.get('format')!r} does not match expected {fmt!r}.")

    layers = artifact_dict.get("layers")
    if not isinstance(layers, dict):
        raise ValueError("Artifact dict must contain a 'layers' dict.")

    missing = sorted(set(required_specs.keys()) - set(layers.keys()))
    if missing:
        raise ValueError(f"MissingLayers: {missing[:10]} (total missing: {len(missing)})")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    manifest_layers: dict[str, Any] = {}

    for name, expected_shape in required_specs.items():
        entry = layers[name]
        if not isinstance(entry, dict) or "weight" not in entry:
            raise ValueError(f"Layer {name!r} must be a dict containing 'weight'.")
        w = entry["weight"]
        if not isinstance(w, torch.Tensor):
            raise ValueError(f"Layer {name!r} weight must be a torch.Tensor.")
        if tuple(w.shape) != tuple(expected_shape):
            raise ValueError(f"Layer {name!r} shape {tuple(w.shape)} != expected {tuple(expected_shape)}.")

        w_scale = entry.get("w_scale")
        if w_scale is not None and not isinstance(w_scale, torch.Tensor):
            raise ValueError(f"Layer {name!r} w_scale must be a torch.Tensor or None.")

        packed = quant_spec.pack_fp4_weights(w.detach(), fmt=fmt, w_scale=w_scale.detach() if w_scale is not None else None)
        tensors[f"{name}.packed_u8"] = packed["packed_u8"].cpu()
        if fmt == "nvfp4":
            tensors[f"{name}.scales_e4m3"] = packed["scales_e4m3"].cpu()
            tensors[f"{name}.tensor_amax"] = packed["tensor_amax"].cpu()
        else:
            tensors[f"{name}.scales_e8m0"] = packed["scales_e8m0"].cpu()

        in_features = expected_shape[-1]
        raw_transforms = _normalize_transforms(entry)
        clean_transforms = validate_transforms(raw_transforms, in_features=in_features, max_transforms=max_transforms)

        tr_meta: list[dict[str, Any]] = []
        for t_idx, tr in enumerate(clean_transforms):
            ttype = tr["type"]
            meta: dict[str, Any] = {"type": ttype}
            if ttype in ("hadamard", "signed_hadamard"):
                meta["group_size"] = tr["group_size"]
            if ttype == "signed_hadamard":
                tkey = f"{name}.tr{t_idx}.signs"
                tensors[tkey] = tr["signs"]
                meta["signs_key"] = tkey
            elif ttype == "permute":
                tkey = f"{name}.tr{t_idx}.perm"
                tensors[tkey] = tr["perm"]
                meta["perm_key"] = tkey
            elif ttype == "smooth_scale":
                tkey = f"{name}.tr{t_idx}.inv_scale"
                tensors[tkey] = tr["inv_scale"]
                meta["inv_scale_key"] = tkey
            tr_meta.append(meta)

        manifest_layers[name] = {
            "shape": list(expected_shape),
            "transforms": tr_meta,
        }

    manifest = {
        "version": "2.0",
        "format": fmt,
        "max_transforms": max_transforms,
        "layers": manifest_layers,
    }
    save_file(tensors, str(out_path / "artifact.safetensors"))
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_and_validate_artifact(
    out_dir: str | Path,
    required_specs: dict[str, tuple[int, ...]],
    fmt: str,
    max_transforms: int = 2,
    device: str = "cuda",
) -> dict[str, Any]:
    """Load and strictly validate a data-only safetensors + manifest artifact."""
    out_path = Path(out_dir)
    manifest_path = out_path / "manifest.json"
    weights_path = out_path / "artifact.safetensors"
    if not manifest_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing artifact files in {out_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != fmt:
        raise ValueError(f"Manifest format {manifest.get('format')!r} != expected {fmt!r}.")

    manifest_layers = manifest.get("layers", {})
    missing = sorted(set(required_specs.keys()) - set(manifest_layers.keys()))
    if missing:
        raise ValueError(f"MissingLayers: {missing[:10]} (total missing: {len(missing)})")

    tensors = load_file(str(weights_path), device="cpu")
    group_size = quant_spec.format_group_size(fmt)
    loaded_layers: dict[str, dict[str, Any]] = {}

    for name, expected_shape in required_specs.items():
        lmeta = manifest_layers[name]
        if tuple(lmeta.get("shape", ())) != tuple(expected_shape):
            raise ValueError(f"Manifest shape mismatch for {name!r}: {lmeta.get('shape')} != {list(expected_shape)}")

        p_key = f"{name}.packed_u8"
        if p_key not in tensors:
            raise ValueError(f"Missing tensor {p_key!r} in artifact.safetensors")
        packed_u8 = tensors[p_key]
        expected_packed_shape = (*expected_shape[:-1], expected_shape[-1] // 2)
        if packed_u8.dtype != torch.uint8 or tuple(packed_u8.shape) != expected_packed_shape:
            raise ValueError(f"Invalid packed_u8 for {name!r}: {packed_u8.dtype} {tuple(packed_u8.shape)}")

        expected_scale_shape = (*expected_shape[:-1], expected_shape[-1] // group_size)
        tensor_amax = None
        if fmt == "nvfp4":
            s_key = f"{name}.scales_e4m3"
            a_key = f"{name}.tensor_amax"
            if s_key not in tensors or a_key not in tensors:
                raise ValueError(f"Missing nvfp4 scale tensors for {name!r}")
            scales_u8 = tensors[s_key]
            tensor_amax = tensors[a_key]
        else:
            s_key = f"{name}.scales_e8m0"
            if s_key not in tensors:
                raise ValueError(f"Missing scale tensor {s_key!r} for {name!r}")
            scales_u8 = tensors[s_key]

        if scales_u8.dtype != torch.uint8 or tuple(scales_u8.shape) != expected_scale_shape:
            raise ValueError(f"Invalid scales_u8 for {name!r}: {scales_u8.dtype} {tuple(scales_u8.shape)}")

        raw_tr_list = lmeta.get("transforms", [])
        rebuilt_tr: list[dict[str, Any]] = []
        for tr_meta in raw_tr_list:
            ttype = tr_meta.get("type")
            tr_obj: dict[str, Any] = {"type": ttype}
            if ttype in ("hadamard", "signed_hadamard"):
                tr_obj["group_size"] = tr_meta.get("group_size")
            if ttype == "signed_hadamard":
                tr_obj["signs"] = tensors[tr_meta["signs_key"]]
            elif ttype == "permute":
                tr_obj["perm"] = tensors[tr_meta["perm_key"]]
            elif ttype == "smooth_scale":
                tr_obj["inv_scale"] = tensors[tr_meta["inv_scale_key"]]
            rebuilt_tr.append(tr_obj)

        clean_tr = validate_transforms(rebuilt_tr, in_features=expected_shape[-1], max_transforms=max_transforms)
        for tr in clean_tr:
            for k in ("signs", "perm", "inv_scale"):
                if k in tr:
                    tr[k] = tr[k].to(device)

        loaded_layers[name] = {
            "packed_u8": packed_u8.to(device),
            "scales_u8": scales_u8.to(device),
            "tensor_amax": tensor_amax.to(device) if tensor_amax is not None else None,
            "orig_shape": tuple(expected_shape),
            "transforms": clean_tr,
        }

    return {
        "format": fmt,
        "manifest": manifest,
        "layers": loaded_layers,
        "artifact_bytes": weights_path.stat().st_size,
    }
