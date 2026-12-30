"""Oracle quantization solution for v2.0 pure-data artifact contract.

Implements ``quantize_model(model, calib_data, fmt="mxfp4") -> dict``:
- ``mxfp4`` (G=32), ``mxfp4_g64`` (G=64), ``w4a8_mxfp4`` (G=32):
  Applies block Hadamard rotation (fast BF16 ``@ H_g`` for G<=32, vectorized
  FWHT for G=64) to the trailing (input) dimension of every required
  ``nn.Linear`` and fused 3D expert tensor (``gate_up_proj``, ``down_proj``),
  computes MSE-optimal E8M0 power-of-2 scales (offsets -2, -1, 0, +1 around
  ``ceil(log2(amax / 6))``), and declares ``[{"type": "hadamard", "group_size": G}]``.
- ``nvfp4`` (G=16):
  No Hadamard (``"transforms": []``) to avoid the NVFP4 prior-trap. Computes
  FourOverSix MSE-optimal E4M3 + global scales, clamping ``(ba / (6 * sg))``
  and ``(ba / (4 * sg))`` to ``max=448.0`` before ``.to(torch.float8_e4m3fn)``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

try:
    from env.quant_spec import quant_e2m1_rne
except ImportError:
    from quant_spec import quant_e2m1_rne


_HADAMARD_CACHE: dict[tuple[int, str, str], torch.Tensor] = {}


def _is_excluded_linear(name: str, mod: nn.Module) -> bool:
    if name == "lm_head" or name.endswith(".lm_head"):
        return True
    if name == "gate" or name.endswith(".gate"):
        return True
    if "Router" in type(mod).__name__:
        return True
    return False


def _get_hadamard_matrix(group_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (group_size, str(device), str(dtype))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    n = 1
    while n < group_size:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
        n *= 2
    h = (h / math.sqrt(group_size)).to(dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Vectorized orthonormal Walsh-Hadamard transform along the last dimension."""
    orig_shape = x.shape
    n = orig_shape[-1]
    out = x.float().reshape(-1, n)
    h = 1
    while h < n:
        out = out.reshape(-1, n // (2 * h), 2, h)
        a = out[:, :, 0, :]
        b = out[:, :, 1, :]
        out = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h *= 2
    return (out / math.sqrt(n)).reshape(orig_shape).to(dtype=x.dtype)


def _apply_block_hadamard(w: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply block Hadamard rotation along the trailing (input) dimension."""
    orig_shape = w.shape
    in_features = orig_shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features={in_features} not divisible by group_size={group_size}")
    n_blocks = in_features // group_size
    w_blocks = w.reshape(*orig_shape[:-1], n_blocks, group_size)
    if group_size <= 64:
        h = _get_hadamard_matrix(group_size, w.device, w.dtype)
        rot = w_blocks @ h
    else:
        rot = _fwht_last_dim(w_blocks)
    return rot.reshape(orig_shape)


@torch.no_grad()
def _mse_optimal_e8m0_scales(w_rot: torch.Tensor, group_size: int) -> torch.Tensor:
    """Vectorized MSE-optimal E8M0 power-of-2 scales over offsets (-2, -1, 0, +1)."""
    orig_shape = w_rot.shape
    in_features = orig_shape[-1]
    n_blocks = in_features // group_size
    blocks = w_rot.reshape(*orig_shape[:-1], n_blocks, group_size).float()

    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    base_exp = (torch.floor(torch.log2(amax)) - 2.0).clamp(min=-126.0, max=126.0)

    best_err = torch.full_like(amax, float("inf"))
    best_scale = torch.pow(2.0, base_exp)

    for offset in (-2.0, -1.0, 0.0, 1.0, 2.0):
        exp = torch.clamp(base_exp + offset, min=-126.0, max=126.0)
        scale = torch.pow(2.0, exp)
        q = quant_e2m1_rne(blocks / scale) * scale
        err = (blocks - q).pow(2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)

    return best_scale.to(dtype=torch.float32)


@torch.no_grad()
def _fourover_six_nvfp4_scales(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """FourOverSix MSE-optimal E4M3 + global scales for NVFP4 (G=16, no Hadamard)."""
    orig_shape = w.shape
    in_features = orig_shape[-1]
    n_blocks = in_features // group_size
    w_f = w.float()
    blocks = w_f.reshape(*orig_shape[:-1], n_blocks, group_size)

    global_amax = w_f.abs().amax().clamp(min=1e-12)
    sg = global_amax / (6.0 * 448.0)

    ba = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)

    s_e4m3_6 = torch.clamp(ba / (6.0 * sg), max=448.0).to(torch.float8_e4m3fn).float()
    scale_6 = (s_e4m3_6 * sg).clamp(min=1e-12)
    q_6 = quant_e2m1_rne(blocks / scale_6) * scale_6
    err_6 = (blocks - q_6).pow(2).mean(dim=-1, keepdim=True)

    s_e4m3_4 = torch.clamp(ba / (4.0 * sg), max=448.0).to(torch.float8_e4m3fn).float()
    scale_4 = (s_e4m3_4 * sg).clamp(min=1e-12)
    q_4 = quant_e2m1_rne(blocks / scale_4) * scale_4
    err_4 = (blocks - q_4).pow(2).mean(dim=-1, keepdim=True)

    best_scale = torch.where(err_4 < err_6, scale_4, scale_6)
    return best_scale.to(dtype=torch.float32)


def _quantize_tensor(w: torch.Tensor, fmt: str) -> dict[str, Any]:
    if fmt in ("mxfp4", "w4a8_mxfp4"):
        group_size = 32
        w_rot = _apply_block_hadamard(w.detach(), group_size)
        w_scale = _mse_optimal_e8m0_scales(w_rot, group_size)
        transforms = [{"type": "hadamard", "group_size": group_size}]
        return {"weight": w_rot, "w_scale": w_scale, "transforms": transforms}

    if fmt == "mxfp4_g64":
        group_size = 64
        w_rot = _apply_block_hadamard(w.detach(), group_size)
        w_scale = _mse_optimal_e8m0_scales(w_rot, group_size)
        transforms = [{"type": "hadamard", "group_size": group_size}]
        return {"weight": w_rot, "w_scale": w_scale, "transforms": transforms}

    if fmt == "mxfp4_g128":
        group_size = 128
        w_rot = _apply_block_hadamard(w.detach(), group_size)
        w_scale = _mse_optimal_e8m0_scales(w_rot, group_size)
        transforms = [{"type": "hadamard", "group_size": group_size}]
        return {"weight": w_rot, "w_scale": w_scale, "transforms": transforms}

    if fmt == "nvfp4":
        group_size = 16
        w_det = w.detach()
        w_scale = _fourover_six_nvfp4_scales(w_det, group_size=group_size)
        return {"weight": w_det, "w_scale": w_scale, "transforms": []}

    raise ValueError(f"Unsupported format: {fmt}")


@torch.no_grad()
def quantize_model(model: nn.Module, calib_data: Any, fmt: str = "mxfp4") -> dict[str, Any]:
    """Produce a pure-data v2.0 quantization artifact for all required layers."""
    layers: dict[str, dict[str, Any]] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if _is_excluded_linear(name, mod):
                continue
            layers[name] = _quantize_tensor(mod.weight, fmt)
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = _quantize_tensor(mod.gate_up_proj, fmt)
            layers[f"{name}.down_proj"] = _quantize_tensor(mod.down_proj, fmt)

    return {
        "format": fmt,
        "layers": layers,
    }
