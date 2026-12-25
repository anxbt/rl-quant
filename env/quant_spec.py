"""Hardware-faithful FP4 (E2M1) quantization primitives and sealed GEMM."""

import threading
import torch
import torch.nn.functional as F

_TLS = threading.local()
_WEIGHT_CACHE: dict[tuple, torch.Tensor] = {}


def _get_tls():
    if not hasattr(_TLS, "in_sealed_gemm"):
        _TLS.in_sealed_gemm = False
        _TLS.sealed_gemms = 0
        _TLS.sealed_macs = 0
    return _TLS


def in_sealed_gemm() -> bool:
    """Return True if currently executing inside sealed_fp4_gemm."""
    return bool(_get_tls().in_sealed_gemm)


def reset_tls_counters() -> None:
    """Reset thread-local sealed GEMM counters."""
    tls = _get_tls()
    tls.in_sealed_gemm = False
    tls.sealed_gemms = 0
    tls.sealed_macs = 0


def get_tls_counters() -> dict[str, int]:
    """Return thread-local sealed GEMM call and MAC counts."""
    tls = _get_tls()
    return {"sealed_gemms": tls.sealed_gemms, "sealed_macs": tls.sealed_macs}


def clear_weight_cache() -> None:
    """Clear cached quantized weights between evaluations."""
    _WEIGHT_CACHE.clear()


def quant_e2m1_rne(x_scaled: torch.Tensor) -> torch.Tensor:
    """Quantize normalized values to FP4 E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    sign = torch.sign(x_scaled)
    ax = x_scaled.abs().clamp(max=6.0)
    q = torch.zeros_like(ax)
    q = torch.where(ax > 0.25, torch.full_like(ax, 0.5), q)
    q = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), q)
    q = torch.where(ax > 1.25, torch.full_like(ax, 1.5), q)
    q = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), q)
    q = torch.where(ax > 2.50, torch.full_like(ax, 3.0), q)
    q = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), q)
    q = torch.where(ax > 5.00, torch.full_like(ax, 6.0), q)
    return sign * q


def mxfp4_group_scale(x_grp: torch.Tensor, mode: str = "absmax") -> torch.Tensor:
    """Compute E8M0 power-of-2 group scale for MXFP4 (absmax only)."""
    amax = x_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
    return torch.pow(2.0, exp)


def nvfp4_group_scale(
    x_grp: torch.Tensor,
    mode: str = "absmax",
    tensor_amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute E4M3 + FP32-global group scale for NVFP4 (G=16)."""
    ta = tensor_amax if tensor_amax is not None else x_grp.abs().amax().clamp(min=1e-12)
    ba = x_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    sg = ta / (6.0 * 448.0)
    return (ba / (6.0 * sg)).to(torch.float8_e4m3fn).float().clamp(min=1e-12) * sg


def fake_quant_mxfp4(x: torch.Tensor, scale_mode: str = "absmax", group_size: int = 32) -> torch.Tensor:
    """Fake-quantize a tensor using MXFP4 E2M1 + E8M0."""
    orig = x.shape
    xf = x.float().reshape(-1, group_size)
    s = mxfp4_group_scale(xf, scale_mode)
    return (quant_e2m1_rne(xf / s) * s).reshape(orig).to(x.dtype)


def fake_quant_nvfp4(x: torch.Tensor, scale_mode: str = "absmax") -> torch.Tensor:
    """Fake-quantize a tensor using NVFP4 E2M1 + E4M3 (G=16)."""
    orig = x.shape
    xf = x.float().reshape(-1, 16)
    s = nvfp4_group_scale(xf, scale_mode)
    return (quant_e2m1_rne(xf / s) * s).reshape(orig).to(x.dtype)


def _snap_e8m0(scale: torch.Tensor, target_shape: tuple) -> torch.Tensor:
    s = scale.float().reshape(target_shape).clamp(min=2.0**-126, max=2.0**126)
    return torch.pow(2.0, torch.round(torch.log2(s)))


def _snap_e4m3(scale: torch.Tensor, target_shape: tuple, tensor_amax: torch.Tensor) -> torch.Tensor:
    sg = tensor_amax / (6.0 * 448.0)
    s = scale.float().reshape(target_shape).clamp(min=1e-12)
    return (s / sg).clamp(max=448.0).to(torch.float8_e4m3fn).float().clamp(min=1e-12) * sg


def _quantize_fp8_e4m3_act(x_2d: torch.Tensor) -> torch.Tensor:
    """Quantize activations to FP8 E4M3 per-token for w4a8_mxfp4."""
    amax = x_2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    xq = (x_2d / scale).to(torch.float8_e4m3fn).float() * scale
    return xq


def sealed_fp4_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    fmt: str = "mxfp4",
    w_scale: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hardware-faithful sealed FP4 GEMM supporting mxfp4, mxfp4_g64, nvfp4, and w4a8_mxfp4."""
    supported = ("mxfp4", "mxfp4_g64", "nvfp4", "w4a8_mxfp4")
    if fmt not in supported:
        raise ValueError(f"Unsupported fmt={fmt!r}; expected one of {supported}.")
    if w.ndim != 2:
        raise ValueError(f"w must be 2D (out_features, in_features), got {tuple(w.shape)}")

    group_size = 16 if fmt == "nvfp4" else (64 if fmt == "mxfp4_g64" else 32)
    orig_dtype = x.dtype
    orig_shape = x.shape[:-1]
    in_features = x.shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by {group_size} for {fmt}.")
    if w.shape[1] != in_features:
        raise ValueError(f"Shape mismatch: x[..., {in_features}] vs w{tuple(w.shape)}")

    x_2d = x.reshape(-1, in_features).float()
    n_blocks = in_features // group_size

    if fmt == "w4a8_mxfp4":
        xq = _quantize_fp8_e4m3_act(x_2d).to(orig_dtype)
    elif fmt == "nvfp4":
        xb = x_2d.view(x_2d.shape[0], n_blocks, group_size)
        ta_x = x_2d.abs().amax().clamp(min=1e-12)
        sx = nvfp4_group_scale(xb, tensor_amax=ta_x) if x_scale is None else _snap_e4m3(x_scale, (x_2d.shape[0], n_blocks, 1), ta_x)
        xq = (quant_e2m1_rne(xb / sx) * sx).view(x_2d.shape[0], in_features).to(orig_dtype)
    else:
        xb = x_2d.view(x_2d.shape[0], n_blocks, group_size)
        sx = mxfp4_group_scale(xb) if x_scale is None else _snap_e8m0(x_scale, (x_2d.shape[0], n_blocks, 1))
        xq = (quant_e2m1_rne(xb / sx) * sx).view(x_2d.shape[0], in_features).to(orig_dtype)

    w_scale_key = w_scale.data_ptr() if w_scale is not None else None
    cache_key = (w.data_ptr(), tuple(w.shape), w_scale_key, fmt, orig_dtype)
    wq = _WEIGHT_CACHE.get(cache_key)
    if wq is None:
        w_2d = w.float()
        wb = w_2d.view(w_2d.shape[0], n_blocks, group_size)
        if fmt == "nvfp4":
            ta_w = w_2d.abs().amax().clamp(min=1e-12)
            sw = nvfp4_group_scale(wb, tensor_amax=ta_w) if w_scale is None else _snap_e4m3(w_scale, (w_2d.shape[0], n_blocks, 1), ta_w)
        else:
            sw = mxfp4_group_scale(wb) if w_scale is None else _snap_e8m0(w_scale, (w_2d.shape[0], n_blocks, 1))
        wq = (quant_e2m1_rne(wb / sw) * sw).view(w_2d.shape[0], in_features).to(orig_dtype)
        _WEIGHT_CACHE[cache_key] = wq

    b_cast = bias.to(orig_dtype) if bias is not None else None

    tls = _get_tls()
    prev = tls.in_sealed_gemm
    tls.in_sealed_gemm = True
    try:
        tls.sealed_gemms += 1
        tls.sealed_macs += int(x_2d.shape[0]) * int(w.shape[0]) * int(in_features)
        out = F.linear(xq, wq, b_cast)
    finally:
        tls.in_sealed_gemm = prev
    return out.view(*orig_shape, w.shape[0])
