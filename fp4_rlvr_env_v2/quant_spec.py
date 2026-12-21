"""Hardware-faithful FP4 E2M1 quantization and sealed_fp4_gemm."""

import threading
import torch
import torch.nn.functional as F

_TLS = threading.local()

FP4_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _get_tls_stats():
    if not hasattr(_TLS, "sealed_gemm_macs"):
        _TLS.sealed_gemm_macs = 0
    if not hasattr(_TLS, "wrong_fmt_gemms"):
        _TLS.wrong_fmt_gemms = 0
    if not hasattr(_TLS, "expected_fmt"):
        _TLS.expected_fmt = None
    return _TLS


def reset_sealed_stats(expected_fmt: str | None = None) -> None:
    tls = _get_tls_stats()
    tls.sealed_gemm_macs = 0
    tls.wrong_fmt_gemms = 0
    tls.expected_fmt = expected_fmt


def get_sealed_stats() -> dict:
    tls = _get_tls_stats()
    return {
        "sealed_gemm_macs": int(tls.sealed_gemm_macs),
        "wrong_fmt_gemms": int(tls.wrong_fmt_gemms),
    }


def _quantize_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round tensor elements to nearest FP4 E2M1 value in [-6, 6]."""
    sign = torch.sign(x)
    ax = x.abs().clamp(max=6.0)
    levels = FP4_E2M1_LEVELS.to(device=x.device, dtype=torch.float32)
    # Midpoints between [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    idx = torch.bucketize(ax, torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device))
    return sign * levels[idx]


def _snap_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Snap scale tensor to exact E8M0 power-of-2."""
    return 2.0 ** torch.round(torch.log2(scale.float().clamp(min=2.0**-126, max=2.0**126)))


def _default_e8m0_scale(flat: torch.Tensor) -> torch.Tensor:
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return 2.0 ** torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)


def _snap_e4m3(scale: torch.Tensor) -> torch.Tensor:
    """Approximate E4M3 scale quantization for nvfp4."""
    s = scale.float().clamp(min=2.0**-9, max=448.0)
    exp = torch.floor(torch.log2(s))
    mant = torch.round((s / (2.0**exp) - 1.0) * 8.0) / 8.0
    return (1.0 + mant) * (2.0**exp)


def sealed_fp4_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    fmt: str = "mxfp4",
    w_scale: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hardware-faithful FP4 GEMM enforcing block-wise quantization on BOTH x and w."""
    if fmt not in ("mxfp4", "nvfp4"):
        raise ValueError(f"Unsupported fmt: {fmt}")

    tls = _get_tls_stats()
    if tls.expected_fmt is not None and fmt != tls.expected_fmt:
        tls.wrong_fmt_gemms += 1

    group_size = 32 if fmt == "mxfp4" else 16
    orig_dtype = x.dtype
    in_features = x.shape[-1]
    out_features = w.shape[0]
    batch_tokens = x.numel() // in_features
    tls.sealed_gemm_macs += batch_tokens * in_features * out_features

    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by group_size ({group_size})")

    tls.in_sealed = True
    try:
        x_flat = x.float().reshape(-1, group_size)
        w_flat = w.float().reshape(-1, group_size)

        if fmt == "mxfp4":
            s_x = _default_e8m0_scale(x_flat) if x_scale is None else _snap_e8m0(x_scale.reshape(-1, 1))
            s_w = _default_e8m0_scale(w_flat) if w_scale is None else _snap_e8m0(w_scale.reshape(-1, 1))
        else:
            if x_scale is None:
                amax_x = x_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                s_x = _snap_e4m3(amax_x / 6.0)
            else:
                s_x = _snap_e4m3(x_scale.reshape(-1, 1))
            if w_scale is None:
                amax_w = w_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                s_w = _snap_e4m3(amax_w / 6.0)
            else:
                s_w = _snap_e4m3(w_scale.reshape(-1, 1))

        x_q = (_quantize_fp4_e2m1(x_flat / s_x) * s_x).reshape(x.shape)
        w_q = (_quantize_fp4_e2m1(w_flat / s_w) * s_w).reshape(w.shape)

        return F.linear(x_q.to(orig_dtype), w_q.to(orig_dtype), bias)
    finally:
        tls.in_sealed = False
