"""Hardware-faithful FP4 (E2M1) quantization primitives and packing/unpacking."""

from functools import lru_cache
from typing import Any

import torch

SUPPORTED_FORMATS = ("mxfp4", "mxfp4_g64", "mxfp4_g128", "nvfp4", "w4a8_mxfp4")

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_SIGNED_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def format_group_size(fmt: str) -> int:
    """Return the quantization group size for a supported FP4 format."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported fmt={fmt!r}; expected one of {SUPPORTED_FORMATS}.")
    if fmt == "nvfp4":
        return 16
    if fmt == "mxfp4_g64":
        return 64
    if fmt == "mxfp4_g128":
        return 128
    return 32


def format_bpw(fmt: str) -> float:
    """Return effective bits-per-weight (including group scale overhead) for a format."""
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported fmt={fmt!r}; expected one of {SUPPORTED_FORMATS}.")
    if fmt == "nvfp4":
        return 4.50
    if fmt == "mxfp4_g64":
        return 4.125
    if fmt == "mxfp4_g128":
        return 4.0625
    return 4.25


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


def _encode_e2m1_codes(x_scaled: torch.Tensor) -> torch.Tensor:
    """Encode normalized values into exact 4-bit E2M1 codes (0..7 pos, 8..15 neg)."""
    ax = x_scaled.abs().clamp(max=6.0)
    mag = torch.zeros(ax.shape, dtype=torch.uint8, device=ax.device)
    mag = torch.where(ax > 0.25, torch.tensor(1, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax >= 0.75, torch.tensor(2, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax > 1.25, torch.tensor(3, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax >= 1.75, torch.tensor(4, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax > 2.50, torch.tensor(5, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax >= 3.50, torch.tensor(6, dtype=torch.uint8, device=ax.device), mag)
    mag = torch.where(ax > 5.00, torch.tensor(7, dtype=torch.uint8, device=ax.device), mag)
    neg = (x_scaled < 0) & (mag > 0)
    return mag | (neg.to(torch.uint8) << 3)


def mxfp4_group_scale(x_grp: torch.Tensor, mode: str = "absmax") -> torch.Tensor:
    """Compute official OCP MX v1.0 (Section 6.3) E8M0 power-of-2 group scale: floor(log2(amax)) - 2."""
    amax = x_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = (torch.floor(torch.log2(amax)) - 2.0).clamp(min=-126.0, max=126.0)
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
    return (ba / (6.0 * sg)).clamp(max=448.0).to(torch.float8_e4m3fn).float().clamp(min=1e-12) * sg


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


def _snap_e8m0_exp(scale: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    s = scale.float().reshape(target_shape).clamp(min=2.0**-126, max=2.0**126)
    return torch.round(torch.log2(s)).clamp(min=-126.0, max=126.0)


def _snap_e4m3_fp8(scale: torch.Tensor, target_shape: tuple[int, ...], tensor_amax: torch.Tensor) -> torch.Tensor:
    sg = tensor_amax / (6.0 * 448.0)
    s = scale.float().reshape(target_shape).clamp(min=1e-12)
    return (s / sg).clamp(max=448.0).to(torch.float8_e4m3fn)


def pack_fp4_weights(
    weight: torch.Tensor,
    fmt: str,
    w_scale: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Quantize and pack a 2D or 3D weight tensor into 4-bit uint8 nibbles and uint8 scales."""
    group_size = format_group_size(fmt)
    in_features = weight.shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by {group_size} for {fmt}.")

    w_f = weight.float()
    n_blocks = in_features // group_size
    block_shape = (*weight.shape[:-1], n_blocks, group_size)
    scale_shape = (*weight.shape[:-1], n_blocks, 1)
    wb = w_f.reshape(block_shape)

    out: dict[str, torch.Tensor] = {}
    if fmt == "nvfp4":
        ta = w_f.abs().amax().clamp(min=1e-12).to(torch.float32)
        sg = ta / (6.0 * 448.0)
        if w_scale is None:
            ba = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scales_fp8 = (ba / (6.0 * sg)).clamp(max=448.0).to(torch.float8_e4m3fn)
        else:
            scales_fp8 = _snap_e4m3_fp8(w_scale, scale_shape, ta)
        sw = scales_fp8.float().clamp(min=1e-12) * sg
        out["scales_e4m3"] = scales_fp8.squeeze(-1).view(torch.uint8).contiguous()
        out["tensor_amax"] = ta.reshape(())
    else:
        if w_scale is None:
            amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            exp = (torch.floor(torch.log2(amax)) - 2.0).clamp(min=-126.0, max=126.0)
        else:
            exp = _snap_e8m0_exp(w_scale, scale_shape)
        sw = torch.pow(2.0, exp)
        out["scales_e8m0"] = (exp.squeeze(-1) + 127.0).to(torch.uint8).contiguous()

    codes = _encode_e2m1_codes(wb / sw).reshape(*weight.shape[:-1], in_features)
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    out["packed_u8"] = (lo | (hi << 4)).contiguous()
    return out


def unpack_fp4_weights(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    fmt: str,
    orig_shape: tuple[int, ...],
    tensor_amax: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack uint8 FP4 nibbles and uint8 scales back to a dequantized tensor of orig_shape."""
    group_size = format_group_size(fmt)
    in_features = orig_shape[-1]
    n_blocks = in_features // group_size

    lut = torch.tensor(_E2M1_SIGNED_LUT, dtype=torch.float32, device=packed_u8.device)
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    codes = torch.stack((lo, hi), dim=-1).reshape(*orig_shape[:-1], n_blocks, group_size)
    vals = lut[codes.long()]

    if fmt == "nvfp4":
        if tensor_amax is None:
            raise ValueError("tensor_amax is required to unpack nvfp4 weights.")
        sg = tensor_amax.float().to(packed_u8.device) / (6.0 * 448.0)
        scales_fp8 = scales_u8.view(torch.float8_e4m3fn)
        sw = scales_fp8.float().clamp(min=1e-12).unsqueeze(-1) * sg
    else:
        exp = scales_u8.float() - 127.0
        sw = torch.pow(2.0, exp).unsqueeze(-1)

    return (vals * sw).reshape(orig_shape).to(dtype)


def quantize_activations(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Quantize activations according to the target FP4/W4A8 format."""
    group_size = format_group_size(fmt)
    in_features = x.shape[-1]
    if in_features % group_size != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by {group_size} for {fmt}.")

    orig_dtype = x.dtype
    orig_shape = x.shape
    x_2d = x.reshape(-1, in_features).float()

    if fmt == "w4a8_mxfp4":
        amax = x_2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = amax / 448.0
        xq = (x_2d / scale).clamp(min=-448.0, max=448.0).to(torch.float8_e4m3fn).float() * scale
        return xq.reshape(orig_shape).to(orig_dtype)

    n_blocks = in_features // group_size
    xb = x_2d.view(x_2d.shape[0], n_blocks, group_size)
    if fmt == "nvfp4":
        ta = x_2d.abs().amax().clamp(min=1e-12)
        sx = nvfp4_group_scale(xb, tensor_amax=ta)
    else:
        sx = mxfp4_group_scale(xb)
    return (quant_e2m1_rne(xb / sx) * sx).reshape(orig_shape).to(orig_dtype)


@lru_cache(maxsize=16)
def _hadamard_matrix(n: int, device_str: str, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / (n**0.5)
    return h.to(device=torch.device(device_str), dtype=dtype)


def _fwht_block(x: torch.Tensor, group_size: int) -> torch.Tensor:
    orig_shape = x.shape
    orig_dtype = x.dtype
    if group_size <= 64:
        h = _hadamard_matrix(group_size, str(x.device), orig_dtype)
        return (x.reshape(-1, group_size) @ h).reshape(orig_shape)

    y = x.float().reshape(-1, group_size)
    step = 1
    while step < group_size:
        y = y.view(-1, group_size // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, group_size)
        step *= 2
    y = y.reshape(orig_shape) / (group_size**0.5)
    return y.to(orig_dtype)


def apply_online_transforms(x: torch.Tensor, transforms: list[dict[str, Any]] | None) -> torch.Tensor:
    """Apply verified online activation transforms in sequence."""
    if not transforms:
        return x
    out = x
    for tr in transforms:
        ttype = tr.get("type", "none")
        if ttype == "none":
            continue
        if ttype == "hadamard":
            out = _fwht_block(out, int(tr["group_size"]))
        elif ttype == "signed_hadamard":
            signs = tr["signs"].to(device=out.device, dtype=out.dtype)
            out = _fwht_block(out * signs, int(tr["group_size"]))
        elif ttype == "permute":
            perm = tr["perm"].to(device=out.device, dtype=torch.long)
            out = out[..., perm]
        elif ttype == "smooth_scale":
            inv_scale = tr["inv_scale"].to(device=out.device, dtype=out.dtype)
            out = out * inv_scale
        else:
            raise ValueError(f"Unsupported transform type: {ttype!r}")
    return out
