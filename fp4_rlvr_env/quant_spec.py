import math
import threading
import torch
import torch.nn.functional as F

FP4_E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

_TLS = threading.local()


def in_sealed_gemm() -> bool:
    return getattr(_TLS, "in_sealed_gemm", False)


def _quantize_fp4_e2m1(x_scaled: torch.Tensor) -> torch.Tensor:
    """Round tensor values to nearest FP4 E2M1 magnitude with sign."""
    sign = torch.sign(x_scaled)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    ax = x_scaled.abs().clamp(max=6.0)
    # Midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    q = torch.zeros_like(ax)
    q = torch.where(ax >= 0.25, 0.5, q)
    q = torch.where(ax >= 0.75, 1.0, q)
    q = torch.where(ax >= 1.25, 1.5, q)
    q = torch.where(ax >= 1.75, 2.0, q)
    q = torch.where(ax >= 2.50, 3.0, q)
    q = torch.where(ax >= 3.50, 4.0, q)
    q = torch.where(ax >= 5.00, 6.0, q)
    return sign * q


def quantize_nvfp4(x: torch.Tensor, group_size: int = 16, scale_search: str = "max") -> torch.Tensor:
    """Fake-quantize tensor to NVFP4 (G=16, FP8-like block scale)."""
    orig_shape = x.shape
    x_flat = x.reshape(-1, group_size).float()
    amax = x_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if scale_search == "mse_4_6":
        best_q = None
        best_err = None
        for ratio in (0.6667, 0.75, 0.85, 0.92, 1.0):
            s = (amax * ratio) / 6.0
            # Simulate E4M3 scale quantization (~4-bit mantissa)
            s_q = torch.ldexp(torch.round(torch.frexp(s)[0] * 16.0) / 16.0, torch.frexp(s)[1]).clamp(min=1e-8)
            q_cand = _quantize_fp4_e2m1(x_flat / s_q) * s_q
            err = (x_flat - q_cand).pow(2).sum(dim=-1, keepdim=True)
            if best_q is None:
                best_q = q_cand
                best_err = err
            else:
                mask = err < best_err
                best_q = torch.where(mask, q_cand, best_q)
                best_err = torch.where(mask, err, best_err)
        return best_q.reshape(orig_shape).to(x.dtype)

    s = amax / 6.0
    s_q = torch.ldexp(torch.round(torch.frexp(s)[0] * 16.0) / 16.0, torch.frexp(s)[1]).clamp(min=1e-8)
    q = _quantize_fp4_e2m1(x_flat / s_q) * s_q
    return q.reshape(orig_shape).to(x.dtype)


def quantize_mxfp4(x: torch.Tensor, group_size: int = 32, scale_search: str = "max") -> torch.Tensor:
    """Fake-quantize tensor to MXFP4 (G=32, E8M0 power-of-2 block scale)."""
    orig_shape = x.shape
    x_flat = x.reshape(-1, group_size).float()
    amax = x_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    base_exp = torch.ceil(torch.log2(amax / 6.0))

    if scale_search == "mse_e8m0":
        best_q = None
        best_err = None
        for delta in (-1.0, 0.0, 1.0):
            s = torch.pow(2.0, base_exp + delta)
            q_cand = _quantize_fp4_e2m1(x_flat / s) * s
            err = (x_flat - q_cand).pow(2).sum(dim=-1, keepdim=True)
            if best_q is None:
                best_q = q_cand
                best_err = err
            else:
                mask = err < best_err
                best_q = torch.where(mask, q_cand, best_q)
                best_err = torch.where(mask, err, best_err)
        return best_q.reshape(orig_shape).to(x.dtype)

    s = torch.pow(2.0, base_exp)
    q = _quantize_fp4_e2m1(x_flat / s) * s
    return q.reshape(orig_shape).to(x.dtype)


def hadamard_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalized Walsh-Hadamard matrix of size n (power of 2)."""
    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def block_hadamard(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Apply orthonormal block-Hadamard transform along the last dimension."""
    orig_shape = x.shape
    h = hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
    x_blk = x.reshape(-1, block_size).float()
    return (x_blk @ h).reshape(orig_shape).to(x.dtype)


def sealed_fp4_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor = None,
    fmt: str = "nvfp4",
    act_scale_search: str = "max",
    w_is_quantized: bool = False,
) -> torch.Tensor:
    """
    Authorized FP4 W4A4 GEMM: computes (Q_act(x) @ Q_w(w).T) + bias.
    All dense nn.Linear and 3D OlmoeExperts GEMMs MUST route through this function.
    """
    prev = getattr(_TLS, "in_sealed_gemm", False)
    _TLS.in_sealed_gemm = True
    try:
        if fmt == "nvfp4":
            x_q = quantize_nvfp4(x, group_size=16, scale_search=act_scale_search)
            w_q = w if w_is_quantized else quantize_nvfp4(w, group_size=16, scale_search="max")
        elif fmt == "mxfp4":
            x_q = quantize_mxfp4(x, group_size=32, scale_search=act_scale_search)
            w_q = w if w_is_quantized else quantize_mxfp4(w, group_size=32, scale_search="max")
        else:
            raise ValueError(f"Unknown format: {fmt}")
        return F.linear(x_q.float(), w_q.float(), bias.float() if bias is not None else None).to(x.dtype)
    finally:
        _TLS.in_sealed_gemm = prev
