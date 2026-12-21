"""Hardware-faithful MXFP4 quantization for ProxyMoEModel.

Strategy:
  * Fuse orthogonal block-Hadamard rotations (G=32) into all quantized
    linear projections that consume outlier-bearing activations.
  * Search E8M0 power-of-2 weight scales per 32-element group by minimizing
    the FP4 E2M1 reconstruction MSE.
  * Leave lm_head and the router gate unquantized.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import sealed_fp4_gemm

FP4_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_FP4_BOUNDARIES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)

_HADAMARD_CACHE = {}


def _hadamard(n: int) -> torch.Tensor:
    """Unnormalized Sylvester Hadamard matrix of size n x n."""
    if n not in _HADAMARD_CACHE:
        if n == 1:
            h = torch.ones(1, 1)
        else:
            h = _hadamard(n // 2)
            top = torch.cat([h, h], dim=1)
            bottom = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bottom], dim=0)
        _HADAMARD_CACHE[n] = h
    return _HADAMARD_CACHE[n]


def make_block_hadamard(size: int, block: int = 32) -> torch.Tensor:
    """Return an orthogonal block-diagonal Hadamard matrix of shape [size, size]."""
    if size % block != 0:
        raise ValueError(f"size ({size}) must be divisible by block ({block})")
    h = _hadamard(block).float() / math.sqrt(block)
    full = torch.zeros(size, size)
    for i in range(size // block):
        full[i * block : (i + 1) * block, i * block : (i + 1) * block] = h
    return full


def _fp4_e2m1_quantize(x: torch.Tensor) -> torch.Tensor:
    """Round float tensor to nearest FP4 E2M1 value in [-6, 6]."""
    sign = torch.sign(x)
    ax = x.abs().clamp(max=6.0)
    levels = FP4_E2M1_LEVELS.to(device=x.device, dtype=torch.float32)
    boundaries = _FP4_BOUNDARIES.to(device=x.device, dtype=torch.float32)
    idx = torch.bucketize(ax, boundaries)
    return sign * levels[idx]


def search_mxfp4_scale(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Per-group E8M0 power-of-2 scale search minimizing FP4 E2M1 MSE.

    Args:
        w: Weight tensor whose last dimension is the input feature dimension.
        group_size: MXFP4 block size (32).

    Returns:
        A float32 tensor of shape [num_groups] with power-of-2 scales.
    """
    if w.shape[-1] % group_size != 0:
        raise ValueError(f"Last dim {w.shape[-1]} must be divisible by group_size {group_size}")

    wf = w.float().reshape(-1, group_size)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-30)
    e0 = torch.ceil(torch.log2(amax / 6.0)).clamp(-126.0, 126.0)

    # Candidate offsets around the no-clipping exponent.  The searched range is
    # intentionally asymmetric: clipping large values is often MSE-optimal for
    # low-precision formats, whereas larger scales only add quantization noise.
    offsets = torch.tensor([-8, -7, -6, -5, -4, -3, -2, -1, 0, 1], dtype=torch.float32)

    best_se = torch.full_like(e0, float("inf"))
    best_scale = 2.0**e0

    for off in offsets:
        e = (e0 + off).clamp(-126.0, 126.0)
        s = 2.0**e
        q = _fp4_e2m1_quantize(wf / s.unsqueeze(-1)) * s.unsqueeze(-1)
        se = (wf - q).pow(2).sum(dim=-1)
        better = se < best_se
        best_se = torch.where(better, se, best_se)
        best_scale = torch.where(better, s, best_scale)

    return best_scale


class RotatedFP4Linear(nn.Module):
    """Fused x @ H rotation + MXFP4 quantized linear layer."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        H: torch.Tensor,
        w_scale: torch.Tensor,
        fmt: str = "mxfp4",
    ):
        super().__init__()
        rotated_weight = (weight.float() @ H.float()).to(weight.dtype)
        self.weight = nn.Parameter(rotated_weight)
        if bias is not None:
            self.bias = nn.Parameter(bias.clone())
        else:
            self.bias = None
        self.register_buffer("H", H.float())
        self.register_buffer("w_scale", w_scale.clone())
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = (x.float() @ self.H).to(x.dtype)
        return sealed_fp4_gemm(x_rot, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class RotatedLinear(nn.Module):
    """Unquantized linear layer with a fused input block-Hadamard rotation."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], H: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter((weight.float() @ H.float()).to(weight.dtype))
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None
        self.register_buffer("H", H.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = (x.float() @ self.H).to(x.dtype)
        return F.linear(x_rot, self.weight, self.bias)


class QuantizedOlmoeExperts(nn.Module):
    """3D OLMoE experts with fused rotations and MXFP4 sealed GEMMs."""

    def __init__(
        self,
        num_experts: int,
        d_model: int,
        d_ff: int,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        H_in: torch.Tensor,
        H_down: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_scale: torch.Tensor,
        fmt: str = "mxfp4",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff

        gate_up_rot = torch.matmul(gate_up_proj.float(), H_in.float()).to(gate_up_proj.dtype)
        down_rot = torch.matmul(down_proj.float(), H_down.float()).to(down_proj.dtype)

        self.gate_up_proj = nn.Parameter(gate_up_rot)
        self.down_proj = nn.Parameter(down_rot)
        self.register_buffer("gate_up_scale", gate_up_scale.clone())
        self.register_buffer("down_scale", down_scale.clone())
        self.register_buffer("H_in", H_in.float())
        self.register_buffer("H_down", H_down.float())
        self.fmt = fmt

    def forward(
        self,
        x: torch.Tensor,
        top_k_indices: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        x_flat = (x_flat.float() @ self.H_in).to(x.dtype)

        idx_flat = top_k_indices.reshape(-1, top_k_indices.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)

        for e in range(self.num_experts):
            mask = idx_flat == e
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.where(mask)
            x_e = x_flat[tok_idx]

            gate_up = sealed_fp4_gemm(
                x_e,
                self.gate_up_proj[e],
                fmt=self.fmt,
                w_scale=self.gate_up_scale[e],
            )
            gate, up = gate_up.chunk(2, dim=-1)
            act = F.silu(gate) * up

            act_rot = (act.float() @ self.H_down).to(act.dtype)
            expert_out = sealed_fp4_gemm(
                act_rot,
                self.down_proj[e],
                fmt=self.fmt,
                w_scale=self.down_scale[e],
            )
            out.index_add_(0, tok_idx, expert_out * w_flat[tok_idx, slot_idx].unsqueeze(-1))

        return out.view(B, T, C)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Quantize ProxyMoEModel to hardware-faithful MXFP4.

    The calibration data is currently used only for shape/dtype context; the
    scale search is weight-only.  Activation quantization is handled exactly by
    sealed_fp4_gemm, and the fused Hadamard rotations remove the model's
    structured 50x activation outliers before activation quantization.
    """
    if fmt != "mxfp4":
        raise ValueError("Only fmt='mxfp4' is supported by this pipeline")

    d_model = model.d_model
    d_ff = model.layers[0].experts.d_ff
    H_in = make_block_hadamard(d_model, 32)
    H_out = make_block_hadamard(d_model, 32)
    H_down = make_block_hadamard(d_ff, 32)

    for layer in model.layers:
        attn = layer.self_attn

        # q/k/v consume outlier-bearing post-LN activations.
        for name in ("q_proj", "k_proj", "v_proj"):
            lin = getattr(attn, name)
            w_rot = (lin.weight.data.float() @ H_in).to(lin.weight.dtype)
            w_scale = search_mxfp4_scale(w_rot)
            setattr(attn, name, RotatedFP4Linear(lin.weight.data, lin.bias, H_in, w_scale, fmt=fmt))

        # o_proj consumes attention outputs; rotating it also improves activation
        # quantization robustness without changing the mathematical output.
        lin = attn.o_proj
        w_rot = (lin.weight.data.float() @ H_out).to(lin.weight.dtype)
        w_scale = search_mxfp4_scale(w_rot)
        setattr(attn, "o_proj", RotatedFP4Linear(lin.weight.data, lin.bias, H_out, w_scale, fmt=fmt))

        # Router gate is left unquantized, but it consumes the same outlier-bearing
        # hidden state as the expert gate_up projection.
        gate = layer.gate
        layer.gate = RotatedLinear(gate.weight.data, gate.bias, H_in)

        experts = layer.experts
        gate_up_rot = torch.matmul(experts.gate_up_proj.data.float(), H_in).to(
            experts.gate_up_proj.dtype
        )
        down_rot = torch.matmul(experts.down_proj.data.float(), H_down).to(
            experts.down_proj.dtype
        )

        gate_up_scale = search_mxfp4_scale(gate_up_rot).view(experts.num_experts, -1)
        down_scale = search_mxfp4_scale(down_rot).view(experts.num_experts, -1)

        layer.experts = QuantizedOlmoeExperts(
            num_experts=experts.num_experts,
            d_model=experts.d_model,
            d_ff=experts.d_ff,
            gate_up_proj=experts.gate_up_proj.data,
            down_proj=experts.down_proj.data,
            H_in=H_in,
            H_down=H_down,
            gate_up_scale=gate_up_scale,
            down_scale=down_scale,
            fmt=fmt,
        )

    return model
