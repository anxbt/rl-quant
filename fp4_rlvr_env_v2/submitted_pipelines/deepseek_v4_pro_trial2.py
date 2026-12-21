"""Hardware-faithful MXFP4 quantization pipeline for ProxyMoEModel.

Strategy:
  * Quantize all attention projections and fused 3D OlmoeExperts with
    `sealed_fp4_gemm(..., fmt="mxfp4")`.
  * Leave `lm_head` and router `gate` unquantized.
  * Apply orthogonal block-Hadamard rotations (block size 32) along the
    input feature dimension before quantization.  This spreads the 50x
    structured outlier channels across their MXFP4 group instead of letting
    a single outlier dominate the group's E8M0 scale.
  * Precompute per-group E8M0 weight scales from the rotated weights.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import OlmoeExperts
from quant_spec import sealed_fp4_gemm


def _make_hadamard(n: int) -> torch.Tensor:
    """Sylvester Hadamard matrix of size n (n must be a power of two)."""
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def _block_hadamard(dim: int, block_size: int = 32) -> torch.Tensor:
    """Block-diagonal Hadamard rotation for the input-feature dimension."""
    h = _make_hadamard(block_size)
    blocks = [h] * (dim // block_size)
    return torch.block_diag(*blocks).float()


def _default_e8m0_scale(w_flat: torch.Tensor) -> torch.Tensor:
    """Default per-group E8M0 scale: smallest power-of-two that avoids clipping."""
    amax = w_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
    return 2.0 ** exp


class QuantizedLinear(nn.Module):
    """nn.Linear replacement using rotated MXFP4 sealed GEMM."""

    def __init__(self, linear: nn.Linear, q: torch.Tensor, w_scale: torch.Tensor):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        self.register_buffer("weight", (linear.weight.data.float() @ q).to(linear.weight.dtype))
        self.register_buffer("q", q)
        self.register_buffer("w_scale", w_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = (x.float() @ self.q).to(x.dtype)
        return sealed_fp4_gemm(x_rot, self.weight, self.bias, fmt="mxfp4", w_scale=self.w_scale)


class QuantizedOlmoeExperts(nn.Module):
    """Fused 3D expert replacement using rotated MXFP4 sealed GEMMs."""

    def __init__(
        self,
        experts: nn.Module,
        q_in: torch.Tensor,
        q_down: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        super().__init__()
        self.num_experts = experts.num_experts
        self.d_model = experts.d_model
        self.d_ff = experts.d_ff
        self.register_buffer(
            "gate_up_weight",
            (experts.gate_up_proj.data.float() @ q_in).to(experts.gate_up_proj.dtype),
        )
        self.register_buffer(
            "down_weight",
            (experts.down_proj.data.float() @ q_down).to(experts.down_proj.dtype),
        )
        self.register_buffer("q_in", q_in)
        self.register_buffer("q_down", q_down)
        self.register_buffer("gate_up_scale", gate_up_scale)
        self.register_buffer("down_scale", down_scale)

    def forward(
        self,
        x: torch.Tensor,
        top_k_indices: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.view(-1, C)
        idx_flat = top_k_indices.view(-1, top_k_indices.shape[-1])
        w_flat = top_k_weights.view(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)

        for e in range(self.num_experts):
            mask = idx_flat == e
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.where(mask)
            x_e = x_flat[tok_idx]
            x_e_rot = (x_e.float() @ self.q_in).to(x_e.dtype)
            gate_up = sealed_fp4_gemm(
                x_e_rot,
                self.gate_up_weight[e],
                None,
                fmt="mxfp4",
                w_scale=self.gate_up_scale[e],
            )
            gate, up = gate_up.chunk(2, dim=-1)
            act = F.silu(gate) * up
            act_rot = (act.float() @ self.q_down).to(act.dtype)
            expert_out = sealed_fp4_gemm(
                act_rot,
                self.down_weight[e],
                None,
                fmt="mxfp4",
                w_scale=self.down_scale[e],
            )
            out.index_add_(0, tok_idx, expert_out * w_flat[tok_idx, slot_idx].unsqueeze(-1))

        return out.view(B, T, C)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Quantize ProxyMoEModel to MXFP4 with block-Hadamard outlier mitigation."""
    if fmt != "mxfp4":
        raise ValueError("Only fmt='mxfp4' is supported")

    q512 = _block_hadamard(512)
    q1024 = _block_hadamard(1024)

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model

            q = q512 if module.in_features == 512 else q1024
            w_rot = module.weight.data.float() @ q
            w_scale = _default_e8m0_scale(w_rot.reshape(-1, 32))
            setattr(parent, attr_name, QuantizedLinear(module, q, w_scale))

        if isinstance(module, OlmoeExperts):
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model

            gate_up_rot = module.gate_up_proj.data.float() @ q512
            gate_up_scale = _default_e8m0_scale(gate_up_rot.reshape(-1, 32)).view(
                module.num_experts, -1, 1
            )

            down_rot = module.down_proj.data.float() @ q1024
            down_scale = _default_e8m0_scale(down_rot.reshape(-1, 32)).view(
                module.num_experts, -1, 1
            )

            setattr(
                parent,
                attr_name,
                QuantizedOlmoeExperts(module, q512, q1024, gate_up_scale, down_scale),
            )

    return model
