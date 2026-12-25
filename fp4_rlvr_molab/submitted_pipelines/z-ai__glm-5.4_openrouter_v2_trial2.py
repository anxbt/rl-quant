
import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import sealed_fp4_gemm, quant_e2m1_rne


def _hadamard(n: int, device, dtype) -> torch.Tensor:
    H = torch.ones(1, 1, device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / (n ** 0.5)).to(dtype)


def _best_w_scale(w: torch.Tensor, group: int = 32) -> torch.Tensor:
    """Per-group power-of-2 scale minimizing weight quantization MSE."""
    with torch.no_grad():
        out, inn = w.shape
        wb = w.float().view(out, inn // group, group)
        amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        exp0 = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
        best_err = None
        best_s = None
        for d in (0.0, -1.0, -2.0, 1.0):
            s = torch.pow(2.0, (exp0 + d).clamp(-126.0, 126.0))
            q = quant_e2m1_rne(wb / s) * s
            err = ((q - wb) ** 2).sum(dim=-1, keepdim=True)
            if best_err is None:
                best_err, best_s = err, s
            else:
                take = err < best_err
                best_err = torch.where(take, err, best_err)
                best_s = torch.where(take, s, best_s)
        return best_s.view(out, inn // group)


def _best_x_scale(x2d: torch.Tensor, group: int = 32) -> torch.Tensor:
    """Per-token/per-group power-of-2 scale minimizing activation MSE."""
    with torch.no_grad():
        m, k = x2d.shape
        xb = x2d.float().view(m, k // group, group)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        exp0 = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
        s0 = torch.pow(2.0, exp0)
        s1 = torch.pow(2.0, (exp0 - 1.0).clamp(-126.0, 126.0))
        e0 = ((quant_e2m1_rne(xb / s0) * s0 - xb) ** 2).sum(dim=-1, keepdim=True)
        e1 = ((quant_e2m1_rne(xb / s1) * s1 - xb) ** 2).sum(dim=-1, keepdim=True)
        return torch.where(e1 < e0, s1, s0).view(m, k // group)


class SealedRotatedLinear(nn.Module):
    """nn.Linear replaced by a sealed FP4 GEMM with a fused input rotation.

    y = x W^T  is computed as  (x R) (W R)^T  with R orthogonal (Hadamard).
    """

    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        device = orig.weight.device
        dtype = orig.weight.dtype
        self.register_buffer("R", _hadamard(orig.weight.shape[1], device, dtype), persistent=False)
        weight = (orig.weight.float() @ self.R.float()).to(dtype)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = orig.bias
        self.fmt = fmt
        self.register_buffer("w_scale", _best_w_scale(self.weight).to(device), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]) @ self.R
        out = sealed_fp4_gemm(
            x2, self.weight, self.bias, fmt=self.fmt,
            w_scale=self.w_scale,
            x_scale=_best_x_scale(x2) if x2.shape[0] <= 4096 else None,
        )
        return out.view(*shape[:-1], self.weight.shape[0])


class SealedExperts(nn.Module):
    """Drop-in replacement for OlmoeExperts routing every expert GEMM through
    sealed_fp4_gemm, with Hadamard rotations and MSE-optimal power-of-2 scales."""

    def __init__(self, orig, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.fmt = fmt
        device = orig.gate_up_proj.device
        dtype = orig.gate_up_proj.dtype
        hidden_dim = orig.gate_up_proj.shape[2]
        inter_dim = orig.down_proj.shape[2]

        self.register_buffer("R1", _hadamard(hidden_dim, device, dtype), persistent=False)
        self.register_buffer("R2", _hadamard(inter_dim, device, dtype), persistent=False)

        gu = orig.gate_up_proj  # (E, 2*I, H)
        dp = orig.down_proj      # (E, H, I)
        gu_rot = torch.einsum("eoh,hk->eok", gu.float(), self.R1.float()).to(dtype)
        dp_rot = torch.einsum("ehi,ik->ehk", dp.float(), self.R2.float()).to(dtype)
        self.gate_up_proj = nn.Parameter(gu_rot, requires_grad=False)
        self.down_proj = nn.Parameter(dp_rot, requires_grad=False)

        gu_scale = torch.stack([_best_w_scale(gu_rot[e]) for e in range(self.num_experts)])
        dp_scale = torch.stack([_best_w_scale(dp_rot[e]) for e in range(self.num_experts)])
        self.register_buffer("gu_scale", gu_scale, persistent=False)
        self.register_buffer("dp_scale", dp_scale, persistent=False)

        self.act_fn = orig.act_fn
        self.intermediate_dim = inter_dim
        self.hidden_dim = hidden_dim

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            state_rot = current_state.reshape(-1, self.hidden_dim) @ self.R1
            gu_out = sealed_fp4_gemm(
                state_rot, self.gate_up_proj[expert_idx], None,
                fmt=self.fmt, w_scale=self.gu_scale[expert_idx],
                x_scale=_best_x_scale(state_rot) if state_rot.shape[0] <= 4096 else None,
            )
            gate, up = gu_out.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            h_rot = current_hidden_states.reshape(-1, self.intermediate_dim) @ self.R2
            out = sealed_fp4_gemm(
                h_rot, self.down_proj[expert_idx], None,
                fmt=self.fmt, w_scale=self.dp_scale[expert_idx],
                x_scale=_best_x_scale(h_rot) if h_rot.shape[0] <= 4096 else None,
            )
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    for name, mod in list(model.named_modules()):
        if type(mod).__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedExperts(mod, fmt=fmt))

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedRotatedLinear(mod, fmt=fmt))
    return model
