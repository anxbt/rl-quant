import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import sealed_fp4_gemm, _quantize_fp4_e2m1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_hadamard(n: int, device, seed: int = 0) -> torch.Tensor:
    """Randomized (signed) Walsh-Hadamard transform of size n (power of 2)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float32) * 2.0 - 1.0
    return (H * signs.unsqueeze(0)).to(device)  # R, orthogonal


def _opt_block_scales(w: torch.Tensor) -> torch.Tensor:
    """MSE-optimal power-of-two (E8M0) scales per 32-block. w: (out, in) float32."""
    out_f, in_f = w.shape
    n_blocks = in_f // 32
    wb = w.view(out_f, n_blocks, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    base = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
    best_s = base
    best_e = None
    for k in (-2, -1, 0, 1):
        s = base * (2.0 ** k)
        q = _quantize_fp4_e2m1(wb / s) * s
        e = (q - wb).pow(2).sum(dim=-1, keepdim=True)
        if best_e is None:
            best_e, best_s = e, s
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_s = torch.where(m, s, best_s)
    return best_s.squeeze(-1)  # (out_f, n_blocks)


# ---------------------------------------------------------------------------
# Quantized linear (attention projections)
# ---------------------------------------------------------------------------

class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4", rot: torch.Tensor = None):
        super().__init__()
        self.fmt = fmt
        w = orig.weight.data.float()
        if rot is not None:
            w = w @ rot.to(w.dtype)
        self.weight = nn.Parameter(w.to(orig.weight.dtype))
        self.bias = orig.bias
        self.register_buffer("w_scale", _opt_block_scales(w), persistent=False)
        if rot is not None:
            self.register_buffer("rot", rot.to(orig.weight.dtype), persistent=False)
        else:
            self.rot = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot is not None:
            x = x @ self.rot
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


# ---------------------------------------------------------------------------
# Quantized MoE experts (full sealed_fp4_gemm coverage per expert)
# ---------------------------------------------------------------------------

class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig: nn.Module, fmt: str = "mxfp4"):
        super().__init__()
        self.fmt = fmt
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn

        dev = orig.gate_up_proj.device
        dt = orig.gate_up_proj.dtype
        R1 = _make_hadamard(self.hidden_dim, dev, seed=1).to(dt)      # for expert input
        R2 = _make_hadamard(self.intermediate_dim, dev, seed=2).to(dt)  # for intermediate

        E = self.num_experts
        gu = torch.empty_like(orig.gate_up_proj.data, dtype=torch.float32)
        dn = torch.empty_like(orig.down_proj.data, dtype=torch.float32)
        gu_s = torch.empty(E, 2 * self.intermediate_dim, self.hidden_dim // 32,
                           device=dev, dtype=torch.float32)
        dn_s = torch.empty(E, self.hidden_dim, self.intermediate_dim // 32,
                           device=dev, dtype=torch.float32)
        for e in range(E):
            wgu = orig.gate_up_proj.data[e].float() @ R1.float()
            wdn = orig.down_proj.data[e].float() @ R2.float()
            gu[e] = wgu
            dn[e] = wdn
            gu_s[e] = _opt_block_scales(wgu)
            dn_s[e] = _opt_block_scales(wdn)
        self.gate_up_proj = nn.Parameter(gu.to(dt))
        self.down_proj = nn.Parameter(dn.to(dt))
        self.register_buffer("gu_scale", gu_s, persistent=False)
        self.register_buffer("dn_scale", dn_s, persistent=False)
        self.register_buffer("rot_in", R1, persistent=False)
        self.register_buffer("rot_mid", R2, persistent=False)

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
            x = current_state @ self.rot_in
            gate, up = sealed_fp4_gemm(
                x, self.gate_up_proj[expert_idx], fmt=self.fmt,
                w_scale=self.gu_scale[expert_idx]).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            h = h @ self.rot_mid
            current_hidden_states = sealed_fp4_gemm(
                h, self.down_proj[expert_idx], fmt=self.fmt,
                w_scale=self.dn_scale[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    # Rotations for attention projections (input dim = hidden size)
    hidden = model.config.hidden_size
    rot_attn = _make_hadamard(hidden, dev, seed=3).to(dt)

    for name, mod in list(model.named_modules()):
        if name.endswith("mlp.experts") and mod.__class__.__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Experts(mod, fmt=fmt))
        elif isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Linear(mod, fmt=fmt, rot=rot_attn))
    return model
