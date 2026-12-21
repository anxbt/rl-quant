import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import sealed_fp4_gemm

# ---------------- FP4 helpers (mirror quant_spec's E2M1 quantizer) --------------
_FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_FP4_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def _quantize_fp4(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 value (identical to quant_spec._quantize_fp4_e2m1, memory-light)."""
    ax = x.abs().clamp(max=6.0)
    idx = torch.bucketize(ax, _FP4_MIDS.to(x.device))
    return torch.sign(x) * _FP4_LEVELS.to(x.device)[idx]


def _best_e8m0_scale(w_blocks: torch.Tensor, deltas=(-2, -1, 0, 1)) -> torch.Tensor:
    """Per-block (..., n_blocks, 1) power-of-2 scale minimizing weight MSE."""
    amax = w_blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    base = torch.ceil(torch.log2(amax / 6.0))
    best_s = None
    best_e = None
    for d in deltas:
        s = torch.pow(2.0, (base + d).clamp(-126.0, 126.0))
        q = _quantize_fp4(w_blocks / s) * s
        err = (q - w_blocks).pow(2).sum(dim=-1, keepdim=True)
        if best_e is None:
            best_e, best_s = err, s
        else:
            m = err < best_e
            best_e = torch.where(m, err, best_e)
            best_s = torch.where(m, s, best_s)
    return best_s


# ---------------- Randomized Hadamard rotation (shared across layers) ----------
_ROT_CACHE = {}


def _get_rotation(n: int, device) -> torch.Tensor:
    """R = H @ diag(+-1): orthogonal, symmetric-Hadamard based. Flattens outliers."""
    key = (n, str(device))
    if key not in _ROT_CACHE:
        H = torch.ones(1, 1, device=device)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / math.sqrt(n)
        g = torch.Generator(device="cpu").manual_seed(1234 + n)
        signs = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1).to(device)
        _ROT_CACHE[key] = H * signs.unsqueeze(0)
    return _ROT_CACHE[key]


def _rotate(x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return (x.float() @ R).to(x.dtype)


# ---------------- Sealed attention projections ----------------
class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.fmt = fmt
        self.bias = orig.bias
        w = orig.weight.data
        n_in = w.shape[1]
        self._R = _get_rotation(n_in, w.device)
        w_rot = (w.float() @ self._R).to(w.dtype)
        self.weight = nn.Parameter(w_rot, requires_grad=False)
        wb = w_rot.float().view(w_rot.shape[0], n_in // 32, 32)
        self.register_buffer("w_scale", _best_e8m0_scale(wb))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _rotate(x, self._R)
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


# ---------------- Sealed MoE experts ----------------
class SealedMXFP4Experts(nn.Module):
    """Drop-in replacement for OlmoeExperts: every expert GEMM goes through
    sealed_fp4_gemm with Hadamard-rotated weights/activations."""

    def __init__(self, orig, fmt: str = "mxfp4"):
        super().__init__()
        self.fmt = fmt
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn

        dev = orig.gate_up_proj.device
        self._R1 = _get_rotation(self.hidden_dim, dev)       # for gate_up inputs
        self._R2 = _get_rotation(self.intermediate_dim, dev)  # for down inputs

        gu = torch.matmul(orig.gate_up_proj.data.float(), self._R1).to(torch.bfloat16)
        dn = torch.matmul(orig.down_proj.data.float(), self._R2).to(torch.bfloat16)
        self.gate_up_proj = nn.Parameter(gu, requires_grad=False)
        self.down_proj = nn.Parameter(dn, requires_grad=False)

        gu_scales = []
        dn_scales = []
        for e in range(self.num_experts):
            wb = gu[e].float().view(gu.shape[1], self.hidden_dim // 32, 32)
            gu_scales.append(_best_e8m0_scale(wb))
            wb = dn[e].float().view(dn.shape[1], self.intermediate_dim // 32, 32)
            dn_scales.append(_best_e8m0_scale(wb))
        self.register_buffer("gu_scale", torch.stack(gu_scales))
        self.register_buffer("dn_scale", torch.stack(dn_scales))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for hit in expert_hit:
            expert_idx = int(hit[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]

            xs = _rotate(current_state, self._R1)
            gu = sealed_fp4_gemm(
                xs, self.gate_up_proj[expert_idx], fmt=self.fmt,
                w_scale=self.gu_scale[expert_idx],
            )
            gate, up = gu.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up

            hs = _rotate(current_hidden_states, self._R2)
            out = sealed_fp4_gemm(
                hs, self.down_proj[expert_idx], fmt=self.fmt,
                w_scale=self.dn_scale[expert_idx],
            )
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


# ---------------- Entry point ----------------
def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    for layer in model.model.layers:
        # Attention projections (q/k/v/o) -> sealed FP4 GEMM
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            attn = layer.self_attn
            setattr(attn, name, SealedMXFP4Linear(getattr(attn, name), fmt=fmt))
        # MoE experts -> sealed FP4 GEMM (router gate and lm_head stay high precision)
        layer.mlp.experts = SealedMXFP4Experts(layer.mlp.experts, fmt=fmt)
    return model
