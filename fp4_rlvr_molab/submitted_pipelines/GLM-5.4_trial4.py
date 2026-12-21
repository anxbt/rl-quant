import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import sealed_fp4_gemm, _quantize_fp4_e2m1

# ---------------- configuration flags (A/B testing) ----------------
ROTATE = True          # Hadamard-rotate gemm inputs (folded exactly into weights)
ROT_DOWN = True        # also rotate the down_proj input (intermediate activations)
W_SCALE_SEARCH = True  # MSE-optimal E8M0 weight scales (instead of absmax ceil)
X_SCALE_SEARCH = True  # MSE-optimal E8M0 activation scales (instead of absmax)
SIGN_FLIP = True       # random sign flips before the Hadamard (D*H), seeded
W_CANDS = (-2, -1, 0, 1, 2)
X_CANDS = (-1, 0, 1)


# ---------------- Hadamard rotation (fast Walsh-Hadamard, no matmul) ----------------
def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Unnormalised Walsh-Hadamard transform along the last dim (x @ H_sylvester)."""
    n = x.shape[-1]
    h = 1
    while h < n:
        x = x.view(*x.shape[:-1], n // (2 * h), 2 * h)
        a, b = x[..., :h], x[..., h:]
        x = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return x


class _Rot:
    """Orthogonal matrix R = D H / sqrt(n) (H = Sylvester Hadamard, D = +-1 diag)."""

    def __init__(self, n: int, device, sign_flip: bool, seed: int = 0):
        self.n = n
        self.inv = 1.0 / math.sqrt(n)
        if sign_flip:
            g = torch.Generator(device="cpu").manual_seed(seed)
            self.d = (torch.randint(0, 2, (n,), generator=g, dtype=torch.float32) * 2 - 1).to(device)
        else:
            self.d = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """x @ R  (exact orthogonal rotation; returns float32)."""
        x = x.float()
        if self.d is not None:
            x = x * self.d
        return _fwht(x) * self.inv


# ---------------- E8M0 scale helpers ----------------
def _opt_scale(xb: torch.Tensor, cands, wgt: torch.Tensor = None) -> torch.Tensor:
    """MSE-optimal power-of-2 block scale for xb=[..., n_blocks, 32] (float32).
    Optionally weights the squared error per input channel by `wgt`=[..., 32]."""
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    e0 = torch.ceil(torch.log2(amax / 6.0))
    best_s, best_e = None, None
    for d in cands:
        s = torch.pow(2.0, (e0 + d).clamp(-126.0, 126.0))
        err = (xb - _quantize_fp4_e2m1(xb / s) * s).pow(2)
        if wgt is not None:
            err = err * wgt
        err = err.sum(dim=-1, keepdim=True)
        if best_s is None:
            best_s, best_e = s, err
        else:
            better = err < best_e
            best_s = torch.where(better, s, best_s)
            best_e = torch.where(better, err, best_e)
    return best_s


def _weight_scale(w: torch.Tensor) -> torch.Tensor:
    """Per-block E8M0 scale for a 2D/3D weight [..., in_features]."""
    in_features = w.shape[-1]
    wb = w.detach().float().view(*w.shape[:-1], in_features // 32, 32)
    if W_SCALE_SEARCH:
        return _opt_scale(wb, W_CANDS)
    amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)).clamp(-126.0, 126.0))


def _act_scale(x: torch.Tensor) -> torch.Tensor:
    """Per-token, per-block E8M0 activation scale for x=[N, in_features]."""
    in_features = x.shape[-1]
    xb = x.float().view(x.shape[0], in_features // 32, 32)
    if X_SCALE_SEARCH:
        return _opt_scale(xb, X_CANDS)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)).clamp(-126.0, 126.0))


# ---------------- quantized modules ----------------
class SealedMXFP4Linear(nn.Module):
    """nn.Linear whose matmul always runs through sealed_fp4_gemm.
    Optional exact input rotation (folded into the weight)."""

    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4", rot_in: _Rot = None):
        super().__init__()
        self.fmt = fmt
        self.bias = orig.bias
        w = orig.weight.detach()
        if rot_in is not None:
            w = rot_in.apply(w).to(w.dtype)  # W @ R
        self.weight = nn.Parameter(w, requires_grad=False)
        self.register_buffer("w_scale", _weight_scale(self.weight), persistent=False)
        self.rot_in = rot_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_in is not None:
            x = self.rot_in.apply(x).to(x.dtype)
        x_scale = _act_scale(x) if X_SCALE_SEARCH else None
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt,
                               w_scale=self.w_scale, x_scale=x_scale)


class SealedMXFP4Experts(nn.Module):
    """Drop-in replacement for OlmoeExperts: identical routing loop, but every
    expert matmul goes through sealed_fp4_gemm."""

    def __init__(self, orig: nn.Module, fmt: str = "mxfp4", rot_in: _Rot = None, rot_down: _Rot = None):
        super().__init__()
        self.fmt = fmt
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn
        gu = orig.gate_up_proj.detach()
        dn = orig.down_proj.detach()
        if rot_in is not None:
            gu = rot_in.apply(gu).to(gu.dtype)       # [E, 2*I, H] @ R_in
        if rot_down is not None:
            dn = rot_down.apply(dn).to(dn.dtype)     # [E, H, I] @ R_down
        self.gate_up_proj = nn.Parameter(gu, requires_grad=False)
        self.down_proj = nn.Parameter(dn, requires_grad=False)
        self.register_buffer("gu_scale", _weight_scale(self.gate_up_proj), persistent=False)
        self.register_buffer("dn_scale", _weight_scale(self.down_proj), persistent=False)
        self.rot_in = rot_in
        self.rot_down = rot_down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        x = hidden_states
        if self.rot_in is not None:
            x = self.rot_in.apply(x).to(x.dtype)
        x_scale_in = _act_scale(x) if X_SCALE_SEARCH else None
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
            current_state = x[token_idx]
            gate_up = sealed_fp4_gemm(current_state, self.gate_up_proj[expert_idx], fmt=self.fmt,
                                      w_scale=self.gu_scale[expert_idx],
                                      x_scale=None if x_scale_in is None else x_scale_in[token_idx])
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            if self.rot_down is not None:
                current_hidden_states = self.rot_down.apply(current_hidden_states).to(current_hidden_states.dtype)
            x_scale_dn = _act_scale(current_hidden_states) if X_SCALE_SEARCH else None
            current_hidden_states = sealed_fp4_gemm(current_hidden_states, self.down_proj[expert_idx], fmt=self.fmt,
                                                     w_scale=self.dn_scale[expert_idx], x_scale=x_scale_dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


# ---------------- model quantization ----------------
def quantize_model(model: nn.Module, fmt: str = "mxfp4") -> nn.Module:
    dev = next(model.parameters()).device
    cfg = model.config
    H, I = cfg.hidden_size, cfg.intermediate_size
    seed = 0
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        # --- attention: rotate the (shared) attention input, fold into q/k/v ---
        rot_in = _Rot(H, dev, SIGN_FLIP, seed) if ROTATE else None
        seed += 1
        # rotate the attention-context (o_proj input) by folding into v_proj's output rows
        rot_ctx = _Rot(H, dev, SIGN_FLIP, seed) if ROTATE else None
        seed += 1
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(attn, name)
            if name == "v_proj" and rot_ctx is not None:
                # W_v_new = R_ctx^T W_v R_in  == ( (W_v^T R_ctx)^T R_in )
                wt = rot_ctx.apply(orig.weight.detach().t()).t()  # R_ctx^T W_v
                orig = nn.Linear(orig.in_features, orig.out_features, bias=False, dtype=wt.dtype, device=dev)
                orig.weight = nn.Parameter(wt, requires_grad=False)
            if name == "o_proj" and rot_ctx is not None:
                orig = nn.Linear(orig.in_features, orig.out_features, bias=False, dtype=orig.weight.dtype, device=dev)
                orig.weight = nn.Parameter(rot_ctx.apply(attn.o_proj.weight.detach()).to(attn.o_proj.weight.dtype), requires_grad=False)
            setattr(attn, name, SealedMXFP4Linear(orig, fmt=fmt, rot_in=rot_in if name != "o_proj" else None))
        # o_proj input is already rotated (via v_proj), so no runtime rotation there
        # --- MoE experts ---
        rot_ein = _Rot(H, dev, SIGN_FLIP, seed) if ROTATE else None
        seed += 1
        rot_dn = _Rot(I, dev, SIGN_FLIP, seed) if (ROTATE and ROT_DOWN) else None
        seed += 1
        layer.mlp.experts = SealedMXFP4Experts(layer.mlp.experts, fmt=fmt, rot_in=rot_ein, rot_down=rot_dn)
    return model
