import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import sealed_fp4_gemm

_FP4_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


# ----------------------------------------------------------------------------- utils
def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard transform along the last dim (power of two). Returns x @ H / sqrt(d)."""
    d = x.shape[-1]
    lead = x.shape[:-1]
    v = x.reshape(-1, d)
    for _ in range(int(math.log2(d))):
        v = v.view(-1, d // 2, 2)
        a, b = v[..., 0], v[..., 1]
        v = torch.stack((a + b, a - b), dim=-1).view(-1, d)
    return v.view(*lead, d) / math.sqrt(d)


def _quant_fp4(xn: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(xn)
    ax = xn.abs().clamp(max=6.0)
    levels = _FP4_LEVELS.to(device=ax.device, dtype=ax.dtype)
    idx = torch.argmin((ax.unsqueeze(-1) - levels).abs(), dim=-1)
    return sign * levels[idx]


def _best_e8m0_scale(blocks: torch.Tensor, n_clip: int = 1) -> torch.Tensor:
    """MSE-optimal E8M0 scale per 32-block, searching absmax scale and clipped (halved) scales."""
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    e0 = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
    best_err = None
    best_s = None
    for c in range(n_clip + 1):
        s = torch.pow(2.0, e0 - c)
        err = ((_quant_fp4(blocks / s) * s - blocks) ** 2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    return best_s


def _fold_rotation(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Return w @ (diag(signs) H / sqrt(d)) so that (x R^T) @ w'^T == x @ w^T."""
    d = w.shape[1]
    return _hadamard(w.float() * signs.to(w.device).float()).to(w.dtype)


def _weight_scales(w: torch.Tensor) -> torch.Tensor:
    nb = w.shape[1] // 32
    return _best_e8m0_scale(w.float().view(w.shape[0], nb, 32)).view(w.shape[0], nb, 1)


def _rotated_input(x: torch.Tensor, signs: torch.Tensor, search: bool) -> tuple:
    xr = _hadamard(x.float()).to(x.dtype)
    if not search:
        return xr, None
    nb = xr.shape[-1] // 32
    xs = _best_e8m0_scale(xr.float().view(-1, nb, 32)).view(xr.shape[:-1] + (nb, 1))
    return xr, xs


# ----------------------------------------------------------------------------- modules
class RotatedMXFP4Linear(nn.Module):
    """nn.Linear replacement: online Hadamard rotation of activations (folded into weights) + sealed MXFP4 GEMM."""

    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4", search_act: bool = True):
        super().__init__()
        d = orig.in_features
        g = torch.Generator(device=orig.weight.device)
        g.manual_seed(1234 + d)
        signs = torch.randint(0, 2, (d,), generator=g, device=orig.weight.device, dtype=torch.int64) * 2 - 1
        self.register_buffer("rot_signs", signs.to(torch.float32))
        w = _fold_rotation(orig.weight.data, signs)
        self.weight = nn.Parameter(w, requires_grad=False)
        self.bias = orig.bias
        self.fmt = fmt
        self.search_act = search_act
        self.register_buffer("w_scale", _weight_scales(w.detach()).to(torch.float32), persistent=False)
        self.in_features = d
        self.out_features = orig.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xs = _rotated_input(x, self.rot_signs, self.search_act)
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale, x_scale=xs)


class RotatedMXFP4Experts(nn.Module):
    """Drop-in replacement for OlmoeExperts routing every expert GEMM through sealed_fp4_gemm."""

    def __init__(self, orig, fmt: str = "mxfp4", search_act: bool = True):
        super().__init__()
        dev = orig.gate_up_proj.device
        self.num_experts = orig.num_experts
        self.act_fn = orig.act_fn
        self.fmt = fmt
        self.search_act = search_act
        d_in = orig.gate_up_proj.shape[2]
        d_h = orig.down_proj.shape[2]

        g1 = torch.Generator(device=dev); g1.manual_seed(4321)
        s1 = (torch.randint(0, 2, (d_in,), generator=g1, device=dev, dtype=torch.int64) * 2 - 1).float()
        g2 = torch.Generator(device=dev); g2.manual_seed(8765)
        s2 = (torch.randint(0, 2, (d_h,), generator=g2, device=dev, dtype=torch.int64) * 2 - 1).float()
        self.register_buffer("rot_signs_in", s1)
        self.register_buffer("rot_signs_h", s2)

        gu = orig.gate_up_proj.data  # (E, 2*h, d)
        dn = orig.down_proj.data      # (E, d, h)
        E = gu.shape[0]
        gu_new = torch.empty_like(gu)
        dn_new = torch.empty_like(dn)
        gu_scale = torch.empty(E, gu.shape[1], d_in // 32, 1, device=dev)
        dn_scale = torch.empty(E, dn.shape[1], d_h // 32, 1, device=dev)
        for e in range(E):
            gu_new[e] = _fold_rotation(gu[e], s1)
            dn_new[e] = _fold_rotation(dn[e], s2)
            gu_scale[e] = _weight_scales(gu_new[e])
            dn_scale[e] = _weight_scales(dn_new[e])
        self.gate_up_proj = nn.Parameter(gu_new, requires_grad=False)
        self.down_proj = nn.Parameter(dn_new, requires_grad=False)
        self.register_buffer("gu_scale", gu_scale, persistent=False)
        self.register_buffer("dn_scale", dn_scale, persistent=False)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        # rotate all tokens once (shared across experts)
        xr, xs = _rotated_input(hidden_states, self.rot_signs_in, self.search_act)
        nb_h = self.down_proj.shape[2] // 32
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            x_e = xr[token_idx]
            xs_e = xs[token_idx] if xs is not None else None
            gate, up = sealed_fp4_gemm(x_e, self.gate_up_proj[expert_idx], fmt=self.fmt,
                                       w_scale=self.gu_scale[expert_idx], x_scale=xs_e).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            hr, hs = _rotated_input(h, self.rot_signs_h, self.search_act)
            out = sealed_fp4_gemm(hr, self.down_proj[expert_idx], fmt=self.fmt,
                                  w_scale=self.dn_scale[expert_idx], x_scale=hs)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(out.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


# ----------------------------------------------------------------------------- entry point
def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    if getattr(model, "_mxfp4_quantized", False):
        return model
    search_act = True
    for name, mod in list(model.named_modules()):
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if type(mod).__name__ == "OlmoeExperts":
            setattr(parent, attr, RotatedMXFP4Experts(mod, fmt=fmt, search_act=search_act))
        elif isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            setattr(parent, attr, RotatedMXFP4Linear(mod, fmt=fmt, search_act=search_act))
    model._mxfp4_quantized = True
    return model
