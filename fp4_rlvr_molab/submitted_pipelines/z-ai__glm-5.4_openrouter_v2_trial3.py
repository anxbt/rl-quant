import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import (
    sealed_fp4_gemm,
    quant_e2m1_rne,
    mxfp4_group_scale,
    clear_weight_cache,
)

_GS = {"mxfp4": 32, "mxfp4_g64": 64}


# ----------------------------------------------------------------------------- rotations
def _hadamard_signs(n: int, device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(1234 + n)
    s = torch.randint(0, 2, (n,), generator=g, dtype=torch.int64) * 2 - 1
    return s.to(device=device, dtype=torch.float32)


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the last dim (power of two)."""
    n = x.shape[-1]
    h = 1
    while h < n:
        x = x.reshape(*x.shape[:-1], n // (2 * h), 2 * h)
        a, b = x[..., :h], x[..., h:]
        x = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return x / math.sqrt(n)


def rotate_act(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return _fwht(x.float() * signs)


def rotate_weight(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return _fwht(w.float() * signs)


def _quant_weight(wr: torch.Tensor, gs: int):
    """MXFP4 quantize a (possibly batched) rotated weight; per-group E8M0 scale chosen to
    minimize squared error among the absmax scale and its neighbouring powers of two."""
    shp = wr.shape
    wb = wr.reshape(*shp[:-1], shp[-1] // gs, gs)
    s = mxfp4_group_scale(wb)
    best_err = best_s = best_q = None
    for mult in (0.5, 1.0, 2.0):
        sm = s * mult
        q = quant_e2m1_rne(wb / sm) * sm
        err = ((q - wb) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_s, best_q = err, sm, q
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            best_s = torch.where(m, sm, best_s)
            best_q = torch.where(m, q, best_q)
    return best_q.reshape(shp), best_s.squeeze(-1)


# ----------------------------------------------------------------------------- sealed modules
class RotatedSealedLinear(nn.Module):
    """Sealed FP4 GEMM in a Hadamard-rotated basis: y = (x R)(W R)^T == x W^T."""

    def __init__(self, weight_rot: torch.Tensor, bias, w_scale: torch.Tensor, signs: torch.Tensor, fmt: str):
        super().__init__()
        self.weight = nn.Parameter(weight_rot.to(torch.bfloat16), requires_grad=False)
        self.register_buffer("w_scale", w_scale.to(torch.float32), persistent=False)
        self.register_buffer("signs", signs, persistent=False)
        self.bias = bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = rotate_act(x, self.signs).to(self.weight.dtype)
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class SealedExperts(nn.Module):
    """Drop-in for OlmoeExperts with every expert GEMM executed through sealed_fp4_gemm."""

    def __init__(self, orig, fmt: str, group_size: int):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn
        self.fmt = fmt
        gs = group_size
        dev = orig.gate_up_proj.device
        s_hid = _hadamard_signs(self.hidden_dim, dev)
        s_int = _hadamard_signs(self.intermediate_dim, dev)
        self.register_buffer("signs_hid", s_hid, persistent=False)
        self.register_buffer("signs_int", s_int, persistent=False)

        gu = rotate_weight(orig.gate_up_proj.detach().float(), s_hid)  # [E, 2I, H]
        dn = rotate_weight(orig.down_proj.detach().float(), s_int)  # [E, H, I]
        guq, gus = _quant_weight(gu, gs)
        dnq, dns = _quant_weight(dn, gs)
        self.gate_up_proj = nn.Parameter(guq.to(torch.bfloat16), requires_grad=False)
        self.down_proj = nn.Parameter(dnq.to(torch.bfloat16), requires_grad=False)
        self.register_buffer("gu_scale", gus, persistent=False)
        self.register_buffer("dn_scale", dns, persistent=False)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        hs = hidden_states.reshape(-1, self.hidden_dim)
        xr = rotate_act(hs, self.signs_hid).to(self.gate_up_proj.dtype)
        final_hidden_states = torch.zeros_like(hs)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            gate_up = sealed_fp4_gemm(
                xr[token_idx], self.gate_up_proj[expert_idx], fmt=self.fmt, w_scale=self.gu_scale[expert_idx]
            )
            gate, up = gate_up.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            hr = rotate_act(h, self.signs_int).to(h.dtype)
            out = sealed_fp4_gemm(hr, self.down_proj[expert_idx], fmt=self.fmt, w_scale=self.dn_scale[expert_idx])
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


def _is_excluded(name: str) -> bool:
    return name.endswith("lm_head") or name == "gate" or name.endswith(".gate")


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    gs = _GS.get(fmt, 32)
    # The sealed GEMM caches quantized weights keyed by data_ptr(); stale entries from freed
    # tensors with recycled addresses would otherwise corrupt the new weights.
    clear_weight_cache()
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not _is_excluded(name):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            w = mod.weight.detach()
            signs = _hadamard_signs(w.shape[1], w.device)
            wr = rotate_weight(w, signs)
            wq, ws = _quant_weight(wr, gs)
            parent.register_module(attr, RotatedSealedLinear(wq.to(w.dtype), mod.bias, ws, signs, fmt))
    for name, mod in list(model.named_modules()):
        if type(mod).__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            parent.register_module(attr, SealedExperts(mod, fmt, gs))
    return model
