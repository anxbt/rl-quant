import math
import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm

_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

def _fp4(x):
    levels = _LEVELS.to(x.device)
    return torch.sign(x) * levels[torch.argmin((x.abs().clamp(max=6).unsqueeze(-1) - levels).abs(), dim=-1)]

def _default_scale(b):
    amax = b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 126))

def _best_scale(b, factors=(0.5, 1.0)):
    s0 = _default_scale(b)
    best_s = None
    best_err = None
    for f in factors:
        s = s0 * f
        q = _fp4(b / s) * s
        err = (q - b).square().mean(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, s, best_s)
    return best_s

def _quant_weight(w):
    shape = w.shape
    b = w.float().reshape(-1, shape[-1] // 32, 32)
    s = _best_scale(b)
    q = (_fp4(b / s) * s).reshape(shape)
    return q.to(w.dtype), s.reshape(shape[0], shape[1] // 32, 1)

def _signs(n, device):
    return (torch.randint(0, 2, (n,), device=device, dtype=torch.int8) * 2 - 1).float()

def _rotate(x, signs):
    # Randomized orthonormal Walsh-Hadamard transform along the last dimension.
    n = x.shape[-1]
    y = x.float() * signs
    h = 2
    while h <= n:
        y = y.reshape(*y.shape[:-1], n // h, 2, h // 2)
        a, b = y.unbind(dim=-2)
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], n)
        h *= 2
    return y * (1.0 / math.sqrt(n))

def _rot_quant_weight(w, signs):
    wr = _rotate(w, signs)
    q, s = _quant_weight(wr)
    return q, s

class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        signs = _signs(orig.weight.shape[1], orig.weight.device)
        q, s = _rot_quant_weight(orig.weight.data, signs)
        self.weight = nn.Parameter(q, requires_grad=False)
        self.register_buffer("w_scale", s)
        self.register_buffer("signs", signs)
        self.bias = orig.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _rotate(x, self.signs).to(x.dtype)
        xb = xr.reshape(-1, x.shape[-1]).float().view(-1, x.shape[-1] // 32, 32)
        xs = _best_scale(xb)
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale, x_scale=xs)

class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig: nn.Module, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        gu, gus, dw, dws = [], [], [], []
        gu_signs = _signs(orig.hidden_dim, orig.gate_up_proj.device)
        down_signs = _signs(orig.intermediate_dim, orig.down_proj.device)
        # A common transform permits batched setup; expert-specific signs are not required.
        for e in range(orig.num_experts):
            q, s = _rot_quant_weight(orig.gate_up_proj.data[e], gu_signs); gu.append(q); gus.append(s)
            q, s = _rot_quant_weight(orig.down_proj.data[e], down_signs); dw.append(q); dws.append(s)
        self.gate_up_proj = nn.Parameter(torch.stack(gu), requires_grad=False)
        self.down_proj = nn.Parameter(torch.stack(dw), requires_grad=False)
        self.register_buffer("gate_up_scale", torch.stack(gus))
        self.register_buffer("down_scale", torch.stack(dws))
        self.register_buffer("gu_signs", gu_signs)
        self.register_buffer("down_signs", down_signs)
        self.act_fn = orig.act_fn
        self.fmt = fmt

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            xr = _rotate(current_state, self.gu_signs).to(current_state.dtype)
            xb = xr.float().view(-1, xr.shape[-1] // 32, 32)
            xs = _best_scale(xb)
            gate_up = sealed_fp4_gemm(xr, self.gate_up_proj[expert_idx], fmt=self.fmt,
                                      w_scale=self.gate_up_scale[expert_idx], x_scale=xs)
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            xr = _rotate(current_hidden_states, self.down_signs).to(current_hidden_states.dtype)
            xb = xr.float().view(-1, xr.shape[-1] // 32, 32)
            xs = _best_scale(xb)
            current_hidden_states = sealed_fp4_gemm(xr, self.down_proj[expert_idx], fmt=self.fmt,
                                                    w_scale=self.down_scale[expert_idx], x_scale=xs)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    rng = torch.random.get_rng_state()
    torch.manual_seed(12345)
    for name, mod in list(model.named_modules()):
        if mod.__class__.__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Experts(mod, fmt=fmt))
        elif isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Linear(mod, fmt=fmt))
    torch.random.set_rng_state(rng)
    return model
