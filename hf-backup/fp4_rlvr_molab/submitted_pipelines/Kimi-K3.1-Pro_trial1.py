import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm

_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def _base_scale(x):
    # x: (..., blocks, 32)
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 126))

def _quant(x, s):
    levels = x.new_tensor(_LEVELS)
    z = (x / s).abs().clamp(max=6.0)
    q = levels[torch.argmin((z.unsqueeze(-1)-levels).abs(), dim=-1)]
    return torch.sign(x) * q * s

def _best_scale(x, shifts=(-1, 0)):
    x = x.float()
    s0 = _base_scale(x)
    best_s = s0
    best_e = None
    for k in shifts:
        s = s0 * (2.0 ** k)
        e = ((_quant(x, s) - x) ** 2).sum(dim=-1, keepdim=True)
        if best_e is None:
            best_s, best_e = s, e
        else:
            take = e < best_e
            best_s = torch.where(take, s, best_s)
            best_e = torch.where(take, e, best_e)
    return best_s

class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt
        with torch.no_grad():
            w = orig.weight.float()
            self.register_buffer("w_scale", _best_scale(w.view(w.shape[0], -1, 32)).squeeze(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig: nn.Module, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.gate_up_proj = orig.gate_up_proj
        self.down_proj = orig.down_proj
        self.act_fn = orig.act_fn
        self.fmt = fmt
        with torch.no_grad():
            w = orig.gate_up_proj
            self.register_buffer("gu_scale", _best_scale(w.view(*w.shape[:-1], -1, 32)).squeeze(-1))
            w = orig.down_proj
            self.register_buffer("down_scale", _best_scale(w.view(*w.shape[:-1], -1, 32)).squeeze(-1))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = sealed_fp4_gemm(current_state, self.gate_up_proj[expert_idx], fmt=self.fmt,
                                      w_scale=self.gu_scale[expert_idx])
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = sealed_fp4_gemm(current_hidden_states, self.down_proj[expert_idx], fmt=self.fmt,
                                                    w_scale=self.down_scale[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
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
    return model
