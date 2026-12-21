import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


def _nearest_scale(x):
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.pow(2.0, torch.round(torch.log2(amax / 6.0)).clamp(-126, 126))


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt
        with torch.no_grad():
            w = self.weight.float()
            self.w_scale = _nearest_scale(w.view(w.shape[0], -1, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig: nn.Module, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.gate_up_proj = orig.gate_up_proj
        self.down_proj = orig.down_proj
        self.act_fn = orig.act_fn
        self.fmt = fmt
        with torch.no_grad():
            self.gate_up_scale = _nearest_scale(self.gate_up_proj.float().view(self.num_experts, -1, self.gate_up_proj.shape[-1] // 32, 32))
            self.down_scale = _nearest_scale(self.down_proj.float().view(self.num_experts, -1, self.down_proj.shape[-1] // 32, 32))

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
                                      w_scale=self.gate_up_scale[expert_idx])
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = sealed_fp4_gemm(current_hidden_states, self.down_proj[expert_idx], fmt=self.fmt,
                                                    w_scale=self.down_scale[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Linear(mod, fmt=fmt))
        elif mod.__class__.__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Experts(mod, fmt=fmt))
    return model
