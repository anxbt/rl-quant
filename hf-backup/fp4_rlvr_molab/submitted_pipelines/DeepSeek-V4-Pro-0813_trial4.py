
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import sealed_fp4_gemm


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)


class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.gate_up_proj = orig.gate_up_proj
        self.down_proj = orig.down_proj
        self.act_fn = orig.act_fn
        self.fmt = fmt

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
            gate_up = sealed_fp4_gemm(current_state, self.gate_up_proj[expert_idx], fmt=self.fmt)
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = sealed_fp4_gemm(current_hidden_states, self.down_proj[expert_idx], fmt=self.fmt)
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
        elif type(mod).__name__ == "OlmoeExperts":
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Experts(mod, fmt=fmt))
    return model
