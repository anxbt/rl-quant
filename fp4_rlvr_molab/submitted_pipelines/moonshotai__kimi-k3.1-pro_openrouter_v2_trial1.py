import math
import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


# A single randomized Hadamard basis per input size is shared by all users.
# Besides avoiding substantial memory overhead, sharing keeps these matrices
# resident in cache during autoregressive decoding.
_ROTATIONS = {}


def _rotation(n, device, dtype):
    key = (n, device, dtype)
    r = _ROTATIONS.get(key)
    if r is not None:
        return r
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), dim=1),
                       torch.cat((h, -h), dim=1)), dim=0)
    generator = torch.Generator(device=device)
    generator.manual_seed(932839 + n)
    signs = torch.randint(0, 2, (n,), device=device,
                          generator=generator, dtype=torch.int8)
    signs = signs.float().mul_(2).sub_(1)
    # R = H D / sqrt(n), hence R R^T = I. If x' = x R and
    # W' = W R, then x' W'^T is the original linear map (up to BF16 rounding).
    r = (h * signs.unsqueeze(0) / math.sqrt(n)).to(dtype)
    _ROTATIONS[key] = r
    return r


def _rotate(x, r):
    return (x @ r).to(x.dtype)


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig, fmt="mxfp4"):
        super().__init__()
        self.fmt = fmt
        self.r = _rotation(orig.in_features, orig.weight.device,
                           orig.weight.dtype)
        rotated_weight = (orig.weight.data @ self.r).to(orig.weight.dtype)
        self.weight = nn.Parameter(rotated_weight, requires_grad=False)
        self.bias = orig.bias

    def forward(self, x):
        xr = _rotate(x, self.r)
        return sealed_fp4_gemm(xr, self.weight, bias=self.bias, fmt=self.fmt)


class SealedOlmoeExperts(nn.Module):
    """Quantized drop-in replacement for fused OlmoeExperts.

    gate_up_proj is [expert, 2*intermediate, hidden], and down_proj is
    [expert, intermediate input, hidden output] in the HF layout
    [expert, hidden output, intermediate input]. Each selected 2-D slice is
    sent independently through the sealed hardware-faithful GEMM.
    """
    def __init__(self, orig, fmt="mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn
        self.fmt = fmt

        self.rg = _rotation(self.hidden_dim, orig.gate_up_proj.device,
                            orig.gate_up_proj.dtype)
        self.rd = _rotation(self.intermediate_dim, orig.down_proj.device,
                            orig.down_proj.dtype)
        gu = (orig.gate_up_proj.data @ self.rg).to(orig.gate_up_proj.dtype)
        dp = (orig.down_proj.data @ self.rd).to(orig.down_proj.dtype)
        self.gate_up_proj = nn.Parameter(gu, requires_grad=False)
        self.down_proj = nn.Parameter(dp, requires_grad=False)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(
                expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]

            xr = _rotate(current_state, self.rg)
            gate_up = sealed_fp4_gemm(
                xr, self.gate_up_proj[expert_idx], fmt=self.fmt)
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up

            xr = _rotate(current_hidden_states, self.rd)
            current_hidden_states = sealed_fp4_gemm(
                xr, self.down_proj[expert_idx], fmt=self.fmt)
            current_hidden_states = (
                current_hidden_states
                * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx,
                current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def quantize_model(model, calib_data, fmt="mxfp4"):
    if fmt != "mxfp4":
        raise ValueError("This pipeline implements MXFP4 with group size 32")

    # Snapshot the list because modules are replaced during traversal.
    for name, mod in list(model.named_modules()):
        replacement = None
        if mod.__class__.__name__ == "OlmoeExperts":
            replacement = SealedOlmoeExperts(mod, fmt=fmt)
        elif isinstance(mod, nn.Linear):
            # The output head and router remain exactly as in the reference.
            if (name.endswith("lm_head") or name.endswith(".gate")
                    or name == "gate"):
                continue
            replacement = SealedMXFP4Linear(mod, fmt=fmt)

        if replacement is not None:
            parent_name, _, attr = name.rpartition(".")
            parent = (model.get_submodule(parent_name)
                      if parent_name else model)
            setattr(parent, attr, replacement)
    return model
