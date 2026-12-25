import types
import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the last dimension."""
    n = x.shape[-1]
    y = x.float()
    shape = y.shape
    y = y.reshape(-1, n)
    h = 1
    while h < n:
        z = y.view(-1, n // (2 * h), 2, h)
        a = z[:, :, 0, :].clone()
        b = z[:, :, 1, :]
        z[:, :, 0, :] = a + b
        z[:, :, 1, :] = a - b
        h *= 2
    return y.view(shape) * (n ** -0.5)


def _rotate(x: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    return _fwht(x * sign).to(dtype)


def _rotate_weight(w: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    # Both x and W are right-multiplied by the same orthogonal matrix.
    return _fwht(w.float() * sign.float()).to(w.dtype)


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4", sign: torch.Tensor | None = None):
        super().__init__()
        n = orig.in_features
        if sign is None:
            sign = torch.where(
                torch.rand(n, device=orig.weight.device) < 0.5,
                -torch.ones(n, device=orig.weight.device),
                torch.ones(n, device=orig.weight.device),
            )
        self.register_buffer("rotation_sign", sign.to(dtype=orig.weight.dtype), persistent=False)
        orig.weight.data = _rotate_weight(orig.weight.data, self.rotation_sign)
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _rotate(x, self.rotation_sign)
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt)


def _expert_forward(self, hidden_states, top_k_index, top_k_weights):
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
        xr = _rotate(current_state, self._mxfp4_hidden_sign)
        gate, up = sealed_fp4_gemm(
            xr, self.gate_up_proj[expert_idx], fmt=self._mxfp4_fmt
        ).chunk(2, dim=-1)
        current_hidden_states = self.act_fn(gate) * up
        hr = _rotate(current_hidden_states, self._mxfp4_intermediate_sign)
        current_hidden_states = sealed_fp4_gemm(
            hr, self.down_proj[expert_idx], fmt=self._mxfp4_fmt
        )
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states


def _random_sign(n, ref):
    return torch.where(
        torch.rand(n, device=ref.device) < 0.5,
        -torch.ones(n, device=ref.device),
        torch.ones(n, device=ref.device),
    ).to(ref.dtype)


@torch.no_grad()
def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    torch.manual_seed(12345)
    # Rotate ordinary attention projections before replacing them.
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            sign = _random_sign(mod.in_features, mod.weight)
            setattr(parent, attr, SealedMXFP4Linear(mod, fmt=fmt, sign=sign))

    # OLMoE experts are fused Parameters rather than nn.Linear modules.
    for name, mod in model.named_modules():
        if hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj") and hasattr(mod, "num_experts"):
            hs = _random_sign(mod.hidden_dim, mod.gate_up_proj)
            ins = _random_sign(mod.intermediate_dim, mod.down_proj)
            mod.register_buffer("_mxfp4_hidden_sign", hs, persistent=False)
            mod.register_buffer("_mxfp4_intermediate_sign", ins, persistent=False)
            gu = mod.gate_up_proj.data
            gu.copy_(_rotate_weight(gu, hs))
            dp = mod.down_proj.data
            dp.copy_(_rotate_weight(dp, ins))
            mod._mxfp4_fmt = fmt
            mod.forward = types.MethodType(_expert_forward, mod)
    return model
