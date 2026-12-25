import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import sealed_fp4_gemm, quant_e2m1_rne, mxfp4_group_scale


# Randomized orthogonal transforms reduce activation and weight outliers while
# leaving the unquantized GEMM unchanged. OLMoE's GEMM dimensions are powers of 2.
def _fwht(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    y = x.reshape(*x.shape[:-1], n)
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        y = y.reshape(*x.shape[:-1], n)
        h *= 2
    return y


def _best_scales(x: torch.Tensor, group_size: int = 32,
                 shifts=(-2, -1, 0, 1)) -> torch.Tensor:
    """Select the E8M0 power-of-two scale minimizing MSE in each MX group."""
    shape = x.shape
    xb = x.float().reshape(-1, group_size)
    s0 = mxfp4_group_scale(xb)
    best_s = s0
    best_err = None
    for shift in shifts:
        s = s0 * (2.0 ** shift)
        q = quant_e2m1_rne(xb / s) * s
        err = (q - xb).square().sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, s, best_s)
    return best_s.reshape(*shape[:-1], shape[-1] // group_size, 1)


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        if fmt != "mxfp4":
            raise ValueError("This optimized pipeline implements mxfp4")
        self.fmt = fmt
        n = orig.in_features
        g = torch.Generator(device="cpu")
        g.manual_seed(0x4D58465034 + orig.out_features * 131 + n)
        signs = torch.randint(0, 2, (n,), generator=g,
                              dtype=torch.int8).to(torch.float32) * 2 - 1
        self.register_buffer("rotation_signs", signs.to(orig.weight.device), persistent=False)
        self.rotation_norm = float(n) ** -0.5
        with torch.no_grad():
            w = orig.weight.float()
            w = _fwht(w * signs.to(w.device)) * self.rotation_norm
            self.w_scale = _best_scales(w)
            self.weight = nn.Parameter(w.to(orig.weight.dtype), requires_grad=False)
        self.bias = orig.bias

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = _fwht(x.float() * self.rotation_signs) * self.rotation_norm
        return y.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = self._rotate(x)
        x_scale = _best_scales(xr, shifts=(-1, 0, 1))
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt,
                               w_scale=self.w_scale, x_scale=x_scale)


class SealedMXFP4Experts(nn.Module):
    """Drop-in replacement for transformers' packed OlmoeExperts module."""
    def __init__(self, orig: nn.Module, fmt: str = "mxfp4"):
        super().__init__()
        self.num_experts = orig.num_experts
        self.act_fn = orig.act_fn
        self.fmt = fmt
        self.gate_up_proj = nn.Parameter(orig.gate_up_proj.detach().clone(), requires_grad=False)
        self.down_proj = nn.Parameter(orig.down_proj.detach().clone(), requires_grad=False)
        self.gate_up_scales = nn.ParameterList()
        self.down_scales = nn.ParameterList()
        self.gate_up_signs = []
        self.down_signs = []
        # Transform one expert at a time to keep temporary allocations bounded.
        for e in range(self.num_experts):
            for name, source, scale_list, sign_list in (
                ("gu", self.gate_up_proj[e], self.gate_up_scales, self.gate_up_signs),
                ("down", self.down_proj[e], self.down_scales, self.down_signs),
            ):
                n = source.shape[1]
                g = torch.Generator(device="cpu")
                g.manual_seed(0x4D58465034 + e * 10007 + n + (0 if name == "gu" else 17))
                signs = torch.randint(0, 2, (n,), generator=g,
                                      dtype=torch.int8).float() * 2 - 1
                signs = signs.to(source.device)
                sign_list.append(signs)
                with torch.no_grad():
                    w = _fwht(source.float() * signs) * (float(n) ** -0.5)
                    scale_list.append(nn.Parameter(_best_scales(w), requires_grad=False))
                    source.copy_(w.to(source.dtype))
        for e, signs in enumerate(self.gate_up_signs):
            self.register_buffer(f"gu_sign_{e}", signs, persistent=False)
        for e, signs in enumerate(self.down_signs):
            self.register_buffer(f"down_sign_{e}", signs, persistent=False)

    @staticmethod
    def _rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return (_fwht(x.float() * signs) * (x.shape[-1] ** -0.5)).to(dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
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
            current_state = hidden_states[token_idx]
            e = int(expert_idx)
            signs = getattr(self, f"gu_sign_{e}")
            x = self._rotate(current_state, signs)
            xs = _best_scales(x, shifts=(-1, 0, 1))
            gate, up = sealed_fp4_gemm(
                x, self.gate_up_proj[e], fmt=self.fmt,
                w_scale=self.gate_up_scales[e], x_scale=xs).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            signs = getattr(self, f"down_sign_{e}")
            x = self._rotate(current_hidden_states, signs)
            xs = _best_scales(x, shifts=(-1, 0, 1))
            current_hidden_states = sealed_fp4_gemm(
                x, self.down_proj[e], fmt=self.fmt,
                w_scale=self.down_scales[e], x_scale=xs)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx,
                                           current_hidden_states.to(final_hidden_states.dtype))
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
