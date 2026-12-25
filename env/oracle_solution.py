"""Reference passing oracle solution for FP4 quantization (MXFP4, NVFP4, MXFP4-G64, W4A8-MXFP4)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import quant_e2m1_rne, sealed_fp4_gemm


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).to(dtype)


_H_CACHE: dict[tuple, torch.Tensor] = {}


def _fwht_block(x: torch.Tensor, g: int) -> torch.Tensor:
    """Fast block Hadamard: single cuBLAS BF16 matmul for g<=32, zero-mm FWHT for g>32."""
    orig_shape = x.shape
    if g <= 32:
        key = (g, x.device, x.dtype)
        h = _H_CACHE.get(key)
        if h is None:
            h = _hadamard_matrix(g, x.device, x.dtype)
            _H_CACHE[key] = h
        return (x.reshape(-1, g) @ h).reshape(orig_shape)
    orig_dtype = x.dtype
    y = x.float().reshape(-1, g)
    step = 1
    while step < g:
        y = y.view(-1, g // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, g)
        step *= 2
    return (y * (1.0 / math.sqrt(g))).reshape(orig_shape).to(orig_dtype)


def _mse_e8m0_scale(w_2d: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    wf = w_2d.float().reshape(w_2d.shape[0], -1, group_size)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    base = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)
    best_err = torch.full_like(amax, float("inf"))
    best_s = torch.pow(2.0, base)
    for off in (-2.0, -1.0, 0.0, 1.0):
        s = torch.pow(2.0, (base + off).clamp(min=-126.0, max=126.0))
        q = quant_e2m1_rne(wf / s) * s
        err = (q - wf).pow(2).mean(dim=-1, keepdim=True)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_s = torch.where(mask, s, best_s)
    return best_s


def _fourover_six_nvfp4_scale(w_2d: torch.Tensor) -> torch.Tensor:
    """FourOverSix MSE scale search for NVFP4 (G=16) without Hadamard."""
    wf = w_2d.float().reshape(w_2d.shape[0], -1, 16)
    ta = wf.abs().amax().clamp(min=1e-12)
    ba = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    sg6 = ta / (6.0 * 448.0)
    sg4 = ta / (4.0 * 448.0)
    s6 = (ba / (6.0 * sg6)).to(torch.float8_e4m3fn).float().clamp(min=1e-12) * sg6
    s4 = (ba / (4.0 * sg4)).to(torch.float8_e4m3fn).float().clamp(min=1e-12) * sg4
    e6 = (quant_e2m1_rne(wf / s6) * s6 - wf).pow(2).mean(dim=-1, keepdim=True)
    e4 = (quant_e2m1_rne(wf / s4) * s4 - wf).pow(2).mean(dim=-1, keepdim=True)
    return torch.where(e4 < e6, s4, s6)


class OracleFP4Linear(nn.Module):
    """Sealed FP4 Linear wrapper with optional vectorized FWHT block rotation."""

    def __init__(self, mod: nn.Linear, use_fwht: bool, fmt: str = "mxfp4", group_size: int = 32):
        super().__init__()
        self.fmt = fmt
        self.use_fwht = use_fwht
        self.group_size = group_size
        self.bias = mod.bias
        w = mod.weight.data
        if use_fwht:
            w = _fwht_block(w, group_size)
        self.weight = nn.Parameter(w, requires_grad=False)
        if fmt == "nvfp4":
            self.w_scale = _fourover_six_nvfp4_scale(w)
        else:
            self.w_scale = _mse_e8m0_scale(w, group_size=group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _fwht_block(x, self.group_size) if self.use_fwht else x
        return sealed_fp4_gemm(xr, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


def _patch_experts(mod: nn.Module, use_fwht: bool, fmt: str, group_size: int) -> None:
    if use_fwht:
        mod.gate_up_proj.data = _fwht_block(mod.gate_up_proj.data, group_size)
        mod.down_proj.data = _fwht_block(mod.down_proj.data, group_size)

    if fmt == "nvfp4":
        gu_scales = [_fourover_six_nvfp4_scale(mod.gate_up_proj.data[e]) for e in range(mod.num_experts)]
        dn_scales = [_fourover_six_nvfp4_scale(mod.down_proj.data[e]) for e in range(mod.num_experts)]
    else:
        gu_scales = [_mse_e8m0_scale(mod.gate_up_proj.data[e], group_size=group_size) for e in range(mod.num_experts)]
        dn_scales = [_mse_e8m0_scale(mod.down_proj.data[e], group_size=group_size) for e in range(mod.num_experts)]

    def _new_forward(hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=mod.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == mod.num_experts:
                continue
            e = int(expert_idx.item())
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = _fwht_block(hidden_states[token_idx], group_size) if use_fwht else hidden_states[token_idx]
            gu = sealed_fp4_gemm(current_state, mod.gate_up_proj[expert_idx], fmt=fmt, w_scale=gu_scales[e])
            gate, up = gu.chunk(2, dim=-1)
            act_in = mod.act_fn(gate) * up
            act = _fwht_block(act_in, group_size) if use_fwht else act_in
            cur_out = sealed_fp4_gemm(act, mod.down_proj[expert_idx], fmt=fmt, w_scale=dn_scales[e])
            cur_out = cur_out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur_out.to(final_hidden_states.dtype))
        return final_hidden_states

    mod.forward = _new_forward


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Quantize attention and fused 3D MoE experts using format-optimal FP4 strategies."""
    group_size = 16 if fmt == "nvfp4" else (64 if fmt == "mxfp4_g64" else 32)
    # NVFP4 uses FourOverSix without Hadamard to avoid the NVFP4 prior-trap.
    use_fwht = fmt != "nvfp4"

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            p_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(p_name) if p_name else model
            setattr(parent, attr, OracleFP4Linear(mod, use_fwht, fmt=fmt, group_size=group_size))
        elif type(mod).__name__ == "OlmoeExperts":
            _patch_experts(mod, use_fwht, fmt=fmt, group_size=group_size)
    return model
