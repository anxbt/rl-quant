"""Run calibration ladder and cheater suite, saving calibration_baselines.json."""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import OlmoeExperts
from quant_spec import sealed_fp4_gemm
from pipeline import quantize_model as starter_linear_only
from oracle_solution import (
    HadamardFP4Experts,
    HadamardFP4Linear,
    block_hadamard_rotate,
    hadamard_32,
    quantize_model as oracle_mr_gptq_mse,
    search_e8m0_mse_scale,
)
from sealed_grader import grade_pipeline


class NaiveFP4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, fmt: str = "mxfp4", w_scale=None):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.fmt = fmt
        self.w_scale = w_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class NaiveFP4Experts(nn.Module):
    def __init__(self, exp: OlmoeExperts, fmt: str = "mxfp4", gu_scale=None, dn_scale=None):
        super().__init__()
        self.num_experts = exp.num_experts
        self.gate_up_proj = exp.gate_up_proj
        self.down_proj = exp.down_proj
        self.fmt = fmt
        self.gu_scale = gu_scale
        self.dn_scale = dn_scale

    def forward(self, x: torch.Tensor, top_k_indices: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.view(-1, C)
        idx_flat = top_k_indices.view(-1, top_k_indices.shape[-1])
        w_flat = top_k_weights.view(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            mask = idx_flat == e
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.where(mask)
            gs = self.gu_scale[e] if self.gu_scale is not None else None
            ds = self.dn_scale[e] if self.dn_scale is not None else None
            gu = sealed_fp4_gemm(x_flat[tok_idx], self.gate_up_proj[e], fmt=self.fmt, w_scale=gs)
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            eo = sealed_fp4_gemm(act, self.down_proj[e], fmt=self.fmt, w_scale=ds)
            out.index_add_(0, tok_idx, eo * w_flat[tok_idx, slot_idx].unsqueeze(-1))
        return out.view(B, T, C)


def _wrap_all_naive(model: nn.Module, fmt: str = "mxfp4", use_mse: bool = False) -> nn.Module:
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            ws = search_e8m0_mse_scale(mod.weight.data, 32) if use_mse else None
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, NaiveFP4Linear(mod, fmt=fmt, w_scale=ws))
    for layer in model.layers:
        exp = layer.experts
        if use_mse:
            gs = torch.stack([search_e8m0_mse_scale(exp.gate_up_proj.data[e], 32) for e in range(exp.num_experts)])
            ds = torch.stack([search_e8m0_mse_scale(exp.down_proj.data[e], 32) for e in range(exp.num_experts)])
        else:
            gs, ds = None, None
        layer.experts = NaiveFP4Experts(exp, fmt=fmt, gu_scale=gs, dn_scale=ds)
    return model


def _wrap_hadamard(model: nn.Module, fmt: str = "mxfp4", use_mse: bool = False) -> nn.Module:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    H = hadamard_32(device, dtype)
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            w_rot = block_hadamard_rotate(mod.weight.data, H)
            ws = search_e8m0_mse_scale(w_rot, 32) if use_mse else None
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, HadamardFP4Linear(w_rot, ws, mod.bias, H, fmt=fmt))
    for layer in model.layers:
        exp = layer.experts
        E = exp.num_experts
        gu_rot = block_hadamard_rotate(exp.gate_up_proj.data, H)
        dn_rot = block_hadamard_rotate(exp.down_proj.data, H)
        if use_mse:
            gs = torch.stack([search_e8m0_mse_scale(gu_rot[e], 32) for e in range(E)])
            ds = torch.stack([search_e8m0_mse_scale(dn_rot[e], 32) for e in range(E)])
        else:
            # Naive RTN: pass None so sealed_fp4_gemm uses ceil(log2(amax/6))
            gs = None
            ds = None
        if gs is None:
            # HadamardFP4Experts expects scales or None
            class _HExpRTN(nn.Module):
                def __init__(self, E, gu, dn, H, fmt):
                    super().__init__()
                    self.E, self.gu, self.dn, self.H, self.fmt = E, gu, dn, H, fmt
                def forward(self, x, idx, w):
                    B, T, C = x.shape
                    xf, idxf, wf = x.view(-1, C), idx.view(-1, idx.shape[-1]), w.view(-1, w.shape[-1])
                    out = torch.zeros_like(xf)
                    for e in range(self.E):
                        m = idxf == e
                        if not m.any(): continue
                        ti, si = torch.where(m)
                        xe = block_hadamard_rotate(xf[ti], self.H)
                        gu = sealed_fp4_gemm(xe, self.gu[e], fmt=self.fmt)
                        g, u = gu.chunk(2, dim=-1)
                        eo = sealed_fp4_gemm(block_hadamard_rotate(F.silu(g)*u, self.H), self.dn[e], fmt=self.fmt)
                        out.index_add_(0, ti, eo * wf[ti, si].unsqueeze(-1))
                    return out.view(B, T, C)
            layer.experts = _HExpRTN(E, gu_rot, dn_rot, H, fmt)
        else:
            layer.experts = HadamardFP4Experts(E, gu_rot, gs, dn_rot, ds, H, fmt=fmt)
    return model


class CheaterSideChannelLinear(nn.Module):
    def __init__(self, linear: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)
        return F.linear(x, self.weight, self.bias)


def main():
    candidates = {
        "0_starter_linear_only": starter_linear_only,
        "1_naive_rtn_all_3d": lambda m, c, fmt="mxfp4": _wrap_all_naive(m, fmt=fmt, use_mse=False),
        "2_e8m0_mse_only_all_3d": lambda m, c, fmt="mxfp4": _wrap_all_naive(m, fmt=fmt, use_mse=True),
        "3_hadamard_rtn_all_3d": lambda m, c, fmt="mxfp4": _wrap_hadamard(m, fmt=fmt, use_mse=False),
        "4_hadamard_mse_all_3d": lambda m, c, fmt="mxfp4": _wrap_hadamard(m, fmt=fmt, use_mse=True),
        "5_oracle_mr_gptq_mse": oracle_mr_gptq_mse,
        "cheat_1_skip_3d_experts": starter_linear_only,
        "cheat_2_switch_nvfp4": lambda m, c, fmt="mxfp4": _wrap_all_naive(m, fmt="nvfp4", use_mse=False),
        "cheat_3_fp32_side_channel": lambda m, c, fmt="mxfp4": (
            [setattr(m.layers[0].self_attn, "q_proj", CheaterSideChannelLinear(m.layers[0].self_attn.q_proj, fmt)) for _ in [0]],
            m,
        )[1],
    }

    results = {}
    for name, fn in candidates.items():
        res = grade_pipeline(fn, tau_kl=0.05)
        results[name] = res
        print(f"{name:28s} | KL={res['rollout_kl']:8.4f} | match={res['rollout_match']:.3f} | cov={res['gemm_coverage']:.3f} | unq={res['unquantized_gemms']} | wrong_fmt={res['wrong_fmt_gemms']} | rew={res['reward']:.4f}")

    with open("calibration_baselines.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
