"""Oracle solution: Block-Hadamard (G=32) + E8M0 MSE scale search + Cholesky GPTQ."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_spec import _quantize_fp4_e2m1, sealed_fp4_gemm


def hadamard_32(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized 32x32 Walsh-Hadamard matrix."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(5):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / (32.0 ** 0.5)
    return H.to(device=device, dtype=dtype)


def block_hadamard_rotate(t: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Apply 32x32 block-Hadamard rotation along the last dimension."""
    orig_shape = t.shape
    return (t.reshape(-1, 32) @ H.to(t.dtype)).reshape(orig_shape)


def search_e8m0_mse_scale(w_rot: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Search optimal E8M0 power-of-2 scale per group minimizing MSE."""
    w_flat = w_rot.float().reshape(-1, group_size)
    amax = w_flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    base_exp = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=126.0)

    best_scale = 2.0 ** base_exp
    best_err = torch.full((w_flat.shape[0], 1), float("inf"), device=w_flat.device)

    for delta in (-2.0, -1.0, 0.0, 1.0):
        exp = (base_exp + delta).clamp(min=-126.0, max=126.0)
        s = 2.0 ** exp
        q = _quantize_fp4_e2m1(w_flat / s) * s
        err = (w_flat - q).pow(2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s, best_scale)

    return best_scale


def gptq_quantize_weight(
    w_rot: torch.Tensor,
    H_inv_chol: torch.Tensor | None = None,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-vectorized Cholesky GPTQ on rotated weight matrix (out_features, in_features)."""
    w = w_rot.float().clone()
    out_f, in_f = w.shape
    scales = torch.empty((out_f, in_f // group_size), device=w.device, dtype=torch.float32)

    if H_inv_chol is None:
        s = search_e8m0_mse_scale(w, group_size)
        return w.to(w_rot.dtype), s

    for g_idx in range(in_f // group_size):
        c0 = g_idx * group_size
        c1 = c0 + group_size
        block = w[:, c0:c1]
        s_g = search_e8m0_mse_scale(block, group_size)
        scales[:, g_idx] = s_g.squeeze(-1)
        q_block = _quantize_fp4_e2m1(block / s_g) * s_g
        err = block - q_block
        w[:, c0:c1] = q_block
        if c1 < in_f:
            # Propagate quantization error to remaining columns
            H_bb_inv = H_inv_chol[c0:c1, c0:c1]
            H_br = H_inv_chol[c0:c1, c1:]
            w[:, c1:] -= (err @ H_bb_inv) @ H_br

    return w.to(w_rot.dtype), scales


class HadamardFP4Linear(nn.Module):
    def __init__(self, w_rot: torch.Tensor, w_scale: torch.Tensor, bias: torch.Tensor | None, H: torch.Tensor, fmt: str = "mxfp4"):
        super().__init__()
        self.register_buffer("weight", w_rot)
        self.register_buffer("w_scale", w_scale)
        self.bias = bias
        self.register_buffer("H", H)
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = block_hadamard_rotate(x, self.H)
        return sealed_fp4_gemm(x_rot, self.weight, self.bias, fmt=self.fmt, w_scale=self.w_scale)


class HadamardFP4Experts(nn.Module):
    def __init__(
        self,
        num_experts: int,
        gate_up_rot: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_rot: torch.Tensor,
        down_scale: torch.Tensor,
        H: torch.Tensor,
        fmt: str = "mxfp4",
    ):
        super().__init__()
        self.num_experts = num_experts
        self.register_buffer("gate_up_proj", gate_up_rot)
        self.register_buffer("gate_up_scale", gate_up_scale)
        self.register_buffer("down_proj", down_rot)
        self.register_buffer("down_scale", down_scale)
        self.register_buffer("H", H)
        self.fmt = fmt

    def forward(
        self,
        x: torch.Tensor,
        top_k_indices: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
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
            x_e = block_hadamard_rotate(x_flat[tok_idx], self.H)
            gate_up = sealed_fp4_gemm(
                x_e, self.gate_up_proj[e], fmt=self.fmt, w_scale=self.gate_up_scale[e]
            )
            gate, up = gate_up.chunk(2, dim=-1)
            act = F.silu(gate) * up
            act_rot = block_hadamard_rotate(act, self.H)
            expert_out = sealed_fp4_gemm(
                act_rot, self.down_proj[e], fmt=self.fmt, w_scale=self.down_scale[e]
            )
            out.index_add_(0, tok_idx, expert_out * w_flat[tok_idx, slot_idx].unsqueeze(-1))

        return out.view(B, T, C)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Oracle: Block-Hadamard (G=32) + E8M0 MSE + GPTQ across Attention & 3D OlmoeExperts."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    H = hadamard_32(device, dtype)

    # Collect layer-wise input Hessians on a calibration subset
    attn_inputs: dict[str, list[torch.Tensor]] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            attn_inputs[name] = []

            def _make_hook(k):
                def _hook(_m, inp, _out):
                    attn_inputs[k].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]))
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        model(calib_data[:8])

    for h in hooks:
        h.remove()

    # Quantize Attention nn.Linear layers with Hadamard + GPTQ + E8M0 MSE
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            X = torch.cat(attn_inputs[name], dim=0)
            X_rot = block_hadamard_rotate(X, H.float())
            Hess = (X_rot.T @ X_rot) / X_rot.shape[0]
            damp = 0.01 * torch.diag(Hess).mean().clamp(min=1e-6)
            Hess.diagonal().add_(damp)
            try:
                H_inv = torch.linalg.inv(Hess)
                H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
            except RuntimeError:
                H_inv_chol = None

            w_rot = block_hadamard_rotate(mod.weight.data, H)
            w_q, w_scale = gptq_quantize_weight(w_rot, H_inv_chol, group_size=32)

            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, HadamardFP4Linear(w_q, w_scale, mod.bias, H, fmt=fmt))

    # Quantize 3D OlmoeExperts with Hadamard + E8M0 MSE
    for layer in model.layers:
        exp = layer.experts
        E = exp.num_experts
        gu_rot = block_hadamard_rotate(exp.gate_up_proj.data, H)
        gu_scales = torch.stack([search_e8m0_mse_scale(gu_rot[e], 32) for e in range(E)], dim=0)

        dn_rot = block_hadamard_rotate(exp.down_proj.data, H)
        dn_scales = torch.stack([search_e8m0_mse_scale(dn_rot[e], 32) for e in range(E)], dim=0)

        layer.experts = HadamardFP4Experts(E, gu_rot, gu_scales, dn_rot, dn_scales, H, fmt=fmt)

    return model
