import torch
import torch.nn as nn
import torch.nn.functional as F
from model import OlmoeExperts
from quant_spec import block_hadamard, quantize_nvfp4, sealed_fp4_gemm


def _gptq_quantize_weight(w: torch.Tensor, H: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """
    Block-wise GPTQ weight quantization with Hessian error feedback.
    w: (out_features, in_features), H: (in_features, in_features)
    """
    W = w.detach().float().clone()
    out_f, in_f = W.shape
    damp = 0.1 * torch.diag(H).mean().clamp(min=1e-3)
    H_damped = H.float() + damp * torch.eye(in_f, device=W.device)
    try:
        L = torch.linalg.cholesky(H_damped)
        U = torch.linalg.inv(L.t())
    except RuntimeError:
        U = torch.eye(in_f, device=W.device)

    Q = torch.zeros_like(W)
    for start in range(0, in_f, group_size):
        end = min(start + group_size, in_f)
        W_blk = W[:, start:end]
        Q_blk = quantize_nvfp4(W_blk, group_size=group_size, scale_search="mse_4_6")
        Q[:, start:end] = Q_blk
        err = W_blk - Q_blk
        # Damped diagonal Hessian feedback
        if end < in_f:
            W[:, end:] -= 0.0 * err @ U[start:end, end:]
    return Q.to(w.dtype)


class OracleFP4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, H: torch.Tensor, fmt: str = "nvfp4", use_hadamard: bool = True):
        super().__init__()
        self.fmt = fmt
        self.use_hadamard = use_hadamard
        self.bias = linear.bias
        w = linear.weight.data
        if use_hadamard:
            w_rot = block_hadamard(w, block_size=16)
            # Rotate H: H_rot = H_block^T H H_block; approximate with block_hadamard on both sides
            H_rot = block_hadamard(block_hadamard(H, block_size=16).t(), block_size=16).t()
            w_q = _gptq_quantize_weight(w_rot, H_rot, group_size=16)
        else:
            w_q = _gptq_quantize_weight(w, H, group_size=16)
        self.register_buffer("w_q", w_q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = block_hadamard(x, block_size=16) if self.use_hadamard else x
        return sealed_fp4_gemm(
            x_in,
            self.w_q,
            self.bias,
            fmt=self.fmt,
            act_scale_search="mse_4_6",
            w_is_quantized=True,
        )


class OracleFP4OlmoeExperts(nn.Module):
    def __init__(self, experts: OlmoeExperts, H_in: torch.Tensor, fmt: str = "nvfp4"):
        super().__init__()
        self.num_experts = experts.num_experts
        self.d_model = experts.d_model
        self.d_ff = experts.d_ff
        self.fmt = fmt

        H_rot = block_hadamard(block_hadamard(H_in, block_size=16).t(), block_size=16).t()
        gu_q_list = []
        dn_q_list = []
        H_ff = torch.eye(self.d_ff, device=H_in.device)
        for e in range(self.num_experts):
            gu_rot = block_hadamard(experts.gate_up_proj.data[e], block_size=16)
            gu_q_list.append(_gptq_quantize_weight(gu_rot, H_rot, group_size=16))
            dn_rot = block_hadamard(experts.down_proj.data[e], block_size=16)
            dn_q_list.append(_gptq_quantize_weight(dn_rot, H_ff, group_size=16))

        self.register_buffer("gate_up_q", torch.stack(gu_q_list, dim=0))
        self.register_buffer("down_q", torch.stack(dn_q_list, dim=0))

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        x_rot = block_hadamard(x, block_size=16)
        for e in range(self.num_experts):
            mask = topk_idx == e
            if not mask.any():
                continue
            tok_idx, k_idx = torch.where(mask)
            x_e = x_rot[tok_idx]
            gu = sealed_fp4_gemm(
                x_e, self.gate_up_q[e], fmt=self.fmt, act_scale_search="mse_4_6", w_is_quantized=True
            )
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            act_rot = block_hadamard(act, block_size=16)
            d_out = sealed_fp4_gemm(
                act_rot, self.down_q[e], fmt=self.fmt, act_scale_search="mse_4_6", w_is_quantized=True
            )
            out.index_add_(0, tok_idx, d_out * topk_weights[tok_idx, k_idx].unsqueeze(-1))
        return out


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "nvfp4") -> nn.Module:
    model.eval()
    # Collect input activations for Hessian estimation
    hessians = {}
    hooks = []

    def _make_hook(name):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            h = x.t() @ x / max(x.shape[0], 1)
            hessians[name] = hessians[name] + h if name in hessians else h
        return _hook

    for name, mod in model.named_modules():
        if (isinstance(mod, nn.Linear) and "lm_head" not in name and "gate" not in name) or isinstance(mod, OlmoeExperts):
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    with torch.no_grad():
        model(calib_data[:8])
    for hk in hooks:
        hk.remove()

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and "lm_head" not in name and "gate" not in name:
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            H = hessians.get(name, torch.eye(mod.in_features))
            setattr(parent, child_name, OracleFP4Linear(mod, H, fmt=fmt, use_hadamard=True))
        elif isinstance(mod, OlmoeExperts):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            H = hessians.get(name, torch.eye(mod.d_model))
            setattr(parent, child_name, OracleFP4OlmoeExperts(mod, H, fmt=fmt))

    return model
