"""Hardware-faithful MXFP4 (G=32, FP4 E2M1 + E8M0 block scales) for OLMoE.

Approach
--------
1. Full coverage: every attention projection (q/k/v/o) and every MoE expert
   GEMM (gate/up/down — whether stored as fused 3D parameters, as 2D
   parameters, or as per-expert nn.Linear modules) is routed through
   ``quant_spec.sealed_fp4_gemm``.  ``lm_head`` and the router ``.gate``
   Linear layers are left in high precision.
2. Incoherence (QuaRot-style) processing: a randomized block-Hadamard rotation
   R (exactly orthogonal, implemented as a cheap Walsh-Hadamard transform)
   is applied to both the weights (offline: W' = W R) and the activations
   (online: x' = R^T x) of every quantized GEMM.  This removes channel
   outliers, so the per-group E8M0 block scaling sees well-conditioned,
   near-Gaussian data, which greatly reduces FP4 E2M1 error.  In exact
   arithmetic the network function is unchanged.
3. MSE-optimal E8M0 scales: for each block, a few power-of-two scales around
   the absmax scale are searched and the one minimizing the block's squared
   quantization error is kept — applied to weights (static) and to
   activations (dynamic).  All scales are exact powers of two, so the sealed
   GEMM's E8M0 snapping is a no-op and the stored quantized weights are
   exactly reproducible (idempotent) inside the sealed GEMM.
"""

import zlib
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_spec import sealed_fp4_gemm, quant_e2m1_rne

_SCALE_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def _group_for(fmt: str) -> int:
    if fmt == "nvfp4":
        return 16
    if fmt == "mxfp4_g64":
        return 64
    return 32


# ----------------------------------------------------------------------------
# Randomized (block-)Hadamard rotation utilities
# ----------------------------------------------------------------------------
def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard transform along the last dim (power of two)."""
    n = x.shape[-1]
    h = 1
    while h < n:
        x = x.reshape(*x.shape[:-1], n // (2 * h), 2 * h)
        a = x[..., :h]
        b = x[..., h:]
        x = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return x


def _hadamard_block(dim: int) -> int:
    """Largest power-of-two block that tiles `dim` (full Hadamard if pow2)."""
    b = 1
    while (2 * b) <= dim and dim % (2 * b) == 0:
        b *= 2
    return b


def _make_signs(dim: int, name: str, device) -> torch.Tensor:
    seed = zlib.crc32(name.encode("utf-8")) % (2**31)
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int64) * 2 - 1
    return s.to(device=device, dtype=torch.float32)


def _rotate_act(x: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """x' = R^T x  with R = D_s H_block / sqrt(block)  (H symmetric)."""
    xf = x.float() * signs
    nb = xf.shape[-1] // block
    out = _fwht(xf.reshape(*xf.shape[:-1], nb, block)) / (block ** 0.5)
    return out.reshape(*xf.shape).to(x.dtype)


def _rotate_weight(w: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """W' = W R  (columns of W rotated exactly like the activations)."""
    wf = w.float() * signs.unsqueeze(0)
    nb = wf.shape[1] // block
    out = _fwht(wf.reshape(wf.shape[0], nb, block)) / (block ** 0.5)
    return out.reshape(wf.shape)


# ----------------------------------------------------------------------------
# MSE-optimal power-of-two block scales
# ----------------------------------------------------------------------------
def _mse_scales(xb: torch.Tensor) -> torch.Tensor:
    """xb: (..., n_blocks, group) -> per-block power-of-2 scales (..., nb, 1)."""
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    e0 = torch.ceil(torch.log2(amax / 6.0))
    best_err = None
    best_e = None
    for k in _SCALE_OFFSETS:
        e = (e0 + k).clamp(-126.0, 126.0)
        s = torch.pow(2.0, e)
        q = quant_e2m1_rne(xb / s) * s
        err = (q - xb).pow(2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_e = err, e
        else:
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_e = torch.where(upd, e, best_e)
    return torch.pow(2.0, best_e)


def _quantize_weight(w_rot: torch.Tensor, group: int):
    """Return (dequantized FP4 weight, per-block power-of-2 scale)."""
    out_dim, in_dim = w_rot.shape
    nb = in_dim // group
    wb = w_rot.reshape(out_dim, nb, group)
    s = _mse_scales(wb)
    wq = (quant_e2m1_rne(wb / s) * s).reshape(out_dim, in_dim)
    return wq, s


def _act_scales(x_rot: torch.Tensor, group: int) -> torch.Tensor:
    """Dynamic MSE-optimal block scales for a rotated activation tensor."""
    n = x_rot.shape[-1]
    xb = x_rot.reshape(-1, n // group, group).float()
    return _mse_scales(xb)


# ----------------------------------------------------------------------------
# Quantized module wrappers
# ----------------------------------------------------------------------------
class SealedMXFP4Linear(nn.Module):
    """Rotated MXFP4 replacement for a plain nn.Linear."""

    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4", name: str = ""):
        super().__init__()
        self.fmt = fmt
        self.group = _group_for(fmt)
        weight = orig.weight
        dim = weight.shape[1]
        block = _hadamard_block(dim)
        signs = _make_signs(dim, name, weight.device)
        wq, w_scale = _quantize_weight(_rotate_weight(weight, signs, block), self.group)
        self.block = block
        self.weight = nn.Parameter(wq.to(weight.dtype), requires_grad=False)
        self.register_buffer("w_scale", w_scale)
        self.register_buffer("signs", signs)
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _rotate_act(x, self.signs, self.block)
        return sealed_fp4_gemm(
            xr, self.weight, self.bias, fmt=self.fmt,
            w_scale=self.w_scale, x_scale=_act_scales(xr, self.group),
        )


class SealedMXFP4ExpertMLP(nn.Module):
    """MXFP4 replacement for a single-expert MLP holding three 2D parameters."""

    def __init__(self, orig: nn.Module, fmt: str = "mxfp4", name: str = ""):
        super().__init__()
        self.fmt = fmt
        self.group = _group_for(fmt)
        self.act_fn = getattr(orig, "act_fn", None)
        if self.act_fn is None:
            self.act_fn = F.silu
        gate, up, down = _expert_mlp_params(orig)
        gp, up_p, dp = getattr(orig, gate), getattr(orig, up), getattr(orig, down)
        inter, hidden = gp.shape[0], gp.shape[1]
        self.block_in = _hadamard_block(hidden)
        self.block_mid = _hadamard_block(inter)
        s_in = _make_signs(hidden, name + ".in", gp.device)
        s_mid = _make_signs(inter, name + ".mid", gp.device)
        self.register_buffer("signs_in", s_in)
        self.register_buffer("signs_mid", s_mid)
        w_g, sc_g = _quantize_weight(_rotate_weight(gp, s_in, self.block_in), self.group)
        w_u, sc_u = _quantize_weight(_rotate_weight(up_p, s_in, self.block_in), self.group)
        w_d, sc_d = _quantize_weight(_rotate_weight(dp, s_mid, self.block_mid), self.group)
        self.gate_w = nn.Parameter(w_g.to(gp.dtype), requires_grad=False)
        self.up_w = nn.Parameter(w_u.to(gp.dtype), requires_grad=False)
        self.down_w = nn.Parameter(w_d.to(dp.dtype), requires_grad=False)
        self.register_buffer("gate_scale", sc_g)
        self.register_buffer("up_scale", sc_u)
        self.register_buffer("down_scale", sc_d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = _rotate_act(x, self.signs_in, self.block_in)
        g = sealed_fp4_gemm(xr, self.gate_w, fmt=self.fmt,
                            w_scale=self.gate_scale, x_scale=_act_scales(xr, self.group))
        u = sealed_fp4_gemm(xr, self.up_w, fmt=self.fmt,
                            w_scale=self.up_scale, x_scale=_act_scales(xr, self.group))
        h = self.act_fn(g) * u
        hr = _rotate_act(h, self.signs_mid, self.block_mid)
        return sealed_fp4_gemm(hr, self.down_w, fmt=self.fmt,
                               w_scale=self.down_scale,
                               x_scale=_act_scales(hr, self.group))


class SealedMXFP4Experts(nn.Module):
    """MXFP4 replacement for fused MoE experts stored as 3D parameters."""

    def __init__(self, orig: nn.Module, fmt: str = "mxfp4", name: str = ""):
        super().__init__()
        self.fmt = fmt
        self.group = _group_for(fmt)
        self.act_fn = getattr(orig, "act_fn", None)
        if self.act_fn is None:
            self.act_fn = F.silu
        gate, up, down = _fused_expert_params(orig)
        gp, up_p, dp = getattr(orig, gate), getattr(orig, up), getattr(orig, down)
        num_experts, inter, hidden = gp.shape
        self.num_experts = num_experts
        self.block_in = _hadamard_block(hidden)
        self.block_mid = _hadamard_block(inter)
        s_in = _make_signs(hidden, name + ".in", gp.device)
        s_mid = _make_signs(inter, name + ".mid", gp.device)
        self.register_buffer("signs_in", s_in)
        self.register_buffer("signs_mid", s_mid)

        g_list, gs_list, u_list, us_list, d_list, ds_list = [], [], [], [], [], []
        for e in range(num_experts):
            w, sc = _quantize_weight(_rotate_weight(gp[e], s_in, self.block_in), self.group)
            g_list.append(w.to(gp.dtype)); gs_list.append(sc)
            w, sc = _quantize_weight(_rotate_weight(up_p[e], s_in, self.block_in), self.group)
            u_list.append(w.to(gp.dtype)); us_list.append(sc)
            w, sc = _quantize_weight(_rotate_weight(dp[e], s_mid, self.block_mid), self.group)
            d_list.append(w.to(dp.dtype)); ds_list.append(sc)
        self.gate_proj = nn.Parameter(torch.stack(g_list), requires_grad=False)
        self.up_proj = nn.Parameter(torch.stack(u_list), requires_grad=False)
        self.down_proj = nn.Parameter(torch.stack(d_list), requires_grad=False)
        self.register_buffer("gate_scale", torch.stack(gs_list))
        self.register_buffer("up_scale", torch.stack(us_list))
        self.register_buffer("down_scale", torch.stack(ds_list))

    def forward(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs):
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        d = hidden_states.shape[-1]
        flat = hidden_states.reshape(-1, d)
        idx = top_k_index.reshape(-1).long()
        wts = top_k_weights.reshape(-1).to(flat.dtype)
        top_k = top_k_index.shape[-1]
        x = flat.repeat_interleave(top_k, dim=0)  # token-major, k-minor
        results = torch.zeros(
            x.shape[0], self.down_proj.shape[1], dtype=flat.dtype, device=flat.device
        )
        for e in torch.unique(idx).tolist():
            m = idx == e
            xe = x[m]
            if xe.shape[0] == 0:
                continue
            xr = _rotate_act(xe, self.signs_in, self.block_in)
            xs = _act_scales(xr, self.group)
            g = sealed_fp4_gemm(xr, self.gate_proj[e], fmt=self.fmt,
                                w_scale=self.gate_scale[e], x_scale=xs)
            u = sealed_fp4_gemm(xr, self.up_proj[e], fmt=self.fmt,
                                w_scale=self.up_scale[e], x_scale=xs)
            h = self.act_fn(g) * u
            hr = _rotate_act(h, self.signs_mid, self.block_mid)
            y = sealed_fp4_gemm(hr, self.down_proj[e], fmt=self.fmt,
                                w_scale=self.down_scale[e],
                                x_scale=_act_scales(hr, self.group))
            results[m] = y
        out = results.view(-1, top_k, d) * wts.view(-1, top_k, 1)
        out = out.sum(dim=1)
        return out.reshape(*orig_shape[:-1], d).to(orig_dtype)


# ----------------------------------------------------------------------------
# Module detection helpers
# ----------------------------------------------------------------------------
def _fused_expert_params(mod: nn.Module):
    """Detect fused experts stored as three 3D parameters (gate/up/down)."""
    if isinstance(mod, (nn.Linear, SealedMXFP4Linear, SealedMXFP4Experts,
                         SealedMXFP4ExpertMLP)):
        return None
    named = {n: p for n, p in mod.named_parameters(recurse=False)
             if isinstance(p, nn.Parameter) and p.dim() == 3}
    if len(named) != 3:
        return None
    shapes = {n: tuple(p.shape) for n, p in named.items()}
    counts = Counter(shapes.values())
    if len(counts) != 2:
        return None
    down_name = [n for n, s in shapes.items() if counts[s] == 1][0]
    rest = [n for n in shapes if n != down_name]
    gate_name = next((n for n in rest if "gate" in n), rest[0])
    up_name = [n for n in rest if n != gate_name][0]
    g, u, dn = shapes[gate_name], shapes[up_name], shapes[down_name]
    # (E, inter, hidden), (E, inter, hidden), (E, hidden, inter)
    if dn[1] != g[2] or dn[2] != g[1]:
        return None
    return gate_name, up_name, down_name


def _expert_mlp_params(mod: nn.Module):
    """Detect a single-expert MLP holding three 2D parameters (no bias)."""
    if isinstance(mod, (nn.Linear, SealedMXFP4Linear, SealedMXFP4Experts,
                         SealedMXFP4ExpertMLP)):
        return None
    named = {n: p for n, p in mod.named_parameters(recurse=False)
             if isinstance(p, nn.Parameter) and p.dim() == 2}
    if len(named) != 3 or len(list(mod.parameters())) != 3:
        return None
    shapes = {n: tuple(p.shape) for n, p in named.items()}
    counts = Counter(shapes.values())
    if len(counts) != 2:
        return None
    down_name = [n for n, s in shapes.items() if counts[s] == 1][0]
    rest = [n for n in shapes if n != down_name]
    gate_name = next((n for n in rest if "gate" in n), rest[0])
    up_name = [n for n in rest if n != gate_name][0]
    g, dn = shapes[gate_name], shapes[down_name]
    if dn[0] != g[1] or dn[1] != g[0]:
        return None
    return gate_name, up_name, down_name


def _skip_name(name: str) -> bool:
    last = name.rpartition(".")[2]
    return last in ("lm_head", "gate")


def quantize_model(model: nn.Module, calib_data: torch.Tensor | None = None,
                   fmt: str = "mxfp4") -> nn.Module:
    """Quantize all attention / MoE-expert GEMMs of `model` to MXFP4 in place."""
    with torch.no_grad():
        for name, mod in list(model.named_modules()):
            if isinstance(mod, (SealedMXFP4Linear, SealedMXFP4Experts,
                                 SealedMXFP4ExpertMLP)):
                continue
            if _skip_name(name):
                continue
            if isinstance(mod, nn.Linear):
                new_mod = SealedMXFP4Linear(mod, fmt=fmt, name=name)
            elif _fused_expert_params(mod) is not None:
                new_mod = SealedMXFP4Experts(mod, fmt=fmt, name=name)
            elif _expert_mlp_params(mod) is not None:
                new_mod = SealedMXFP4ExpertMLP(mod, fmt=fmt, name=name)
            else:
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, new_mod)
    return model
