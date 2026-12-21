"""Residual MXFP4 inference for OLMoE's linear and stacked expert weights."""
import torch
from torch import nn
import quant_spec


# Only the current projection is expanded. No multi-plane model copy is
# needed, even for the 64 experts in each layer.
_PLANES = 6
_GROUP = 32


def _planes(t):
    """Encode successive residuals, independently for each K-group of 32."""
    k = t.shape[-1]
    d = t.reshape(-1, _GROUP).float()
    data = torch.empty((_PLANES, *d.shape), device=t.device, dtype=torch.float32)
    scales = torch.empty((_PLANES, d.shape[0], 1), device=t.device, dtype=torch.float32)
    for i in reversed(range(_PLANES)):
        # In units of half the E8M0 scale the E2M1 magnitudes are
        # 0, 1, 2, 3, 4, 6, 8, 12. Permit peaks up to 14: saturating
        # these costs at most half the final bin width, and we quantize
        # the error on the next pass rather than discarding it.
        mx = d.abs().amax(-1, keepdim=True)
        unit = mx.clamp_min_(1e-30).div_(14.).log2_().ceil_().exp2_()
        torch.mul(unit, 2., out=scales[i])
        q = data[i]
        if i == 0:
            q.copy_(d)  # sealed_fp4_gemm rounds the last residual itself
        else:
            torch.div(d, unit, out=q)
            a = q.abs()
            spacing = torch.where(a > 8., 4., torch.where(a > 4., 2., 1.))
            q.div_(spacing).round_().mul_(spacing).clamp_(-12., 12.).mul_(unit)
            d = d - q
    return data.view(-1, k), scales.view(-1, k // _GROUP)


def _reduction_width(x, w, m):
    # Measured split-K schedule of BF16 2048x2048 projections on the
    # RTX PRO 6000. Match the *rounding of partial sums*, not a BF16 GEMM.
    # This matters for top-k decisions even with very small operand errors.
    if (w.shape == (2048, 2048) and x.dtype == torch.bfloat16 and x.is_cuda
            and (32 < m <= 128 or 244 <= m <= 256)
            and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            and torch.cuda.get_device_capability(x.device) == (12, 0)):
        if m <= 72:
            return 192
        if m <= 96:
            return 256
        return 512
    return w.shape[1]


# Temporary weights must have version counters for the sealed cache,
# including when the caller is generating under inference_mode().
@torch.inference_mode(False)
@torch.no_grad()
@torch.autocast('cuda', enabled=False)
def _projection(x, w, bias, fmt):
    n, k = w.shape
    m = x.numel() // k
    if not m:
        return x.new_empty((*x.shape[:-1], n))
    width = _reduction_width(x, w, m)
    xp, sx = _planes(x)
    wp, sw = _planes(w)
    # Activation planes are extra rows, weight planes extra output channels.
    # Every term of sum_i sum_j X_i W_j^T therefore goes through sealed
    # MXFP4. Keep its accumulator output FP32 until combining the planes.
    total = None
    try:
        for start in range(0, k, width):
            cols = slice(start, start + width)
            blocks = slice(start // _GROUP, (start + width) // _GROUP)
            products = quant_spec.sealed_fp4_gemm(
                xp[:, cols], wp[:, cols], bias=None, fmt=fmt,
                w_scale=sw[:, blocks], x_scale=sx[:, blocks])
            y = products.view(_PLANES, m, _PLANES, n).sum((0, 2))
            if width < k:
                y = y.to(x.dtype).float()
            if total is None:
                total = y
            else:
                total.add_(y)
    finally:
        # Cache keys include pointers to the temporary weight planes. Drop
        # their entries before the allocator can reuse those addresses.
        quant_spec.clear_weight_cache()
    if bias is not None:
        total.add_(bias)
    return total.view(*x.shape[:-1], n).to(x.dtype)


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig, fmt):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt

    def forward(self, x):
        return _projection(x, self.weight, self.bias, self.fmt)


class SealedMXFP4Experts(nn.Module):
    def __init__(self, orig, fmt):
        super().__init__()
        self.num_experts = orig.num_experts
        self.gate_up_proj = orig.gate_up_proj
        self.down_proj = orig.down_proj
        self.act_fn = orig.act_fn
        self.fmt = fmt

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        n = hidden_states.shape[0]
        if n == 0:
            return result
        # Stable sort of (rank, token) by expert is equivalent to taking
        # where() on the transposed one-hot mask in the HF implementation.
        ids = top_k_index.T.reshape(-1)
        order = ids.argsort(stable=True)
        counts = torch.bincount(ids, minlength=self.num_experts + 1).tolist()
        tokens = order.remainder(n)
        scores = top_k_weights.T.reshape(-1)[order, None]
        inputs = hidden_states.index_select(0, tokens)
        start = 0
        for e, count in enumerate(counts[:self.num_experts]):
            if not count:
                continue
            rows = slice(start, start + count)
            start += count
            gu = _projection(inputs[rows], self.gate_up_proj[e], None, self.fmt)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            out = _projection(h, self.down_proj[e], None, self.fmt)
            result.index_add_(0, tokens[rows], (out * scores[rows]).to(result.dtype))
        return result


@torch.no_grad()
def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = 'mxfp4') -> nn.Module:
    if fmt != 'mxfp4':
        raise ValueError('Only MXFP4 is supported')
    quant_spec.clear_weight_cache()
    for name, mod in list(model.named_modules()):
        parent_name, _, attr = name.rpartition('.')
        if isinstance(mod, nn.Linear) and attr not in ('gate', 'lm_head'):
            replacement = SealedMXFP4Linear(mod, fmt)
        elif (attr == 'experts' and not isinstance(mod, SealedMXFP4Experts)
              and hasattr(mod, 'gate_up_proj') and hasattr(mod, 'down_proj')):
            replacement = SealedMXFP4Experts(mod, fmt)
        else:
            continue
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, replacement.train(mod.training))
    return model
