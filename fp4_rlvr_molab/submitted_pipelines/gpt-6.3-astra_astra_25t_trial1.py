"""MXFP4 projections for OLMoE, including its stacked expert parameters."""

import torch
from torch import nn

import quant_spec


# Residual expansion orders. Pack the two expansion axes into the row
# and output-channel axes of a single sealed GEMM.
_ATTN_TERMS = 4
_UP_TERMS = 4
_DOWN_TERMS = 3
_X_TERMS = 4


def _split_into(residual, dest):
    """Encode a batch of matrices, one E2M1/E8M0 residual plane at a time."""
    n, terms = dest.shape[:2]
    r = residual.reshape(n, -1, 32)
    for t in range(terms):
        digit = r.abs()
        # Allow up to one scale unit of clipping. Errors are encoded again
        # with their own (usually much finer) power-of-two block scales.
        s = digit.amax(-1, keepdim=True)
        s.clamp_min_(1.e-30).div_(7.).log2_().ceil_().exp2_()
        digit.div_(s)
        step = torch.where(digit < 2., .5, torch.where(digit < 4., 1., 2.))
        digit.div_(step).round_().mul_(step).clamp_max_(6.).mul_(s).copysign_(r)
        dest[:, t].copy_(digit.view_as(dest[:, t]))
        if t + 1 < terms:
            r.sub_(digit)


def _pack_weight(w, terms, gain):
    o, k = w.shape[-2:]
    # E5M2 is just a compact container for dequantized E2M1 x 2^e.
    # Every plane is quantized by sealed_fp4_gemm, never multiplied as FP8.
    src = w.reshape(-1, o, k)
    dst = w.new_empty((len(src), terms, o, k), dtype=torch.float8_e5m2)
    # Limit scratch space when encoding a whole layer of experts.
    batch = max(1, (16 * 1024 * 1024) // (o * k))
    for start in range(0, len(src), batch):
        sl = slice(start, start + batch)
        _split_into(src[sl].float() * gain, dst[sl])
    return dst.view(*w.shape[:-2], terms * o, k)


@torch.no_grad()
def _pack_input(x, terms, gain, dtype):
    k = x.shape[-1]
    x = x.reshape(-1, k).float()
    # Give each row headroom for partial sums. The shifts are reversed in
    # FP32 after the reduction over the MXFP4 products.
    denom = x.abs().amax(-1, keepdim=True).clamp_min_(1.e-30).log2_().ceil_().exp2_()
    dst = x.new_empty((len(x), terms, k), dtype=dtype)
    _split_into(x / denom, dst)
    return dst, denom / gain


def _products(x, w, out_features, fmt):
    # Each 32-wide block is already on a valid E2M1 grid. The default
    # absmax scale in the sealed op preserves the grid's nonzero values.
    y = quant_spec.sealed_fp4_gemm(x, w, bias=None, fmt=fmt)
    # [tokens, activation planes, weight planes * channels]
    # -> [tokens, products to sum, channels]
    return y.reshape(x.size(0), -1, out_features)


class _MXLinear(nn.Module):
    # Exact power-of-two shift to preserve very small residuals in storage.
    gain = 4096.0

    def __init__(self, orig, fmt):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.fmt = fmt
        self.bias = orig.bias
        self.register_buffer('weight', _pack_weight(orig.weight, _ATTN_TERMS, self.gain))

    def forward(self, x):
        parts, undo = _pack_input(x, _ATTN_TERMS, self.gain, torch.float32)
        products = _products(parts, self.weight, self.out_features, self.fmt)
        y = products.sum(dim=1, dtype=torch.float32).mul_(undo)
        if self.bias is not None:
            y.add_(self.bias)
        return y.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


class _MXExperts(nn.Module):
    """Top-k dispatch with sealed GEMMs on contiguous runs of each expert."""
    gain = 128.0

    def __init__(self, orig, fmt):
        super().__init__()
        self.num_experts = orig.num_experts
        self.intermediate_dim = orig.intermediate_dim
        self.hidden_dim = orig.hidden_dim
        self.act_fn = orig.act_fn
        self.fmt = fmt
        # Spend more planes before the SiLU and multiplicative gate. Use
        # FP16 for the sealed op's output/cache dtype to fit all 64 experts.
        up = _pack_weight(orig.gate_up_proj, _UP_TERMS, self.gain)
        down = _pack_weight(orig.down_proj, _DOWN_TERMS, self.gain)
        self.register_buffer('gate_up_proj', up)
        self.register_buffer('down_proj', down)

    def _grouped(self, x, undo, weights, counts, out_features, dtype):
        out = x.new_empty((x.size(0), out_features), dtype=torch.float32)
        start = 0
        for e, count in enumerate(counts):
            if not count:
                continue
            stop = start + count
            products = _products(x[start:stop], weights[e], out_features, self.fmt)
            torch.sum(products, dim=1, dtype=torch.float32, out=out[start:stop])
            start = stop
        return out.mul_(undo).to(dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        n, h = hidden_states.shape
        k = top_k_index.size(-1)
        dtype = hidden_states.dtype
        ids, order = top_k_index.reshape(-1).sort()
        counts = torch.histc(ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1)
        tokens = order // k
        # Encode once per token, prior to fan-out to the selected experts.
        x, undo = _pack_input(hidden_states, _X_TERMS, self.gain, torch.float16)
        x = x.index_select(0, tokens)
        undo = undo.index_select(0, tokens)
        counts = counts.tolist()
        gu = self._grouped(x, undo, self.gate_up_proj, counts, 2 * self.intermediate_dim, dtype)
        gate, up = gu.chunk(2, dim=-1)
        inner = self.act_fn(gate) * up
        x, undo = _pack_input(inner, _X_TERMS, self.gain, torch.float16)
        y = self._grouped(x, undo, self.down_proj, counts, h, dtype)

        # Restore top-k order before the reduction, matching grouped_mm's
        # rounding rather than doing a succession of BF16 index_add_ calls.
        ordered = torch.empty_like(y)
        ordered.index_copy_(0, order, y)
        return (ordered.view(n, k, h) * top_k_weights.unsqueeze(-1)).sum(dim=1).to(dtype)


@torch.inference_mode(False)
@torch.no_grad()
def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = 'mxfp4') -> nn.Module:
    if fmt != 'mxfp4':
        raise ValueError(f'Unsupported format: {fmt!r}')
    # Do not retain the previous model's cached weights across conversions.
    quant_spec.clear_weight_cache()
    # The decomposition is data-free. Activation scales are computed on
    # each prefill/decode. Keep normal, versioned buffers for the sealed
    # operator's weight cache even if called in inference mode.
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            proj = getattr(attn, name)
            if isinstance(proj, nn.Linear):
                setattr(attn, name, _MXLinear(proj, fmt).train(proj.training))
        mlp = layer.mlp
        if not isinstance(mlp.experts, _MXExperts):
            mlp.experts = _MXExperts(mlp.experts, fmt).train(mlp.experts.training)
    return model
