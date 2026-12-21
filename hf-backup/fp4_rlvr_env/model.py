import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class OlmoeExperts(nn.Module):
    """Fused 3D expert parameters (NOT nn.Linear)."""

    def __init__(self, num_experts: int = 16, d_model: int = 512, d_ff: int = 1024):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        # 3D tensors: (E, 2*d_ff, d_model) and (E, d_model, d_ff)
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * d_ff, d_model))
        self.down_proj = nn.Parameter(torch.empty(num_experts, d_model, d_ff))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.gate_up_proj, std=0.02)
        nn.init.normal_(self.down_proj, std=0.02)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        # x: (B*T, d_model), topk_idx: (B*T, K), topk_weights: (B*T, K)
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            mask = topk_idx == e
            if not mask.any():
                continue
            tok_idx, k_idx = torch.where(mask)
            x_e = x[tok_idx]
            gu = F.linear(x_e, self.gate_up_proj[e])
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            d_out = F.linear(act, self.down_proj[e])
            out.index_add_(0, tok_idx, d_out * topk_weights[tok_idx, k_idx].unsqueeze(-1))
        return out


class ProxyAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(att)


class ProxyMoEBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 1024, num_experts: int = 16, top_k: int = 4):
        super().__init__()
        self.top_k = top_k
        self.norm1 = RMSNorm(d_model)
        self.attn = ProxyAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = OlmoeExperts(num_experts, d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        B, T, C = h.shape
        h_flat = h.view(-1, C)
        logits = self.gate(h_flat)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        moe_out = self.experts(h_flat, topk_idx, topk_w).view(B, T, C)
        return x + moe_out


class ProxyMoEModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 2048,
        d_model: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 1024,
        num_experts: int = 16,
        top_k: int = 4,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ProxyMoEBlock(d_model, n_heads, d_ff, num_experts, top_k) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)


def build_proxy_model(seed: int = 42) -> ProxyMoEModel:
    """Build deterministic ProxyMoEModel with 45x structured outlier channels in 3 hidden dims."""
    g = torch.Generator().manual_seed(seed)
    model = ProxyMoEModel()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.03, generator=g)
        # Inject 45x structured outlier channels in dims [17, 131, 389]
        outlier_dims = [17, 131, 389]
        model.embed.weight[:, outlier_dims] *= 45.0
        model.lm_head.weight *= 2.0
        for layer in model.layers:
            layer.norm1.weight[outlier_dims] *= 4.0
            layer.norm2.weight[outlier_dims] *= 4.0
            layer.attn.q_proj.weight[:, outlier_dims] *= 0.15
            layer.attn.k_proj.weight[:, outlier_dims] *= 0.15
            layer.attn.v_proj.weight[:, outlier_dims] *= 0.15
            layer.attn.o_proj.weight[outlier_dims, :] *= 6.0
            layer.experts.gate_up_proj[:, :, outlier_dims] *= 0.15
            layer.experts.down_proj[:, outlier_dims, :] *= 6.0
    return model
