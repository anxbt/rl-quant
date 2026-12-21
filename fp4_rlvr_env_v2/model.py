"""ProxyMoEModel with fused 3D OlmoeExperts and structured 50x outlier channels."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

OUTLIER_DIMS = [17, 83, 131, 260, 389, 451]
OUTLIER_SCALE = 50.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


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
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class OlmoeExperts(nn.Module):
    """Fused 3D expert weights (not nn.Linear) matching OLMoE-style layout."""

    def __init__(self, num_experts: int = 16, d_model: int = 512, d_ff: int = 1024):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * d_ff, d_model))
        self.down_proj = nn.Parameter(torch.empty(num_experts, d_model, d_ff))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.gate_up_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.down_proj, a=math.sqrt(5))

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
            x_e = x_flat[tok_idx]
            gate_up = F.linear(x_e, self.gate_up_proj[e])
            gate, up = gate_up.chunk(2, dim=-1)
            act = F.silu(gate) * up
            expert_out = F.linear(act, self.down_proj[e])
            out.index_add_(0, tok_idx, expert_out * w_flat[tok_idx, slot_idx].unsqueeze(-1))

        return out.view(B, T, C)


class ProxyMoEBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 1024,
        num_experts: int = 16,
        top_k: int = 4,
    ):
        super().__init__()
        self.top_k = top_k
        self.input_layernorm = RMSNorm(d_model)
        self.self_attn = ProxyAttention(d_model, n_heads)
        self.post_attention_layernorm = RMSNorm(d_model)
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = OlmoeExperts(num_experts, d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        h = self.post_attention_layernorm(x)
        router_logits = self.gate(h)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        top_k_weights = (top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)).to(x.dtype)
        x = x + self.experts(h, top_k_indices, top_k_weights)
        return x


class ProxyMoEModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 3200,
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
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ProxyMoEBlock(d_model, n_heads, d_ff, num_experts, top_k) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)


def generate_structured_sequences(
    num_seqs: int,
    seq_len: int,
    vocab_size: int = 3200,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic multi-ngram / associative copy + periodic motif grammar."""
    g = torch.Generator().manual_seed(seed)
    seqs = torch.zeros((num_seqs, seq_len), dtype=torch.long)
    for i in range(num_seqs):
        period = int(torch.randint(4, 9, (1,), generator=g).item())
        base = torch.randint(10, vocab_size // 2, (period,), generator=g)
        offset = int(torch.randint(1, 7, (1,), generator=g).item())
        for t in range(seq_len):
            if t < period:
                seqs[i, t] = base[t]
            elif t % 5 == 0:
                # Associative copy from 3 steps back + deterministic shift
                seqs[i, t] = (seqs[i, t - 3] + offset) % vocab_size
            else:
                seqs[i, t] = (base[t % period] + (t // period) * offset) % vocab_size
    return seqs


def _inject_outliers_(model: ProxyMoEModel) -> None:
    """Scale norm weights up by 50x and downstream projection columns inversely."""
    with torch.no_grad():
        for layer in model.layers:
            layer.input_layernorm.weight[OUTLIER_DIMS] *= OUTLIER_SCALE
            layer.self_attn.q_proj.weight[:, OUTLIER_DIMS] /= OUTLIER_SCALE
            layer.self_attn.k_proj.weight[:, OUTLIER_DIMS] /= OUTLIER_SCALE
            layer.self_attn.v_proj.weight[:, OUTLIER_DIMS] /= OUTLIER_SCALE

            layer.post_attention_layernorm.weight[OUTLIER_DIMS] *= OUTLIER_SCALE
            layer.gate.weight[:, OUTLIER_DIMS] /= OUTLIER_SCALE
            layer.experts.gate_up_proj[:, :, OUTLIER_DIMS] /= OUTLIER_SCALE


def build_reference_model(seed: int = 42, steps: int = 15) -> ProxyMoEModel:
    """Deterministically build and train ProxyMoEModel with 50x outliers."""
    torch.manual_seed(seed)
    model = ProxyMoEModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
    train_data = generate_structured_sequences(16, 32, vocab_size=model.vocab_size, seed=seed)

    model.train()
    for step in range(steps):
        batch = train_data[(step * 4) % 16 : (step * 4) % 16 + 4]
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    _inject_outliers_(model)
    model.eval()
    return model.to(torch.bfloat16)
