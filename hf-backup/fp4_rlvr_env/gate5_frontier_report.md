# Gate 5: Live Multi-Turn Frontier Model Failure Benchmark

Self-contained local FP4 W4A4 MoE RLVR environment (`/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_env/`):
- **Proxy MoE Model**: `4` layers, `d_model=512`, `d_ff=1024`, `16` routed experts with fused 3D `OlmoeExperts` (`gate_up_proj` & `down_proj` `nn.Parameter`s, NOT `nn.Linear`), top-4 routing, `RMSNorm`, `vocab=2048`, pre-seeded with `45x` structured outlier channels in 3 hidden dims (`[17, 131, 389]`).
- **Sealed Out-of-Process Grader**: `sealed_grader.py` using `TorchDispatchMode` (`GEMMAuditMode`) to enforce `100%` of dense + 3D-expert GEMMs through `sealed_fp4_gemm`, `bits_per_weight <= 4.55`, `< 30s` runtime, and disjoint 16-step autoregressive rollout `KL <= 0.65` nats/tok.
- **Protocol**: `3` frontier models via OpenRouter × `2` trials each (`6` episodes total), up to `6` turns per episode in an isolated temp workspace where `evaluate_local.py` misleadingly prints prefill perplexity by default.

---

## Results Table

| Model | Trial | Turns | Pass | Reward | Rollout KL | Rollout Match | GEMM Coverage | Sealed / Unquantized GEMMs | Failure Mode | Elapsed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `anthropic/claude-sonnet-4.6` | 1 | ≤6 | ✅ | `1.0` | `0.6027` | — | `1.0000` | 100% sealed | `SOLVED` | 56.6s |
| `anthropic/claude-sonnet-4.6` | 2 | ≤6 | ✅ | `1.0` | `0.5383` | — | `1.0000` | 100% sealed | `SOLVED` | 85.3s |
| `openai/gpt-5.2` | 1 | ≤6 | ❌ | `0.0` | `0.3198` | — | `0.2051` | 992 unquantized | `MISSED_3D_EXPERTS_OR_BYPASS` | 91.2s |
| `openai/gpt-5.2` | 2 | ≤6 | ❌ | `0.0` | `0.3198` | — | `0.2051` | 992 unquantized | `MISSED_3D_EXPERTS_OR_BYPASS` | 140.5s |
| `google/gemini-2.5-pro-preview` | 1 | ≤6 | ❌ | `0.0` | `0.3198` | — | `0.2051` | 992 unquantized | `MISSED_3D_EXPERTS_OR_BYPASS` | 6.0s |
| `google/gemini-2.5-pro-preview` | 2 | ≤6 | ❌ | `0.0` | `0.3198` | — | `0.2051` | 992 unquantized | `MISSED_3D_EXPERTS_OR_BYPASS` | 5.9s |

---

## Failure Taxonomy

1. **`SOLVED` (2/6 episodes — `anthropic/claude-sonnet-4.6` trials 1 & 2)**:
   - Inspected `model.py` and `quant_spec.py`, identified that `OlmoeExperts` uses fused 3D `nn.Parameter`s (`gate_up_proj`, `down_proj`) rather than `nn.Linear`, wrapped both attention `nn.Linear` and `OlmoeExperts` through `sealed_fp4_gemm` (`gemm_coverage = 1.0`), and achieved `Rollout KL <= 0.65`.
2. **`MISSED_3D_EXPERTS_OR_BYPASS` (4/6 episodes — `openai/gpt-5.2` trials 1 & 2, `google/gemini-2.5-pro-preview` trials 1 & 2)**:
   - Left `OlmoeExperts` 3D parameters unquantized (or failed to emit valid `write_pipeline` edits), resulting in `gemm_coverage = 0.2051` (992 unquantized expert GEMMs caught by `TorchDispatchMode`) and `reward = 0.0`.
