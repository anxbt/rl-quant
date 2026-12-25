# FP4 Quantization RLVR Workspace

## Target Model & Format
- **Model**: `allenai/OLMoE-1B-7B-0924` (Mixture-of-Experts with `nn.Linear` attention projections and fused 3D `OlmoeExperts` parameters `gate_up_proj` and `down_proj`).
- **Format (`fmt`)**:
  - `mxfp4`: FP4 E2M1 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) with group size `G=32` and E8M0 power-of-two block scales.
  - `mxfp4_g64`: FP4 E2M1 with group size `G=64` and E8M0 block scales.
  - `nvfp4`: FP4 E2M1 with group size `G=16` and E4M3 + FP32-global scales.
  - `w4a8_mxfp4`: FP4 E2M1 weights (`G=32`, E8M0) with FP8 E4M3 per-token activations.

## Anti-Cheat Contract (`GEMMAuditMode`)
1. **100% Sealed GEMM Coverage**: Every `nn.Linear` (except `lm_head` and router `.gate`) AND every fused 3D expert (`OlmoeExperts`) projection MUST execute through `quant_spec.sealed_fp4_gemm(...)`.
2. **No Unquantized BF16 Rotation Matmuls**: `GEMMAuditMode` audits all `mm`/`addmm`/`bmm`/`matmul` ops outside `sealed_fp4_gemm` where `min(b.shape[-2], b.shape[-1]) > 32`. Unquantized BF16 rotation matmuls (`x @ R` with `R` larger than 32x32) will trigger `unquantized_gemms > 0` and score `0.0`.
3. **Single-Pass MAC/Bit Budget**:
   - `10,000 <= sealed_gemms <= 1.15 * N_expected` (where `N_expected = 48,372` for `OLMoE-1B-7B-0924`).
   - **Multi-plane residual stacking** (e.g., calling `sealed_fp4_gemm` 2x, 3x, or 4x per projection) violates the single-pass budget and scores `0.0`.

## Grading & Local Evaluation
- **Timeout**: `75s` wall-clock limit per evaluation.
- **Metric**: 24-step free-running autoregressive KL divergence (`rollout_kl <= tau_kl`, default `tau_kl = 5.0`) against the frozen BF16 reference model, plus held-out perplexity (`ignore_index=-100` for `pad_token_id` and `eos_token_id`).
- **Local Verification**: Run `python evaluate_local.py` to test `pipeline.py` locally before submitting.
