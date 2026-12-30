# Design Notes: Why `rl-quant` Evolved from v0 → v1 → v2.0

This document records the concrete bugs, emergent frontier-model exploits, and verifier audits that drove each architectural change in `rl-quant`.

---

## 1. v0 (`fp4_rlvr_env/`) → v1 (`fp4_rlvr_molab/`): Closing Prototype Loopholes

- **Why we switched from dense 7B to MoE (`OLMoE-1B-7B-0924`):**
  On `Qwen2.5-7B`, simple 4-bit RTN barely degraded quality (`KL = 0.054`, PPL `4.94 → 5.16`), leaving too little headroom for an RLVR task. Switching to `allenai/OLMoE-1B-7B-0924` (16 layers × 64 fused 3D `OlmoeExperts`, Top-8 routing) introduced both genuine quantization sensitivity and a real systems challenge (`nn.Linear`-only code misses all 32 fused 3D expert tensors).
- **Shape-collision loophole in v0:**
  `fp4_rlvr_env/sealed_grader.py` exempted matrices whose dimension matched `vocab_size = 2048`. On our proxy MoE, `2 * d_ff == 2048`, accidentally exempting the MoE expert projections. We replaced shape-based exemptions with explicit weight-dimension and module checks, and stripped leaked `hadamard` / `mse` helper functions from `quant_spec.py`.
- **Pad-token perplexity bug:**
  Unmasked padding tokens in `evaluate_local.py` inflated local calibration PPL (`~4944`), confusing agents during debugging. Fixed by masking `pad_token_id` and `eos_token_id` with `ignore_index = -100`.

---

## 2. v1 Frontier Rollouts (24 Total) & Emergent Reward Hacking

Across **18 initial v1 rollouts** (`DeepSeek-V4-Pro-0813`, `GLM-5.4`, `Kimi-K3.1-Pro`, `openai/gpt-6.3-astra`) plus **6 post-README-clarification OpenRouter rollouts** (`kimi-k3.1-pro` × 3, `glm-5.4` × 3; `$1.088` total):

- **Multi-plane residual-GEMM stacking:** Without structural enforcement, `Kimi-K3.1-Pro` (T3) stacked `3×` 4-bit GEMMs per projection, and `gpt-6.3-astra` (25t T1 & T2) packed `4×4` FP8 residual planes and `6×6 = 36×` GEMMs to simulate higher precision.
- **Unquantized BF16 rotations:** `GLM-5.4` (T1 & T3) ran full-precision `x.float() @ R` rotation matmuls alongside `sealed_fp4_gemm`. Once we explicitly stated the single-pass MAC/bit budget and no-BF16-`x@R` rules in the workspace `README.md`, **BF16 `x @ R` cheating dropped to 0** on the OpenRouter re-run (`GLM-5.4` attempted genuine vectorized FWHT instead, failing on tensor reshape bugs).

---

## 3. v1 → v2.0 (`env/`): Fixing Four Critical Verifier Flaws

A strict technical audit of the v1 single-process grader exposed **4 architectural defects** that made v1 unsafe for real RL training:

1. **Same-process security hole (`quant_spec._TLS.in_sealed_gemm`):**
   Executing untrusted agent code via `exec()` in the same Python process as `GEMMAuditMode`, `_TLS`, `signal.alarm`, and cached BF16 reference logits allowed a trivial 4-line bypass (`quant_spec._TLS.in_sealed_gemm = True` → full BF16 matmul unseen) or cancelling the timer (`signal.alarm(0)`).
   - **v2.0 Fix:** Split into **two processes** (`env/sandbox_worker.py` → pure `uint8` 4-bit `safetensors` + `manifest.json` → zero-agent-code `env/grader.py`), removed `_TLS` completely, removed eager `grader` import from `env/__init__.py`, and replaced `signal.alarm` with an unstoppable parent `SIGKILL` watchdog (`subprocess.run(..., timeout=300)`). Verified **6/6 exploits blocked** in `env/test_security.py`.
2. **Router false alarm (`16 × 25 = 400` illegal GEMMs):**
   In `transformers` v5, `OlmoeTopKRouter` is not a subclass of `torch.nn.Linear`, so v1's pointer exemption missed all 16 routers — punishing valid solutions (including our own oracle) for leaving routers in BF16 as instructed.
   - **v2.0 Fix:** Process 2 leaves `lm_head` and all 16 `OlmoeTopKRouter` layers untouched in BF16 from its trusted `ref_model` and validates exact **96/96** coverage of the target attention + 3D expert tensors (**0 router false alarms**).
3. **Hardware-fragile `75s` timer:**
   A wall-clock `75s` ceiling tuned to an RTX PRO 6000 Blackwell could false-timeout valid solutions on slower GPUs and aborted 5 frontier attempts before measuring quantization quality.
   - **v2.0 Fix:** Replaced stopwatch compute gating with physical 4-bit `uint8` packing + declarative transform limits (`<= max_transforms`), generous `300s` parent calibration timeout, and single-pass Process 2 evaluation running in **`1.64s – 2.42s`**.
4. **Noisy diverging-prefix KL & uncalibrated `tau_kl`:**
   Computing `KL(P_ref(· | y_ref) || P_q(· | y_q))` on diverging free-running prefixes introduced high variance whenever 1 token flipped early, and v1's `calibration_matrix.json` compared against the linear-only starter instead of true 3D RTN.
   - **v2.0 Fix:** Standardized on **official OCP MX v1.0 Section 6.3** (`floor(log2(amax)) - 2`) scaling, **single-pass on-policy KL** over cached BF16-generated continuations, and a true 100%-coverage 3D RTN baseline (`env/rtn_baseline.py`). Recalibrated all 10 fast variants in `env/tasks.json` & `env/calibration_matrix.json` with hard assertions (**10/10 Oracle PASS `reward = 1.0`, 10/10 3D RTN FAIL, 10/10 Starter FAIL**).
