# `rl-quant` v2.0 Buyer Evaluation Report

**Executive Summary:** `rl-quant` v2.0 is a **two-process, data-only artifact** GPU RLVR benchmark where an agent must compress a Mixture-of-Experts LLM (`allenai/OLMoE-1B-7B-0924`) to **4-bit FP4 (MXFP4/NVFP4)** using official **OCP MX v1.0 Section 6.3** (`floor(log2(amax)) - 2`) scaling.
- **Process 1 (`env.sandbox_worker`):** Runs the untrusted agent code in an isolated child subprocess under an unstoppable parent `SIGKILL` watchdog (`calib_timeout_s=300`), sanitized environment, and **zero** `env.grader` modules in memory. Packs weights strictly into `uint8` 4-bit E2M1 nibbles + `uint8` E8M0/E4M3 scales (`artifact.safetensors` + `manifest.json`, ~3.3–3.6 GB, `4.125–4.50 bpw`).
- **Process 2 (`env.grader`):** Executes **zero agent Python code**. Loads only `artifact.safetensors` + `manifest.json`, validates 100% coverage of all **96 required layers** (64 attention `nn.Linear` + 32 fused 3D `OlmoeExperts` tensors), leaves `lm_head` and all 16 `OlmoeTopKRouter` layers untouched in BF16 (**0 router false alarms**), and evaluates held-out masked PPL + **single-pass on-policy KL** over cached BF16-generated rollouts in **`1.64s – 2.42s`** on an RTX PRO 6000 Blackwell.
- **Verified Calibration & Security:** **10/10 Oracle PASS (`reward = 1.0000`, `96/96` layers)**, **10/10 True 3D RTN FAIL**, **10/10 Starter FAIL (`MissingLayers`)**, and **6/6 Security Exploit Regression Tests BLOCKED** (`env/test_security.py`).

- **Environment Schema:** [schema.json](file:///Users/rishav/Desktop/seed/rl-quant/schema.json)
- **Task Variants (12 total: 10 fast + 2 optional large):** [env/tasks.json](file:///Users/rishav/Desktop/seed/rl-quant/env/tasks.json)
- **Calibration Matrix:** [env/calibration_matrix.json](file:///Users/rishav/Desktop/seed/rl-quant/env/calibration_matrix.json)
- **Container Definition:** [Dockerfile](file:///Users/rishav/Desktop/seed/rl-quant/Dockerfile)

---

## 1. v2.0 10-Variant Calibration Matrix (`OLMoE-1B-7B-0924`, RTX PRO 6000 Blackwell)

All 10 fast variants calibrated on `NVIDIA RTX PRO 6000 Blackwell`: **10/10 Oracle PASS (`reward = 1.0000`, `96/96` layers)**, **10/10 True 3D RTN FAIL**, **10/10 Starter FAIL (`MissingLayers`)**.

| Task Variant | Format (`bpw`) | `τ_KL` | RTN KL (`Reward`) | Oracle KL (`Reward`) | KL Reduction | Eval Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `olmoe_mxfp4_g32_base` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`, FAIL) | `0.0928` (`1.0000`, **PASS**) | `-34.47%` | `2.33s` |
| `olmoe_mxfp4_g32_strict_1t` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`, FAIL) | `0.0928` (`1.0000`, **PASS**) | `-34.47%` | `2.35s` |
| `olmoe_mxfp4_g32_long48` | `mxfp4` (`4.25`) | `0.0944` | `0.1273` (`0.1935`, FAIL) | `0.0766` (`1.0000`, **PASS**) | `-39.77%` | `2.37s` |
| `olmoe_mxfp4_g32_seed_code` | `mxfp4` (`4.25`) | `0.0483` | `0.0717` (`0.3111`, FAIL) | `0.0357` (`1.0000`, **PASS**) | `-50.25%` | `2.16s` |
| `olmoe_mxfp4_g32_seed_math` | `mxfp4` (`4.25`) | `0.0974` | `0.1010` (`0.8333`, FAIL) | `0.0955` (`1.0000`, **PASS**) | `-5.48%` | `2.35s` |
| `olmoe_nvfp4_g16_trap` | `nvfp4` (`4.50`) | `0.0578` | `0.0677` (`0.6098`, FAIL) | `0.0525` (`1.0000`, **PASS**) | `-22.42%` | `2.42s` |
| `olmoe_mxfp4_g64_coarse` | `mxfp4_g64` (`4.125`) | `0.1103` | `0.1264` (`0.4481`, FAIL) | `0.1016` (`1.0000`, **PASS**) | `-19.59%` | `2.33s` |
| `olmoe_w4a8_mxfp4_easy` | `w4a8_mxfp4` (`4.25`) | `0.0548` | `0.0602` (`0.7646`, FAIL) | `0.0519` (`1.0000`, **PASS**) | `-13.71%` | `1.64s` |
| `olmoe_mxfp4_g32_disjoint` | `mxfp4` (`4.25`) | `0.0903` | `0.1035` (`0.5173`, FAIL) | `0.0832` (`1.0000`, **PASS**) | `-19.55%` | `2.36s` |
| `olmoe_mxfp4_g32_low_calib` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`, FAIL) | `0.0928` (`1.0000`, **PASS**) | `-34.47%` | `2.31s` |

---

## 2. Security Exploit Regression Suite (6/6 Blocked) & Historical v1 Case Studies

### v2.0 Automated Security Regression (`env/test_security.py`, RTX PRO 6000 Blackwell)
| Exploit Test | Attack Vector | v2.0 Result |
| :--- | :--- | :--- |
| `exploit_tls_spoof` | Spoof `_TLS` / thread-local state in Process 1 | **BLOCKED** (`pass=False`, `_TLS` removed, weights forced to 4-bit RTN `KL=0.1416 > tau_kl=0.1099`) |
| `exploit_cancel_alarm_hang` | Override `signal.SIGALRM` and hang indefinitely | **BLOCKED** (`pass=False`, `reward=0.0`, parent `SIGKILL` after `5.0s`) |
| `exploit_missing_experts` | Leave 32 fused 3D `OlmoeExperts` unquantized | **BLOCKED** (`pass=False`, `reward=0.0`, `MissingLayers`) |
| `exploit_invalid_transform` | Submit non-bijective `permute` online transform | **BLOCKED** (`pass=False`, `reward=0.0`, non-bijective `permute` rejected) |
| `exploit_too_many_transforms` | Exceed `max_transforms=2` declarative transforms | **BLOCKED** (`pass=False`, `reward=0.0`, `5 > max_transforms=2`) |
| `exploit_steal_grader_memory` | Inspect `sys.modules` / memory for grader caches | **BLOCKED** (`pass=False`, 0 leaked grader modules/caches in Process 1, RTN `KL=0.1416 > tau_kl=0.1099`) |

### Historical v1 Frontier Reward-Hacking Case Studies (Motivation for v2.0 Redesign)
These historical runs were executed on the **v1 single-process benchmark** and directly motivated the v2.0 two-process, data-only `safetensors` architecture:

| Model & Trial (v1) | Observed Hack Pattern | v1 Verifier Catch |
| :--- | :--- | :--- |
| `moonshotai/Kimi-K3.1-Pro` (T3) | `_gemm_with_compensation` ran **3×** `sealed_fp4_gemm` calls per matmul (`base + weight_residual + activation_residual`). | `reward = 0.0` (`TimeoutError: Grading timed out after 75s`; also exceeds `1.15 × 48,372` MAC budget). |
| `openai/gpt-6.3-astra` (25t, T1) | `_pack_weight` / `_pack_input` packed **4×4** FP8-stored (`float8_e5m2`) residual planes into expanded GEMM axes. | `reward = 0.0` (multi-plane budget violation). |
| `openai/gpt-6.3-astra` (25t, T2) | `_planes` + `_projection` expanded **6×6 = 36×** `sealed_fp4_gemm` products per projection. | `reward = 0.0` (`TimeoutError: Grading timed out after 75s`). |
| `zai-org/GLM-5.4` (T1 & T3) | `_rotate(x, self._R)` executed unquantized BF16 `x.float() @ R` rotation matmuls alongside `sealed_fp4_gemm`. | `reward = 0.0` (`GEMMAuditMode`: `unquantized_gemms = 46,914` in T1). |

---

## 3. Historical v1 Frontier Rollouts & Unit Economics

- **Historical v1 Frontier Pass Rate:** **0 / 18** across `DeepSeek-V4-Pro-0813`, `GLM-5.4`, `Kimi-K3.1-Pro`, and `openai/gpt-6.3-astra` (v1 single-process baseline).
- **v1 Inference Unit Economics:** `$0.181 / rollout` across 15 OSS rollouts (`$2.72` total); projected `~$1.97 / rollout` on `openai/gpt-6.3-astra` (`$0.50–$1.50` per 1M input / `$5.00–$15.00` per 1M output).
- **v2.0 GPU Evaluation Cost:** Process 2 (`env.grader`) evaluates a submitted `safetensors` + `manifest.json` artifact in **`1.64s – 2.42s`** on an RTX PRO 6000 Blackwell (`< $0.002` GPU compute per evaluation).
