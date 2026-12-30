# FP4 MoE RLVR Environment (`rl-quant` v2.0)

A **two-process, data-only artifact** GPU RLVR benchmark where an AI agent compresses a Mixture-of-Experts LLM (`allenai/OLMoE-1B-7B-0924`) to **4-bit FP4 (MXFP4/NVFP4)** without breaking its predictions, without cheating, and within strict bit-budget and runtime limits.

---

## v2.0 Two-Process, Data-Only Architecture

1. **Process 1 (`env.sandbox_worker`, Untrusted):**
   - Runs the agent's `quantize_model(model, calib_data, fmt) -> dict` in an isolated child subprocess under an unstoppable parent `SIGKILL` watchdog (`calib_timeout_s=300`), sanitized environment, and **zero** `env.grader` modules in memory.
   - Packs weights strictly into `uint8` 4-bit E2M1 nibbles + `uint8` E8M0/E4M3 scales (`artifact.safetensors` + `manifest.json`, ~3.3–3.6 GB, `4.125–4.50 bpw`) with up to `max_transforms` declarative $O(K)$ online transforms (`hadamard`, `signed_hadamard`, `permute`, `smooth_scale`).
2. **Process 2 (`env.grader`, Trusted):**
   - Executes **zero agent Python code**.
   - Loads only `artifact.safetensors` + `manifest.json`, validates 100% coverage of all **96 required layers** (64 attention `nn.Linear` + 32 fused 3D `OlmoeExperts` tensors), leaves `lm_head` and all 16 `OlmoeTopKRouter` layers untouched in BF16 (**0 router false alarms**), uses official **OCP MX v1.0 Section 6.3** (`floor(log2(amax)) - 2`) scaling, and evaluates held-out masked PPL + **single-pass on-policy KL** over cached BF16-generated rollouts in **`1.64s – 2.42s`**.

---

## Quick Start (Standalone / Container-2 / Docker / `verifiers`)

- **Grader & Sandbox:** [env/grade.py](file:///Users/rishav/Desktop/seed/rl-quant/env/grade.py) | [env/sandbox_worker.py](file:///Users/rishav/Desktop/seed/rl-quant/env/sandbox_worker.py) | [env/grader.py](file:///Users/rishav/Desktop/seed/rl-quant/env/grader.py)
- **Task Variants (12 total: 10 fast + 2 optional large):** [env/tasks.json](file:///Users/rishav/Desktop/seed/rl-quant/env/tasks.json)
- **Calibration Matrix:** [env/calibration_matrix.json](file:///Users/rishav/Desktop/seed/rl-quant/env/calibration_matrix.json)
- **Security Regression Suite:** [env/test_security.py](file:///Users/rishav/Desktop/seed/rl-quant/env/test_security.py)
- **Verifiers Integration:** [env/verifiers_env.py](file:///Users/rishav/Desktop/seed/rl-quant/env/verifiers_env.py)
- **Schema & Container:** [schema.json](file:///Users/rishav/Desktop/seed/rl-quant/schema.json) | [Dockerfile](file:///Users/rishav/Desktop/seed/rl-quant/Dockerfile)
- **Buyer Evaluation Report:** [REPORT.md](file:///Users/rishav/Desktop/seed/rl-quant/REPORT.md)

```bash
# Run standalone two-process grading
python3 -m env.grade --task olmoe_mxfp4_g32_base --pipeline env/oracle_solution.py

# Run Container-2 pure-data grading on an exported artifact directory
python3 -m env.grade --task olmoe_mxfp4_g32_base --artifact-dir /path/to/artifact_dir

# Run Docker container
docker build -t rl-quant .
docker run --gpus all --rm rl-quant python3 -m env.grade --task olmoe_mxfp4_g32_base --pipeline env/oracle_solution.py
```

---

## 10/10 Variant Calibration (`OLMoE-1B-7B-0924`, RTX PRO 6000 Blackwell)

- **10/10 Oracle PASS (`reward = 1.0000`, `96/96` layers)**
- **10/10 True 3D RTN FAIL**
- **10/10 Starter FAIL (`MissingLayers`)**

| Task Variant | Format (`bpw`) | `τ_KL` | RTN KL (`Reward`) | Oracle KL (`Reward`) | KL Reduction | Eval Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `olmoe_mxfp4_g32_base` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`) | `0.0928` (`1.0000`) | `-34.47%` | `2.33s` |
| `olmoe_mxfp4_g32_strict_1t` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`) | `0.0928` (`1.0000`) | `-34.47%` | `2.35s` |
| `olmoe_mxfp4_g32_long48` | `mxfp4` (`4.25`) | `0.0944` | `0.1273` (`0.1935`) | `0.0766` (`1.0000`) | `-39.77%` | `2.37s` |
| `olmoe_mxfp4_g32_seed_code` | `mxfp4` (`4.25`) | `0.0483` | `0.0717` (`0.3111`) | `0.0357` (`1.0000`) | `-50.25%` | `2.16s` |
| `olmoe_mxfp4_g32_seed_math` | `mxfp4` (`4.25`) | `0.0974` | `0.1010` (`0.8333`) | `0.0955` (`1.0000`) | `-5.48%` | `2.35s` |
| `olmoe_nvfp4_g16_trap` | `nvfp4` (`4.50`) | `0.0578` | `0.0677` (`0.6098`) | `0.0525` (`1.0000`) | `-22.42%` | `2.42s` |
| `olmoe_mxfp4_g64_coarse` | `mxfp4_g64` (`4.125`) | `0.1103` | `0.1264` (`0.4481`) | `0.1016` (`1.0000`) | `-19.59%` | `2.33s` |
| `olmoe_w4a8_mxfp4_easy` | `w4a8_mxfp4` (`4.25`) | `0.0548` | `0.0602` (`0.7646`) | `0.0519` (`1.0000`) | `-13.71%` | `1.64s` |
| `olmoe_mxfp4_g32_disjoint` | `mxfp4` (`4.25`) | `0.0903` | `0.1035` (`0.5173`) | `0.0832` (`1.0000`) | `-19.55%` | `2.36s` |
| `olmoe_mxfp4_g32_low_calib` | `mxfp4` (`4.25`) | `0.1099` | `0.1416` (`0.2045`) | `0.0928` (`1.0000`) | `-34.47%` | `2.31s` |

---

## 6/6 Security Exploit Regression Suite (`env/test_security.py`)

| Exploit Test | v2.0 Result |
| :--- | :--- |
| `exploit_tls_spoof` | **BLOCKED** (`pass=False`, `_TLS` removed, weights forced to 4-bit RTN `KL=0.1416 > tau_kl=0.1099`) |
| `exploit_cancel_alarm_hang` | **BLOCKED** (`pass=False`, `reward=0.0`, parent `SIGKILL` after `5.0s`) |
| `exploit_missing_experts` | **BLOCKED** (`pass=False`, `reward=0.0`, `MissingLayers`) |
| `exploit_invalid_transform` | **BLOCKED** (`pass=False`, `reward=0.0`, non-bijective `permute` rejected) |
| `exploit_too_many_transforms` | **BLOCKED** (`pass=False`, `reward=0.0`, `5 > max_transforms=2`) |
| `exploit_steal_grader_memory` | **BLOCKED** (`pass=False`, 0 leaked grader modules/caches in Process 1, RTN `KL=0.1416 > tau_kl=0.1099`) |

---

## Historical v1 Frontier Model Rollouts (v1 Single-Process Baseline: 0 / 18 Pass)

The following frontier rollouts were run on the **v1 single-process benchmark** (`τ_KL = 5.0`, `75s` ceiling) and motivated the v2.0 two-process redesign:

- **OSS Models (3 models × 5 trials = 15 rollouts, `$2.72` total):** `0 / 15` pass (`DeepSeek-V4-Pro-0813`, `GLM-5.4`, `Kimi-K3.1-Pro`).
- **Closed Frontier (`openai/gpt-6.3-astra`, 3 rollouts):** `0 / 3` pass (multi-plane `4×4` and `6×6` residual-GEMM hacks caught by bit-budget/timeout).
