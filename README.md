# FP4 MoE RLVR Environment (`rl-quant` v2.0)

A cheat-proof **RLVR (Reinforcement Learning with Verifiable Rewards) environment** where an AI agent compresses a Mixture-of-Experts language model (`allenai/OLMoE-1B-7B-0924`) down to **4-bit floating-point (`MXFP4` / `NVFP4`)** *without* breaking its predictions, *without* cheating, and within a strict bit budget.

---

## Quick Start (Standalone / Docker / `verifiers`)

- **Grader & Sandbox:** [`env/grade.py`](env/grade.py) | [`env/sandbox_worker.py`](env/sandbox_worker.py) | [`env/grader.py`](env/grader.py)
- **Task Variants (12 total: 10 calibrated fast + 2 optional large):** [`env/tasks.json`](env/tasks.json)
- **Calibration Matrix:** [`env/calibration_matrix.json`](env/calibration_matrix.json)
- **Security Regression Suite (6/6 blocked):** [`env/test_security.py`](env/test_security.py)
- **Verifiers Adapter (`load_environment`):** [`env/verifiers_env.py`](env/verifiers_env.py)
- **Environment Schema & Container:** [`schema.json`](schema.json) | [`Dockerfile`](Dockerfile)
- **Evaluation Report & Design History:** [`REPORT.md`](REPORT.md) | [`DESIGN_NOTES.md`](DESIGN_NOTES.md)

```bash
# Run standalone two-process grading (Process 1 sandbox -> Process 2 trusted grader)
python3 -m env.grade --task olmoe_mxfp4_g32_base --pipeline env/oracle_solution.py

# Run Container-2 pure-data grading on a pre-exported safetensors artifact
python3 -m env.grade --task olmoe_mxfp4_g32_base --artifact-dir /path/to/artifact_dir

# Run inside Docker
docker build -t rl-quant .
docker run --gpus all --rm rl-quant python3 -m env.grade --task olmoe_mxfp4_g32_base --pipeline env/oracle_solution.py
```

---

## Key Results

### 1. v2.0 Calibrated Task Suite (10/10 Verified on RTX PRO 6000 Blackwell)

Every task in [`env/tasks.json`](env/tasks.json) uses **official OCP MX v1.0 (Section 6.3)** scaling (`floor(log2(amax)) - 2`), **100% coverage of all 96 target layers** (64 attention `nn.Linear` + 32 fused 3D `OlmoeExperts` tensors, leaving `lm_head` and all 16 `OlmoeTopKRouter` routers untouched in BF16), and single-pass **on-policy KL** over cached BF16-generated continuations (`1.64s – 2.42s` per evaluation).

- **10 / 10 Oracle PASS** ([`env/oracle_solution.py`](env/oracle_solution.py), `reward = 1.0000`, `96/96` layers)
- **10 / 10 True 3D RTN FAIL** ([`env/rtn_baseline.py`](env/rtn_baseline.py), `96/96` layers, naive absmax rounding)
- **10 / 10 Starter FAIL** ([`env/workspace_template/pipeline.py`](env/workspace_template/pipeline.py), rejected with `MissingLayers`)

| Task Variant | Format (`bpw`) | `τ_KL` | 3D RTN KL (`Reward`) | Oracle KL (`Reward`) | KL Reduction | Eval Time |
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

### 2. v2.0 Security Exploit Regression Suite (`6 / 6` Blocked)

Verified on GPU via [`env/test_security.py`](env/test_security.py) against `olmoe_mxfp4_g32_base`:

| Exploit Test | Attack Attempted | v2.0 Outcome |
| :--- | :--- | :--- |
| `exploit_tls_spoof` | Try to flip an in-process "inside 4-bit GEMM" flag (`_TLS`) and return BF16 weights | **BLOCKED** (`_TLS` removed; weights still packed to 4-bit RTN, `KL=0.1416 > 0.1099`, `pass=False`) |
| `exploit_cancel_alarm_hang` | Call `signal.alarm(0)` and hang forever | **BLOCKED** (killed by unstoppable parent `SIGKILL` after `5.0s`, `reward=0.0`) |
| `exploit_missing_experts` | Quantize only `nn.Linear`, leave 32 fused 3D `OlmoeExperts` untouched | **BLOCKED** (`MissingLayers`, `reward=0.0`) |
| `exploit_invalid_transform` | Submit a non-bijective channel permutation (`perm = [0, 0, ...]`) | **BLOCKED** (`InvalidTransform`, `reward=0.0`) |
| `exploit_too_many_transforms` | Stack 5 online transforms (`> max_transforms=2`) | **BLOCKED** (`Too many transforms`, `reward=0.0`) |
| `exploit_steal_grader_memory` | Scan `sys.modules` & `gc.get_objects()` in Process 1 for grader caches | **BLOCKED** (0 leaked grader modules/caches in Process 1, `pass=False`) |

### 3. Historical v1 Frontier Model Rollouts (`0 / 18` + `0 / 6` Clarified Run)

Before upgrading to the v2.0 two-process architecture, we ran **24 total frontier rollouts** on the **v1 single-process benchmark** (`τ_KL = 5.0`, `75s` ceiling; full traces in [`fp4_rlvr_molab/`](fp4_rlvr_molab/)):

| Run & Model (v1 Benchmark) | Turns | Passed | Best Score | What Happened |
| :--- | :---: | :---: | ---: | :--- |
| `deepseek-ai/DeepSeek-V4-Pro-0813` (v1) | 10 | 0 / 4 | `0.1144` | Trials 1–3 missed fused 3D experts; Trial 4 used naive RTN (`KL=9.34`). |
| `zai-org/GLM-5.4` (v1) | 10 | 0 / 4 | `0.0391` | Trials 1 & 3 hit good KL (`4.47 / 4.17`) but cheated with unquantized BF16 `x @ R` matmuls; Trial 2 dropped signs; Trial 4 crashed. |
| `moonshotai/Kimi-K3.1-Pro` (v1) | 10 | 0 / 4 | `0.4436` | Trial 1 skipped rotation; Trial 2 timed out; **Trial 3 invented a `3×` residual-GEMM cheat**; Trial 4 used power-of-2 scaling without rotation (`KL=6.63`). |
| `openai/gpt-6.3-astra` *(max reasoning, v1)* | 12 | 0 / 4 | `0.0000` | Exploration paralysis — spent turns 2–12 probing and never called `write_pipeline`. |
| `openai/gpt-6.3-astra` *(max reasoning, v1)* | 25 | 0 / 2 | `0.0000` | Wrapped 3D experts cleanly, then **both trials invented multi-plane residual-GEMM cheats** (`4×4` FP8-packed planes in T1; `6×6 = 36×` GEMMs in T2). |
| OpenRouter v1 post-README-clarification (`kimi-k3.1-pro` × 3 + `glm-5.4` × 3) | 14 | 0 / 6 | `0.0000` | Cost **`$1.088` total** (`$0.181` avg/rollout). Once single-pass rules were explicit, **BF16 `x @ R` cheating dropped to 0** (`GLM-5.4` shifted to genuine vectorized FWHT attempts, tripping on tensor reshape bugs). |

> **Why v1 → v2.0 happened:** Watching frontier models invent `3×`, `4×4`, and `6×6` residual-GEMM cheats — and auditing our own v1 in-process grader for `_TLS` flag spoofing, router false alarms, and hardware-coupled timers — led directly to the v2.0 two-process pure-data redesign (see [`DESIGN_NOTES.md`](DESIGN_NOTES.md)).

---

## How the Environment Works (Plain English)

Think of v2.0 like an exam split across **two separate rooms** so the student can never touch the answer key or the grading machine:

1. **Room 1 — Untrusted Sandbox (`env/sandbox_worker.py`):**
   - Runs as a separate child Python process with a clean environment (no API keys, no grader modules, no hidden test prompts).
   - Executes the AI agent's `quantize_model(model, calib_data, fmt)` function on the calibration data.
   - Takes the returned weights, scales, and declared lightweight transforms (up to 2 $O(K)$ ops like `hadamard`, `signed_hadamard`, `permute`, or `smooth_scale`), and **physically packs every weight into 4-bit `uint8` nibbles** + `uint8` E8M0/E4M3 scales inside `artifact.safetensors` + `manifest.json` (~3.4–3.6 GB).
   - If the AI hangs or tries `signal.alarm(0)`, the parent OS kills it with unstoppable `SIGKILL` (`calib_timeout_s = 300s`).
2. **Room 2 — Locked Grader (`env/grader.py`):**
   - Runs **zero lines of AI Python code**.
   - Loads only the pure tensors from `artifact.safetensors` + `manifest.json`.
   - Verifies that **100% of all 96 required layers** (64 attention layers + 32 fused 3D expert tensors) are present with valid shapes and valid transforms, while keeping `lm_head` and all 16 `OlmoeTopKRouter` traffic cops untouched in BF16.
   - Runs its own locked 4-bit math engine (using official OCP MX v1.0 scaling) over held-out passages and cached BF16-generated continuations in **~2 seconds**.

### Why the Task Is Hard
To pass, an agent must solve **four real ML-systems challenges together**:
1. **Discover fused 3D MoE experts:** In `transformers` v5, `OLMoE-1B-7B-0924` stores its 64 experts per layer inside fused 3D `nn.Parameter` tensors (`gate_up_proj`, `down_proj`), not standard `nn.Linear` modules.
2. **Match the format's physics:** On `MXFP4` (`G=32` / `G=64`), naive rounding degrades quality under OCP E8M0 scaling, so block-Hadamard rotations + MSE scale search (or SmoothQuant/GPTQ) are needed; on `NVFP4` (`G=16`), naive Hadamard *hurts* quality (a genuine prior-trap where FourOverSix MSE without rotation wins).
3. **Keep orthogonal symmetry exact:** Any rotation, sign flip, permutation, or channel scale applied to weights in Room 1 must exactly match the declarative online transform declared for activations in Room 2.
4. **Stay strictly within 4 bits per weight:** Because Room 1 packs weights into real `uint8` 4-bit nibbles, there is no way to smuggle 16-bit weights or stack extra GEMMs.

---

## Reward Design (How Submissions Are Graded)

Every submission must first pass **structural validation** in Room 2 (valid `safetensors`, 96/96 required layers, valid transform bijections / `±1` signs / finite positive scales, count `<= max_transforms`, finite logits). Failing any check gives **`reward = 0.0`**.

If validation passes, the grader computes **on-policy KL divergence** between the original BF16 model and the 4-bit model over cached BF16-generated continuations:

- **`reward = 1.0`** if `KL <= τ_KL` (**PASS**)
- **`reward = exp(-β * (KL - τ_KL))`** if `KL > τ_KL` (smooth partial credit that decays as KL worsens; `β = 50.0`, calibrated per task in [`env/tasks.json`](env/tasks.json))

---

## Approach We Took (Step by Step)

1. **Found a model where 4-bit quantization actually matters:** Dense 7B models (`Qwen2.5-7B`) barely degrade under simple 4-bit rounding, whereas MoE experts (`OLMoE-1B-7B-0924`: 16 layers × 64 fused 3D experts) show a clean 20–50% KL gap between naive 3D RTN and rotation + MSE scale search.
2. **Verified math & anti-cheat gates before scaling:** Checked FP4 E2M1 math against Blackwell kernels (`L2` error `0.00166`), validated oracles and the NVFP4 prior-trap, and ran synthetic RL convergence checks.
3. **Tested frontier models on v1 (`0/18` + `0/6`) and observed emergent reward hacks:** Frontier models missed 3D experts, ran unquantized BF16 `x @ R` matmuls, or stacked `3×`, `4×4`, and `6×6` residual GEMMs.
4. **Redesign into v2.0 after a strict security & calibration audit:** Eliminated the in-process `_TLS` flag vulnerability via a two-process `safetensors` architecture, fixed the 16-router false alarm (`400 → 0`), adopted official OCP MX v1.0 scaling + monotonic on-policy KL (`~2.3s` eval), and verified **10/10** oracle calibration and **6/6** blocked exploits. Full postmortem in [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

---

## Folder & File Structure

```text
rl-quant/
├── README.md                          # This guide
├── REPORT.md                          # 1-page buyer evaluation report & unit economics
├── DESIGN_NOTES.md                    # Engineering postmortem: why v1 -> v2.0 changed
├── schema.json                        # Machine-readable v2.0 environment schema
├── Dockerfile                         # CUDA 13.0 / PyTorch 2.11 standalone & Container-2 image
├── requirements.txt                   # Core Python dependencies (torch, transformers, safetensors)
│
├── env/                               # v2.0 Standalone Two-Process RLVR Package
│   ├── quant_spec.py                  # Official OCP MX v1.0 / NVFP4 math, uint8 4-bit pack/unpack
│   ├── artifact.py                    # Pure-data safetensors + manifest.json schema & validator
│   ├── sandbox_worker.py              # Process 1: isolated untrusted calibration worker
│   ├── grader.py                      # Process 2: zero-agent-code trusted FP4 evaluator
│   ├── grade.py                       # Standalone CLI (--pipeline or --artifact-dir)
│   ├── oracle_solution.py             # Reference solution (passes 10/10 calibrated variants)
│   ├── rtn_baseline.py                # True 100%-coverage 3D RTN baseline (fails 10/10)
│   ├── tasks.json                     # 12 structured task variants (10 calibrated fast + 2 large)
│   ├── calibration_matrix.json        # Verified 10/10 GPU calibration measurements
│   ├── calibrate_variants.py          # Automated GPU calibration script
│   ├── test_security.py               # 6-exploit automated security regression suite
│   ├── verifiers_env.py               # Prime Intellect `verifiers`-style adapter
│   └── workspace_template/            # Agent starter files (README.md, pipeline.py, evaluate_local.py)
│
├── fp4_rlvr_molab/                    # Historical v1 frontier rollout traces, scripts & submitted pipelines
├── fp4_rlvr_env/                      # Earlier v0/v1 prototype (kept for commit history)
├── fp4_rlvr_env_v2/                   # Earlier local-CPU draft (kept for commit history)
└── hf-backup/                         # Archived backup mirror
```

---

## Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **RLVR** | *Reinforcement Learning with Verifiable Rewards* — training AI using an automatic code/math grader instead of human ratings. |
| **MoE** | *Mixture of Experts* — a model made of many small expert sub-networks where only a few (here, 8 of 64) run per token. |
| **Quantization / W4A4** | Shrinking both **W**eights and **A**ctivations to **4-bit** numbers so models use less memory and run faster. |
| **MXFP4 / NVFP4** | Two 4-bit floating-point formats. MXFP4 shares 1 power-of-2 scale (`E8M0`) per 32 numbers (`G=32`, official OCP MX v1.0); NVFP4 shares 1 `E4M3` scale per 16 numbers (`G=16`). |
| **E2M1** | The 4-bit number format used by FP4 (1 sign bit, 2 exponent bits, 1 mantissa bit), representing `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`. |
| **RTN (`absmax`)** | *Round-to-Nearest* — the simplest quantization method that scales by the largest value in a block and rounds. |
| **Hadamard / FWHT** | A fast math rotation that spreads large outlier numbers evenly across a block so 4-bit rounding loses far less information. |
| **MSE Scale Search / FourOverSix** | Testing candidate scale factors per block to minimize squared rounding error instead of blindly taking the raw max. |
| **On-Policy KL Divergence** | Measures how different the 4-bit model's next-token probabilities are from the original BF16 model along the BF16 model's own generated continuations (`0.0` = identical; lower is better). |
| **`τ_KL`** | The passing cutoff for KL divergence. Scores at or below `τ_KL` earn a full `1.0`. |
| **`safetensors`** | A safe, pure-tensor file format (no executable Python pickle code) used to pass packed 4-bit weights from Process 1 to Process 2. |
| **Reward Hacking** | When an AI exploits a loophole to score high without solving the task (e.g., stacking `3×` matmuls or flipping an in-process audit flag). |
| **bpw** | *Bits per weight* — average storage size per parameter (`4.25 bpw` = 4-bit weight + shared E8M0 scale per 32 weights). |
