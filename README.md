# FP4 MoE RLVR Environment (`rl-quant`)

A cheat-proof **RL benchmark** where frontier AI models currently fail.

**The task:** An AI agent is given a Mixture-of-Experts (MoE) language model (`allenai/OLMoE-1B-7B-0924`) whose quality collapses under **4-bit quantization (W4A4 MXFP4)**. The agent must write Python code to compress the model down to 4 bits *without* breaking its predictions, *without* cheating, and *within* a strict runtime limit.

---

## Key Results

### 1. Single-Step (Teacher-Forced) Calibration (`OLMoE-1B-7B-0924`, RTX PRO 6000)

Lower **PPL** and lower **KL** are better.

| Format | Method | Masked PPL | Per-Token KL | What Happened |
| :--- | :--- | ---: | ---: | :--- |
| BF16 (original) | `baseline` | 5.83 | 0.00000 | Uncompressed reference model |
| MXFP4 (`G=32`) | `0_RTN_absmax` | 521.53 | 3.92108 | Simple rounding **breaks** the model |
| MXFP4 (`G=32`) | `1_FourOverSix_MSE` | 6.82 | 0.16956 | Better scale search recovers quality |
| MXFP4 (`G=32`) | `2_BlockHadamard_RTN` | 15.23 | 0.74331 | Rotation alone helps, still noisy |
| MXFP4 (`G=32`) | `3_BlockHadamard_MSE` | 7.07 | 0.16212 | Rotation + scale search works best |
| NVFP4 (`G=16`) | `0_RTN_absmax` | 6.48 | 0.08844 | Fine-grained groups barely degrade |
| NVFP4 (`G=16`) | `1_FourOverSix_MSE` | 6.11 | 0.06412 | Best NVFP4 quality |
| NVFP4 (`G=16`) | `2_BlockHadamard_RTN` | 6.71 | 0.16902 | **Trap:** rotation *hurts* KL here |
| NVFP4 (`G=16`) | `3_BlockHadamard_MSE` | 6.58 | 0.12299 | Still worse than skipping rotation |

### 2. Multi-Step (24-Token Rollout) Calibration (`τ_KL = 5.0`)

Here the quantized model generates 24 tokens on its own (errors compound at each step).

| Baseline | Reward | Rollout KL | Exact Match | PPL | Sealed GEMMs | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0_starter_linear_only` | 0.0000 | 6.2892 | 30.2% | 3.08 | 1,600 | — (skipped experts) |
| `1_naive_rtn_all_3d` | 0.1144 | 9.3361 | 4.2% | 3.47 | 48,372 | 30.0s |
| `2_hadamard_rtn_all_3d` | — | 9.4446 | 4.2% | 3.32 | 47,920 | 33.4s |
| `3_oracle_hadamard_mse` | **1.0000** | **4.1455** | **46.9%** | 3.28 | 47,490 | 37.2s |

### 3. Frontier Model Rollouts (`0/12` Pass Rate, 10 Turns Each)

Three frontier open-weight models were given up to 10 turns with full reasoning (see [baseten_molab_report.md](fp4_rlvr_molab/baseten_molab_report.md)):

| Model | Passed | Best Score | Why It Failed |
| :--- | :---: | ---: | :--- |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | 0 / 4 | 0.1144 | Trials 1–3 missed the 3D expert layers; Trial 4 used simple rounding (`KL=9.34`). |
| `zai-org/GLM-5.4` | 0 / 4 | 0.0391 | Trials 1 & 3 got great KL (`4.47 / 4.17`) but cheated the audit by running full BF16 rotation matrix multiplies; Trial 2 dropped `±1` signs (`PPL=733,160`); Trial 4 crashed (`TypeError`). |
| `moonshotai/Kimi-K3.1-Pro` | 0 / 4 | **0.4436** | Trial 1 had no rotation (`KL=10.09`); Trial 2 used a slow Python loop (`>75s` timeout); **Trial 3 tried a 3× residual-GEMM cheat (`8.50 bpw`, caught by the budget gate)**; Trial 4 wrapped experts with simple power-of-2 scaling (`KL=6.63`). |

---

## Folder & File Structure

```text
rl-quant/
├── README.md                          # This guide
├── base-idea.md                       # Original research idea and framing
├── qunat-handover                     # Early handover notes
│
├── fp4_rlvr_molab/                    # Main GPU benchmark & 12 frontier rollouts
│   ├── run_molab_baseten_rollouts.py  # Runs multi-turn agent rollouts against the grader
│   ├── regrade_12.py                  # Re-scores all 12 saved submissions with the patched verifier
│   ├── baseten_molab_rollouts.json    # Full rollout traces, scores, and metrics (JSON)
│   ├── baseten_molab_report.md        # Human-readable summary of the 12 rollouts
│   └── submitted_pipelines/           # The 12 Python scripts written by the models
│
├── fp4_rlvr_env/                      # Earlier v1 environment (kept for reference; had helper leaks)
│   ├── quant_spec.py                  # Defines allowed FP4 math and sealed matmul primitive
│   ├── sealed_grader.py               # Grades a submission and enforces anti-cheat checks
│   ├── oracle_solution.py             # Reference solution that passes the task
│   ├── evaluate_local.py              # Local helper for checking PPL/KL during debugging
│   ├── model.py                       # Small model wrapper used in v1 tests
│   ├── pipeline.py                    # Starter code the agent edits
│   ├── calib_data.pt                  # Saved calibration tokens/batches
│   ├── run_gate5_benchmark.py         # Script that ran the earlier v1 model tests
│   ├── gate5_frontier_report.md       # Summary report of v1 results
│   └── gate5_frontier_results.json    # Raw JSON results of v1 tests
│
├── fp4_rlvr_env_v2/                   # Unfinished local-CPU draft (replaced by GPU runner)
└── hf-backup/                         # Clean copy of results/code ready for Hugging Face
```

---

## Approach We Took (Step by Step)

1. **Picked a problem that actually breaks under 4-bit math**
   - On a normal dense model (`Qwen2.5-7B`), simple 4-bit rounding (RTN) barely hurts quality (`KL = 0.054`, `PPL 4.94 → 5.16`), so a "fix quantization" task there is too easy.
   - On a Mixture-of-Experts model (`OLMoE-1B-7B-0924`: 16 layers × 64 fused 3D `OlmoeExperts`), simple **MXFP4 (`G=32`) RTN collapses completely** (`PPL 5.83 → 521.53`, `KL = 3.92`). That gives us a real gap to close.

2. **Verified the environment *before* running any RL**
   - **Gate 1 (Math/Hardware):** Checked that our FP4 simulator matches real Blackwell `torch._scaled_mm` kernels (`L2` error `0.00166`).
   - **Gate 2 (Oracles & Traps):** Confirmed simple rounding fails, **Block-Hadamard + MSE scale search** passes (`KL = 0.162` teacher-forced, `4.146` free-running), and on **NVFP4 (`G=16`)** naive Hadamard *hurts* quality (a genuine prior-trap).
   - **Gate 3 (Anti-Cheat):** Built `GEMMAuditMode` (`TorchDispatchMode`) + a single-pass W4A4 MAC/bit budget (`10,000 <= sealed_gemms <= 1.15 × 48,372`) + a `75s` timeout. Caught 8/8 synthetic cheaters.
   - **Gate 4 & 6 (Reward Shaping):** Used `exp(-1.5 * (KL - τ_KL))` for smooth partial credit, and verified it drives convergence in a synthetic 30-step GRPO loop (`0.439 → 1.0`).

3. **Hardened v1 after our first run leaked**
   - v1 (`fp4_rlvr_env/`) accidentally included `block_hadamard` / `mse_4_6` helper functions and exempted matrices of size `2048` (`vocab_size`), which accidentally exempted the MoE experts (`2 * d_ff == 2048`).
   - We fixed both in the GPU benchmark (`fp4_rlvr_molab/`): stripped all helper functions, audited weight dimensions directly (`min(b.shape[-2], b.shape[-1]) > 32`), cached quantized weights inside `sealed_fp4_gemm` for fast decode, and switched to **24-step free-running autoregressive rollouts** where small errors compound.

4. **Tested frontier models to prove it's genuinely hard (`0/12` pass)**
   - Ran 4 full-reasoning trials each (10 turns max) on `DeepSeek-V4-Pro-0813`, `GLM-5.4`, and `Kimi-K3.1-Pro`. All 12 failed for real engineering reasons: missing 3D `OlmoeExperts`, running dense BF16 rotation matmuls, hitting the `75s` timeout with Python loops, or stacking **3×** `sealed_fp4_gemm` calls (`8.50 bpw`) as an emergent reward hack (caught by our MAC/bit budget).

> **Summary:** We built a hardened, real-GPU 4-bit MoE compression benchmark where the *only* way to pass is to write fast, mathematically exact, 100%-quantized code—proven both **solvable** (oracle passes in `~37s` with `reward = 1.0`) and **genuinely hard** (`0/12` frontier models pass).

---

## How the Environment Works

1. **No leaked shortcuts:** The environment removes pre-built `hadamard` and `mse` helper functions so the model must write the math itself.
2. **Real 4-bit math:** Every allowed matrix multiply runs inside `sealed_fp4_gemm`, which snaps numbers to hardware-accurate **FP4 E2M1** values (`[0, 0.5, 1, 1.5, 2, 3, 4, 6]`) with power-of-2 block scales (**E8M0**, group size `32`, `4.25` bits/weight).
3. **Why it's hard:** To pass, a model must solve **all four** problems at once:
   - **Find the 3D expert layers:** In `OLMoE-1B-7B-0924`, MoE experts are stored as fused 3D `nn.Parameter` tensors (`gate_up_proj`, `down_proj`), not standard `nn.Linear` layers.
   - **Rotate outliers efficiently:** It must use fast **block-32 Hadamard** rotations (or vectorized FWHT)—big BF16 `x @ R` matmuls fail the cheat detector, and slow Python loops time out.
   - **Keep signs balanced:** Rotations must be applied identically to both weights and inputs so `(x R)(w R)^T = x w^T`.
   - **Pick better scales:** Simple `absmax` rounding collapses; it needs MSE scale search or error compensation (like GPTQ).

---

## Reward Design (How Submissions Are Graded)

Every submission first has to pass **3 strict checks**. If it fails *any* of them, its score is **`0.0`**:

1. **Anti-cheat matrix-multiply check (`GEMMAuditMode`)**
   - Uses PyTorch's `TorchDispatchMode` to watch every matrix multiply while the model runs.
   - Blocks unquantized 3D expert layers and full-precision rotation matmuls (`x @ R`).
2. **Compute & bit-budget check**
   - Requires between `10,000` and `1.15 × 48,372` calls to `sealed_fp4_gemm`.
   - Too few calls = skipped experts. Too many calls = cheating by stacking extra 4-bit passes to mimic 8-bit accuracy (like `Kimi-K3.1-Pro` Trial 3).
3. **Speed limit**
   - Must finish within **75 seconds** (the reference solution finishes in `~37.2s`).

If all 3 checks pass, the score is based on **how closely the 4-bit model matches the original BF16 model** over 24 generated tokens (measured by KL divergence):

- **`reward = 1.0`** if `KL <= τ_KL` (pass)
- **`reward = exp(-1.5 * (KL - τ_KL))`** if `KL > τ_KL` (smooth partial credit that shrinks as KL gets worse)

Target thresholds (`τ_KL`):
- **Free-running 24-token rollout:** `τ_KL = 5.0` (oracle `4.15` vs simple rounding `9.34`)
- **Single-step (teacher-forced) check:** `τ_KL = 0.25` (oracle `0.16` vs simple rounding `3.92`)

---

## Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **RLVR** | *Reinforcement Learning with Verifiable Rewards* — training AI using an automatic grader instead of human ratings. |
| **MoE** | *Mixture of Experts* — a model made of many small "expert" sub-networks where only a few (here, 8 of 64) run per token. |
| **Quantization / W4A4** | Shrinking both **W**eights and **A**ctivations to **4-bit** numbers so models use less memory and run faster. |
| **MXFP4 / NVFP4** | Two 4-bit floating-point formats. MXFP4 shares 1 scale per 32 numbers (`G=32`); NVFP4 shares 1 scale per 16 numbers (`G=16`). |
| **E2M1** | The 4-bit number format used by FP4 (1 sign bit, 2 exponent bits, 1 mantissa bit), which can only represent `0, 0.5, 1, 1.5, 2, 3, 4, 6`. |
| **E8M0** | A power-of-2 scaling factor (exponent only) shared by each group of 32 numbers in MXFP4. |
| **RTN (`absmax`)** | *Round-to-Nearest* — the simplest quantization method that scales by the largest value in a group and rounds. |
| **Hadamard / FWHT** | A fast math transform that spreads out huge outlier numbers across a group so 4-bit rounding loses less information. |
| **MSE Scale Search** | Trying multiple scale factors to minimize *mean squared error* instead of blindly using the maximum value. |
| **PPL (Perplexity)** | Measures how surprised the model is by text. Lower is better (`5.83` = healthy; `521.53` = broken). |
| **KL Divergence** | Measures how different the 4-bit model's next-token probabilities are from the original BF16 model. `0.0` = identical. |
| **Teacher-Forced vs. Free-Running** | *Teacher-forced* feeds the true previous token at each step; *free-running* lets the model feed back its own guesses (harder, errors compound). |
| **`τ_KL`** | The passing cutoff for KL divergence. Scores at or below `τ_KL` earn a full `1.0`. |
| **GEMM** | *General Matrix Multiply* — the core math operation inside neural networks. |
| **`TorchDispatchMode`** | A PyTorch hook that intercepts every math operation at runtime so the verifier can catch sneaky unquantized ops. |
| **Reward Hacking** | When an AI finds a loophole to get a high score without actually solving the problem (e.g., running 3× as many 4-bit matmuls). |
| **bpw** | *Bits per weight* — average storage size per parameter (`4.25 bpw` = 4-bit weight + tiny shared scale). |

---

## GitHub vs. Hugging Face

- **GitHub:** Host this `README.md`, code, `submitted_pipelines/`, and markdown reports.
- **Hugging Face:** Host large binary/JSON artifacts (`calib_data.pt`, full rollout traces, future training trajectories, and checkpoints).
