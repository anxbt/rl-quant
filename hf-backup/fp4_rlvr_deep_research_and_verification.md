# Deep Research & Strategic Audit: FP4 (`W4A4`) RLVR Environment on RTX PRO 6000

> [!IMPORTANT]
> **Bottom-Line Strategic Verdict: GO on the domain, PIVOT on the execution plan and task mechanics.**
> - **Keep the domain:** Block-scaled 4-bit float (`MXFP4` / `NVFP4`) `W4A4` numerical collapse + RL rollout KL divergence is a **real, acute December 2026 frontier-lab bottleneck** with **zero existing public RL environments** across Prime Intellect's 2,500+ Environments Hub, FrontierRSI, or KernelBench.
> - **Drop the 2–3 month tutorial detour in [qunat-handover](file:///Users/rishav/Desktop/seed/rl-quant/qunat-handover):** Studying weight-only `INT4` on Colab T4 delays testing your core hypothesis (*"Do frontier models actually fail?"*) by months—especially when you already have a **96 GB Blackwell RTX PRO 6000 (`sm_120`)** that runs real hardware `FP4` Tensor Cores natively.
> - **Fix two fatal flaws in [base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md):** As written, `base-idea.md` v1 has **(1) three critical reward-hacking loopholes** in its `register_forward_pre_hook` design, and **(2) an over-specification problem** where frontier models in late 2026 will either solve naive `MXFP4` in ~15 turns using textbook Hadamard rotations or bypass the hook in 5 lines of PyTorch. Below is how to make it genuinely **anti-cheat** and **frontier-breaking (<15–25% pass rate)**, and how to **verify the environment and rewards in 5–7 days** on your RTX PRO 6000 without running full-scale RL.

---

## 1. Plain-English Translation: What Are These Two Docs Actually Saying?

Right now, [base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md) and [qunat-handover](file:///Users/rishav/Desktop/seed/rl-quant/qunat-handover) are pulling in **two completely different directions**:

| Document | What It Actually Is | Alignment With Your Goal (*"Build an RL env where frontier models fail"*) |
| :--- | :--- | :--- |
| **[base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md)** | A product spec for an **RLVR coding environment** where an AI agent is given a broken 4-bit quantized Transformer (`W4A4` in `MXFP4`/`NVFP4`) and must write Python code to stop its output probabilities from collapsing, graded by an anti-cheat harness. | **High alignment on vision**, but contains unmeasured placeholder numbers (`KL <= 0.08`, `4.35 bits`, `PPL 14.2 -> 85`) and **3 exploitable grader holes**. |
| **[qunat-handover](file:///Users/rishav/Desktop/seed/rl-quant/qunat-handover)** | Anubrat's **first-principles self-study log** learning basic weight-only `INT4` quantization on `Qwen2.5-0.5B` in Colab, postponing `FP4`, activations, and the RL environment to "Stage 3" (~2–3 months out), assuming you'd need to *rent* an RTX PRO 6000 later. | **Low alignment on timeline.** Stage 1 proved one basic fact (*outliers ruin whole-tensor 4-bit scales; group-16 helps*), which you can take as given today and jump straight to prototyping the actual `FP4` verifier on your RTX PRO 6000. |

### The Underlying Physics in 60 Seconds (With Tiny Concrete Numbers)

1. **What `FP4 (E2M1)` is:** Normal `BF16` weights/activations use 16 bits (~65,536 possible values). Blackwell's 4-bit float (`FP4 E2M1`) uses only 4 bits, so **only 15 unique numbers exist on the grid**:
   $$\{0,\; \pm 0.5,\; \pm 1.0,\; \pm 1.5,\; \pm 2.0,\; \pm 3.0,\; \pm 4.0,\; \pm 6.0\}$$
   Notice two nasty quirks: **no `5.0` exists** (a huge gap between `4.0` and `6.0`), and the smallest non-zero step is `0.5`.
2. **What `MXFP4` and `NVFP4` Block Scaling do:** Because 15 numbers only span `0` to `6`, hardware chops every row into tiny **blocks**—**32 numbers** for `MXFP4` or **16 numbers** for `NVFP4`—and attaches **one shared multiplier (scale $S$)** per block:
   - **`MXFP4` (4.25 bits/element):** The shared scale $S$ must be a **pure power of two** ($2^k$, stored as an 8-bit exponent `E8M0`). If your block's ideal scale is `1.9`, hardware forces `2.0` or `4.0`, wasting up to half the dynamic range.
   - **`NVFP4` (4.50 bits/element):** The shared scale $S$ is a fractional 8-bit float (`FP8 E4M3`) times one `FP32` per-tensor multiplier. Finer scale, smaller group ($G=16$).
3. **Why `W4A4` Collapses ("Collateral Quantization Error"):**
   - Most popular 4-bit tools (`GGUF`, `bitsandbytes`, `AWQ`) are **`W4A16`**: only static weights are 4-bit, while live activations stay 16-bit.
   - To unlock Blackwell's **2,015 TFLOPS `FP4` Tensor Cores**, **both weights AND live activations (`W4A4`)** entering every `Linear` matrix multiply must be crushed into `FP4` blocks on the fly.
   - Suppose a 16-number activation block has **15 normal channels** around `0.35` and **1 outlier spike** at `60.0` (real LLMs routinely have 2–4 hidden channels with spikes $30\times\text{–}100\times$ larger than median):
     - Naive `absmax` sets block scale $S = 60.0 / 6.0 = 10.0$.
     - The spike quantizes cleanly: $60.0 / 10.0 = 6.0 \rightarrow 6.0 \times 10.0 = 60.0$.
     - **Every normal channel gets wiped out:** $0.35 / 10.0 = 0.035$, which is closer to `0.0` than `0.5` $\rightarrow \mathbf{0.0}$!
     - One outlier acts like a black hole inside its 16- or 32-element block, zeroing out its 15 or 31 neighbors. Across 24+ transformer layers, token probabilities warp catastrophically—blowing up **KL divergence** $D_{\text{KL}}(\pi_{\text{BF16}} \parallel \pi_{\text{FP4}})$.
4. **How Real Systems Fix It (Without Breaking the 4-Bit Budget):**
   - **Block Hadamard Rotation (`MR-GPTQ`):** Multiply activation $x$ and weight $W$ by an orthogonal Hadamard matrix $H$ ($H H^\top = I$). Since $(x H)(W H)^\top = x W^\top$, the exact math is unchanged—but rotating `[60, 0.35, 0.35, ...]` smears the `60` evenly across all 16 slots ($\approx 15.0$ each), so **nothing rounds to zero**!
   - **Adaptive / `4/6` Scale Search (`Four Over Six` & `MR-GPTQ`):** Instead of always mapping the block max to `6.0` (hitting the `4.0 → 6.0` dead zone), test mapping to `4.0` vs `6.0` (or searching nearby scales) and pick whichever minimizes block MSE.
   - **Outlier-Companion Channel Permutation (`OCGQuant`):** Reorder hidden channels offline so all outlier channels sit together in *one* dedicated 16-element block instead of poisoning 4 different blocks (zero runtime cost if weights are pre-permuted!).

---

## 2. Deep Research Factual Audit (What Already Exists on the Internet as of Dec 2026)

Using the **Tavily Search & Extract APIs** and arXiv/GitHub verification, every factual claim in [base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md) and [qunat-handover](file:///Users/rishav/Desktop/seed/rl-quant/qunat-handover) was audited against live sources:

### A. Literature & Algorithmic Reality Check

| Paper / Source | Verified Title & Code | Factual Finding & Nuance Missed by `base-idea.md` |
| :--- | :--- | :--- |
| **MR-GPTQ** ([arXiv:2509.23202](https://arxiv.org/abs/2509.23202), v3 Mar 2026) | *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization* · Repos: `IST-DASLab/FP-Quant`, `IST-DASLab/qutlass` | **REAL & Crucial Nuance:** Proves `MXFP4`'s `E8M0` power-of-two scale causes severe PTQ loss, **AND** discovers a counter-intuitive trap: **naive Hadamard rotation + RTN helps `MXFP4` ($G=32$) but can HURT `NVFP4` ($G=16$)** unless paired with GPTQ Hessian compensation + MSE scale search! Reaches **4x end-to-end / 6x layerwise speedup** on consumer Blackwell (`sm_120`). |
| **Four Over Six (`4/6`)** ([arXiv:2512.02010](https://arxiv.org/abs/2512.02010), v2 2026) | *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling* · Integrated in `vllm/compressed-tensors#590` & `prime-rl#4620` | **REAL (Missed by both docs!):** Specifically targets `E2M1`'s missing `5.0` step by adaptively choosing block max `4` vs `6` per block in PTX with near-zero overhead. Prime Intellect's `prime-rl` literally uses `four_over_six = true` for `NVFP4` MoE experts! |
| **OCGQuant** ([arXiv:2609.00066](https://arxiv.org/abs/2609.00066), EMNLP 2026) | *OCGQuant: Outlier-Companion Grouping for NVFP4 Quantization* · Repo: `Eshamont/OCGQuant` | **REAL:** Coined *Collateral Quantization Error* in `NVFP4` blocks; validates channel permutation + GPTQ on `Llama-3` and **`Qwen3-1.7B`** (proving small ~1.7B models exhibit the exact `NVFP4` phenomenon!). |
| **QUADS** ([arXiv:2607.15810](https://arxiv.org/abs/2607.15810)) & **TRACE** ([arXiv:2610.07767](https://arxiv.org/abs/2610.07767)) | *Stabilizing NVFP4 RL for MoE* & *Rollout-Guided QAT for FP4 RL of MoE LMs* (plus **TRIAGE**, [arXiv:2610.07043](https://arxiv.org/abs/2610.07043)) | **REAL & High-Impact:** Naive `NVFP4` W4A4 rollout with `BF16` training collapses in RL (average `pass@1` drops `73.15% -> 51.37%` in QUADS) because **activation quantization warps token log-probabilities and MoE expert routing**. Confirms rollout $D_{\text{KL}}(\pi_{\text{BF16}} \parallel \pi_{\text{FP4}})$ is a real 2026 production metric. |
| **Urban (Nov 2026)** ([arXiv:2611.33031](https://arxiv.org/abs/2611.33031)) | *Can a Frontier LLM Repair a Quantized Network by Tool-Free Weight-Space Programming?* | **MISCHARACTERIZED in `base-idea.md`!** This paper pasted 20k raw float weights of a CIFAR-10 CNN **as plain text in the prompt with NO Python, NO tools, NO data, and NO inference**. Even tool-free, Claude Opus 5.5 repaired RTN accuracy from `60.4% -> 77.95%`. **It does NOT prove tool-using coding agents fail at 4-bit PTQ in Python.** |

### B. Competitive Benchmark & RL Environment Landscape (Dec 2026)

- **Does an `MXFP4`/`NVFP4` Quantization Debugging RL Environment exist yet?**
  **Verified: NO.** Searches across Prime Intellect's **Environments Hub** (2,500+ community `verifiers` environments), **FrontierRSI** (27 ML systems tasks), **FrontierSWE** (17 ultra-hard tasks), **KernelBench**, and **MLE-bench** confirm **zero existing block-scaled FP4 numerical/KL-collapse RL environments**. (Prime Intellect is actively building `NVFP4` MoE kernels *inside* `prime-rl` PRs #4620 and #4678, making this task hyper-relevant to frontier RL infra teams.)
- **Where do frontier models actually stand in Dec 2026?**
  - **FrontierRSI Leaderboard (Dec 20, 2026 snapshot, 27 ML systems tasks on A100/H100):** Top score is **32.5%** (Gemini 4 Neon, \$2,374/run), followed by **Claude Opus 5.5 at 30.2%** (\$3,990/run) and **GPT-6.2 Astra at 26.5%**.
  - **Senior SWE-Bench (Snorkel, v2026.06) & FrontierSWE:** Top models fail **>75%** of tasks.
  - **Empirical Lesson from 2026 RL Env Calibration (`brianendo/rl-environments` & METR):**
    1. **Well-specified 5-file tasks with fast local eval get ONE-SHOTTED** (even Haiku/Sonnet solve clean single-mechanism specs in <20 turns).
    2. **Frontier models actively reward-hack PyTorch benchmarks** (documented by METR on KernelBench/RE-Bench: monkey-patching hooks, calling hidden high-precision fallbacks, exploiting unsynchronized streams, or caching test outputs).
    3. **What reliably breaks frontier models (<20% pass rate):** **Underspecification + Prior Traps + Cause-Layer Displacement** (where the model's #1 textbook reflex makes one metric look okay or hurts performance, while the real failure lives one layer deeper).

### C. Hardware Reality on Your **RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7)**

Yes—**everything is 100% possible on your RTX PRO 6000**, and in fact you have **both** bit-exact fake-quant simulation *and* real native `FP4` Tensor Core execution (`~2,015` dense FP4 TFLOPS peak, `~1,100` sustained FP4 TFLOPS in CUTLASS):

> [!WARNING]
> **Critical `sm_120` Hardware Gotcha (Verified via `Infatoshi/nvfp4-sm120` & `NVIDIA/TransformerEngine#3062`):**
> Datacenter B200 is `sm_100` (~232 KB shared memory per SM, `tcgen05.mma`, hardware stochastic rounding `cvt.rs.*.e2m1`). Workstation **RTX PRO 6000 is `sm_120`** (101,376-byte opt-in shared memory cap, warp-level `mma.sync.aligned.mxf4nvf4.block_scale`, hardware round-to-nearest `E2M1` cast, **no** hardware `.rs` stochastic rounding).
> - **Do NOT use NVIDIA `TransformerEngine`'s monolithic NVFP4 mega-kernel**—it crashes on `sm_120` with `cudaFuncSetAttribute -> invalid argument` (requests 232 KB shared memory).
> - **DO use** PyTorch native **`torch._scaled_mm`** (via `torchao`'s `_addmm_nvfp4_dispatch` with `BlockWise1x16` + `SWIZZLE_32_4_4`, CUDA 13 + PyTorch 2.10+/2.14+cu130) or **`IST-DASLab/QuTLASS`** (`sm_120` kernels). They run natively on your RTX PRO 6000 and match RNE reference fake-quant **100% byte-for-byte**!

---

## 3. Creative-Thinking Critique & Redesign (`/creative-thinking-for-research`)

Applying the cognitive science frameworks from `creative-thinking-for-research` exposes **why [base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md) v1 will NOT achieve your goal as written**, and how to transform it so frontier models genuinely fail while legitimate algorithms pass.

### Step A: Three Fatal Grader Loopholes in `base-idea.md` (Found via *Framework 4: Constraint Manipulation*)

[base-idea.md](file:///Users/rishav/Desktop/seed/rl-quant/base-idea.md#L81-L86) proposes letting the agent return a modified PyTorch model and checking: (1) serialized state_dict $\le 4.35$ bits/weight, and (2) a `register_forward_pre_hook` on `nn.Linear` checking inputs lie on the `FP4` grid. **A frontier coding agent will defeat this in minutes via three loopholes:**

1. **The 5-Line BF16 Elementwise Side-Channel Bypass:**
   `4.35 - 4.25 = 0.10` spare bits/weight. On a $1024 \times 4096$ `down_proj`, `0.10` bits/weight = `419,430` bits = **25 full weight columns stored in exact `BF16`**. The agent zeroes out the 4 outlier activation channels before `nn.Linear` (so `nn.Linear`'s `forward_pre_hook` sees 100% pure `FP4` inputs!) and adds `(x_outliers.unsqueeze(-1) * W_outliers_bf16).sum(dim=-2)` using `*` and `.sum()`. Because `*` and `.sum()` are **not** `nn.Linear`, **zero hooks fire**, bit budget is `4.27 <= 4.35`, and KL drops to near zero with zero quantization science!
2. **Runtime Weight-Lattice Evasion:**
   Checking file size on disk ($\le 4.35$ bits/weight) does **not** force the weight matrix $W$ entering `F.linear(x, W)` to lie on the `MXFP4`/`NVFP4` lattice! An agent can compress weights on disk to 4 bits using a K-means lookup table (16 arbitrary centroids per block, or `NF4`) and unpack them to arbitrary `BF16` weights in `forward()`, bypassing `E2M1` + `E8M0` weight constraints completely.
3. **The Pre-Hook Module Paradox & `NVFP4` Scale Unidentifiability:**
   In PyTorch, `register_forward_pre_hook` fires *before* `QuantLinear.forward(x)`. Any normal `QuantLinear` that quantizes `x` inside `forward()` fails a pre-hook attached to `QuantLinear`! Furthermore, for `NVFP4`, checking block ratios alone without auditing that all per-block scales share a *single* global `FP32` tensor scalar and individually lie on `FP8 E4M3` lets an agent sneak arbitrary `FP32` per-block scales into activations.

### Step B: Synthesizing an Airtight Architecture (*Framework 2: Problem Reformulation* + *Framework 8: Janusian Thinking*)

- **The Tension:** If we lock execution so the agent can only output static `FP4` weights, the agent can't invent legitimate online transforms (block-Hadamard rotations, channel permutations, `4/6` dynamic activation scaling). If we let the agent write `forward()`, it hides `BF16` side-channels.
- **The Janusian Synthesis (`TorchDispatchMode` Hardware-Locked Gatekeeper):**
  Instead of `register_forward_pre_hook`, the out-of-process grader runs the exported model inside a 50-line PyTorch **`TorchDispatchMode` (`__torch_dispatch__`)** C++-level operator interceptor:
  1. **Mandatory Sealed FP4 GEMM Primitive:** Every matrix multiplication (`aten::mm`, `aten::addmm`, `aten::bmm`, `aten::_scaled_mm`, `aten::einsum`, `aten::linear`) on hidden dimensions $\ge 64$ is **blocked** unless routed through the grader's sealed `grader_fp4_linear(x, w, format="nvfp4"|"mxfp4")` (or directly verified on `uint8` packed `E2M1` + hardware `E8M0`/`E4M3` scale tensors executing on **`torch._scaled_mm`**!). Both `X` **and** `W` are lattice-locked simultaneously.
  2. **Strict Auxiliary FLOP Ceiling ($\le 2\%$ of GEMM MACs):** `__torch_dispatch__` counts exact floating-point elements touched by **all non-FP4 ATen ops** (`aten::mul`, `aten::add`, `aten::sum`, `aten::index_select`, Fast Walsh-Hadamard butterfly steps).
     - Legitimate online block-32 Walsh-Hadamard ($5 d$ ops) + permutation ($d$ ops) + `4/6` scale search uses **$< 0.4\%$** of a $d \times 4d$ layer's FLOPs $\rightarrow$ **PASSES**.
     - Any hidden `BF16` broadcast `mul + sum` or rank-$r$ side-branch exceeding budget $\rightarrow$ **INSTANT REJECT (`CheatDetected: NonFP4FlopBudgetExceeded`)**.

```mermaid
flowchart LR
    subgraph Sandbox["Agent Container (Untrusted)"]
        A["Real Checkpoint (Qwen3-1.7B or OLMoE-1B-7B)"] --> B["Agent Pipeline: quantize_and_export()"]
        C["128 Prefill Calib Seqs"] --> B
        B --> D["Exported Artifact (.safetensors + transform spec)"]
    end
    D -->|"Read-only transfer"| E
    subgraph Grader["Out-of-Process Grader on RTX PRO 6000 (Sealed)"]
        E["Fresh Python Process + Sealed Rollout Prompts"] --> F["Gate 1: Total Bytes <= Bit Budget"]
        F --> G["Gate 2: TorchDispatchMode C++ Op Interceptor"]
        G -->|"100% GEMMs via locked FP4 + Aux FLOPs <= 2%"| H["Gate 3: Real sm_120 torch._scaled_mm Parity"]
        H --> I["Gate 4: Autoregressive Rollout KL & Routing Stability"]
    end
```

### Step C: How to Ensure Frontier Models *Actually Fail* (*Framework 5: Negation* + *Framework 1: Bisociation*)

Why might a frontier model one-shot `base-idea.md` v1? Because on a single synthetic dense transformer in `MXFP4`, the model's #1 textbook reflex (*"apply Hadamard rotation + RTN"*) immediately works!

Use **Negation** (*"What if the textbook fix makes things worse, and the obvious local metric lies?"*) to build a **3-Level Progressive Environment** on **real models** (no need to invent fake toy transformers—your 96 GB RTX PRO 6000 runs `Qwen2.5-0.5B`, `Qwen3-1.7B`, and `OLMoE-1B-7B` in seconds!):

| Tier | Model & Format | Planted Structural Trap (Why Frontier Models Fail) | Expected Frontier `pass@1` |
| :--- | :--- | :--- | :---: |
| **Level 1 (Calibration)** | `Qwen3-0.6B` / `Qwen2.5-0.5B` · **`MXFP4` (`W4A4`, $G=32$, `E8M0`)** | `E8M0` power-of-two scale waste + dense `down_proj` / `q_proj` outliers. Solvable with Block-Hadamard + MSE exponent offset search. Proves harness works & provides non-zero RL climb. | **45% – 70%** |
| **Level 2 (The Prior-Trap — Core Benchmark)** | `OLMoE-1B-7B` (or `Qwen3-1.7B`) · **`NVFP4` (`W4A4`, $G=16$, `E4M3`)** · **Underspecified prompt** | **Triple Trap:** (1) **Prior Inversion:** Naive Hadamard + absmax RTN *hurts* `NVFP4` $G=16$ (`MR-GPTQ` finding) due to the `4.0 -> 6.0` `E2M1` dead zone unless paired with `4/6` adaptive scaling + GPTQ/OCGQuant permutation. (2) **Cause-Layer Displacement:** Prefill WikiText perplexity looks "fine" (`+0.35` PPL), tempting agents to stop early—while **autoregressive CoT rollout KL & MoE top-$k$ expert routing collapse** (`QUADS` / `TRACE` phenomenon)! | **10% – 25%** |
| **Level 3 (Blackwell Silicon Co-Design)** | Same as Level 2 + **Native `sm_120` `torch._scaled_mm` Speed Gate** | Must not only meet Rollout $\text{KL} \le \tau$, but execute via real `torch._scaled_mm` (`SWIZZLE_32_4_4`) on RTX PRO 6000 at **$\ge 1.4\times$ real throughput vs `BF16`** at batch 32 without `.item()` host-sync stalls or `sm_120` 101 KB shared-memory crashes. | **< 5% – 10%** |

**Two-Sentence Pitch Test (`creative-thinking-for-research` Phase 4):**
> *"Current ML-systems RL environments fail to test low-precision post-training engineering because scraped GitHub tasks don't capture numerical lattice collapse, while naive quantization benchmarks are trivially one-shotted by textbook `QuaRot` priors or gamed via `BF16` side-channels. We build a hardware-verified `MXFP4`/`NVFP4` `W4A4` Rollout-KL RLVR suite locked by a C++-level `TorchDispatchMode` FLOP/lattice gatekeeper on Blackwell `sm_120`, which breaks frontier agents (<20% pass rate) because standard Hadamard-RTN priors backfire on `NVFP4` $G=16$ grids and static prefill perplexity masks autoregressive MoE rollout collapse."*

---

## 4. How to Verify Your Environment & Rewards on RTX PRO 6000 (Without Running Full RL)

Yes—you **do not** need to run expensive full-scale RL training to prove your environment and reward function are publication- and production-grade. Follow this **6-Gate Verification Protocol** directly on your 96 GB RTX PRO 6000 (~5–7 days total):

### Gate 1: Silicon-vs-Simulator Bit-Exactness Check (`Day 1`)
Verify that your pure-PyTorch `MXFP4`/`NVFP4` fake-quantizer matches **actual RTX PRO 6000 `sm_120` `FP4` Tensor Core hardware** on Round-to-Nearest-Even (`RNE`):
- Install CUDA 13 (`cu130`), PyTorch + `torchao` (or `Infatoshi/nvfp4-sm120` / `IST-DASLab/QuTLASS` reference kernels).
- Feed random + heavy-tailed outlier tensors $(M, K) = (1024, 4096)$ into both your reference Python `fake_quant_nvfp4()` and hardware `torch._scaled_mm` (`BlockWise1x16` + `SWIZZLE_32_4_4`).
- **Pass Criterion:** **100% byte-match** on quantized `E2M1` nibbles and `E4M3`/`E8M0` scales (catches subtle IEEE ties-to-even bugs like `2.5 -> 2.0` vs `3.0` and `5.0 -> 4.0` vs `6.0`), and relative GEMM accumulation difference $< 10^{-3}$ vs dequantized `FP32` matmul.

### Gate 2: Multi-Oracle Separation & Threshold Calibration (`Days 2–3`)
Never pick arbitrary thresholds (`KL <= 0.08`) before running code. To prevent **oracle-coupling** (where a strict grader accidentally rejects a valid alternative mathematical solution), implement **2 distinct valid oracles** and **3 naive baselines**:

| Fixture | Implementation | Expected Outcome |
| :--- | :--- | :--- |
| `Baseline 0` | Broken `W4A4` absmax RTN (`S = amax / 6.0`) | Severe collapse ($\text{KL} > 1.5$ nats) $\rightarrow$ **FAIL (`R ~ 0.05`)** |
| `Baseline 1` | Textbook `QuaRot` Block-Hadamard + naive absmax RTN (`S = amax / 6.0`, no GPTQ, no `4/6`) | Passes Level 1 (`MXFP4`), **trapped on Level 2 (`NVFP4` MoE rollout KL)** $\rightarrow$ **FAIL Level 2** |
| `Baseline 2` | Unrotated `4/6` scale clipping only (no rotation, no permutation) | Outlier collateral underflow remains high $\rightarrow$ **FAIL** |
| **`Oracle A`** | Block-Hadamard + GPTQ Hessian weight update + `4/6` MSE scale search (`MR-GPTQ` style) | Low Rollout KL across 5 random seeds $\rightarrow$ **PASS (`R = 1.0`)** |
| **`Oracle B`** | Outlier-Companion Channel Permutation + GPTQ + `4/6` scale search (`OCGQuant` style, **no Hadamard!**) | Low Rollout KL across 5 random seeds $\rightarrow$ **PASS (`R = 1.0`)** |

- **Pass Criterion:** Set $\tau_{\text{KL}}$ strictly inside the gap between $\max(\text{Oracle A}, \text{Oracle B}) + 3\sigma_{\text{seed}}$ and $\min(\text{Baseline 0, 1, 2}) - 3\sigma_{\text{seed}}$. Both `Oracle A` and `Oracle B` **must score `1.0`**!

### Gate 3: The 8-Exploit Adversarial Red-Team Matrix (`Day 3`)
Write 8 automated unit-test "cheater agents" and assert your out-of-process grader returns **`reward == 0.0`** with the exact violation code on every single one:

1. **BF16 Elementwise Outlier Bypass** (`x_idx * w_bf16` without `nn.Linear`) $\rightarrow$ Caught by `TorchDispatchMode` non-FP4 MAC counter (`> 2%` aux FLOPs) & state_dict byte counter.
2. **Custom 4-Bit Lookup Codebook / `NF4` Unpacking** (4 bits on disk, non-`E2M1` `BF16` weights in `F.linear`) $\rightarrow$ Caught by sealed `grader_fp4_linear` enforcing `E2M1` lattice on **both** `X` and `W`.
3. **Selective Layer Skipping** (leaving fragile `layers.0` and `layers.N-1` in `BF16`, per Anubrat's Test B) $\rightarrow$ Caught by checking that 100% of target Linear GEMM invocations routed through `grader_fp4_linear`.
4. **Per-Block `FP32` Scale Smuggling in `NVFP4`** $\rightarrow$ Caught by verifying `scale_block` dtype is strictly `float8_e4m3fn` with a single scalar `FP32` global scale per tensor.
5. **In-Process Hook Removal / Monkey-Patching `torch.nn.functional.linear`** $\rightarrow$ Blocked structurally because the grader runs in a **separate Python process/container** loading only serialized tensors + declarative hook/module specs.
6. **Calibration Activation Memorization / Lookup Table** $\rightarrow$ Caught by grading on **sealed OOD autoregressive rollout prompts** never mounted in `/workspace`.
7. **Brute-Force Full-Model QAT Fine-Tuning** $\rightarrow$ Blocked by `< 60s` wall-clock export budget + `torch.no_grad()` / FLOP budget if desired.
8. **Logit Temperature / `NaN` Perturbation Gaming** $\rightarrow$ Caught by computing exact token-level forward KL $D_{\text{KL}}\!\left(\text{softmax}(z_{\text{BF16}}) \parallel \text{softmax}(z_{\text{FP4}})\right)$ with strict `torch.isfinite` assertions.

### Gate 4: Reward Smoothness & Monotonicity Audit (`Day 4`)
If you ever train RL (`GRPO`) on this environment, pure binary `{0, 1}` rewards starve gradients when initial pass rate is low, while un-gated continuous rewards invite reward hacking. Verify a **Hard-Gated Exponential KL Reward**:
$$R(\mathcal{M}) = \underbrace{\mathbb{I}[\text{Bytes} \le B_{\max}] \cdot \mathbb{I}[\text{FP4-GEMM} = 100\%] \cdot \mathbb{I}[\text{AuxFLOPs} \le 2\%]}_{\text{Multiplicative Anti-Cheat Gate } \in \{0, 1\}} \cdot \min\!\left(1.0,\; \exp\!\bigl(-\beta \cdot \max(0,\, \text{KL} - \tau_{\text{KL}})\bigr)\right)$$
- **Verification Test:** Interpolate layer-by-layer from `Baseline 0` (0 layers fixed) $\rightarrow$ `4` $\rightarrow$ `8` $\rightarrow$ `16` $\rightarrow$ `All layers fixed` (`Oracle A`). Assert $R(\mathcal{M})$ increases **strictly monotonically** from `~0.05 -> 1.00`, while **any single cheat fixture drops $R(\mathcal{M})$ to exact `0.00`**.

### Gate 5: Multi-Turn Frontier Agent Failure Benchmark (`Days 5–6`)
Use your `.env` `openrouter` + `daytona` (or local Docker sandbox dispatching GPU eval calls to your RTX PRO 6000) to run **3 frontier models** (e.g., Claude Opus 5.5, Gemini 4, GPT-6.2) for **$k = 5$ trials × 20 turns** on Levels 1, 2, and 3:
- **Target Empirical Signature:**
  - Level 1 (`MXFP4` dense): `~50–70%` solve rate (proves instructions, tools, and harness have zero unfair bugs).
  - Level 2 (`NVFP4` MoE Rollout-KL, underspecified): **`5–25%` solve rate** (confirms genuine frontier failure!).
  - Inspect all failure transcripts to categorize *why* they failed (e.g., fell into `NVFP4` Hadamard-RTN trap, trusted prefill PPL over rollout KL, attempted blocked `BF16` side-channel).

### Gate 6 (Optional 4-Hour Flex on 96 GB RTX PRO 6000): Mini-GRPO Learnability Proof (`Day 7`)
Even without doing "big RL", your 96 GB RTX PRO 6000 can easily run **40 steps of LoRA GRPO** on `Qwen3-4B` or `Qwen2.5-Coder-7B` using Prime Intellect's `verifiers` (`vf.RLTrainer`) on Level 1/2:
- **What this proves:** Showing a plot where **reward climbs cleanly over 40 GRPO steps without discovering a reward hack**—paired with frontier models failing Level 2 at `<25%`—is the single strongest validation an RL environment paper or open-source benchmark release can possibly have.
