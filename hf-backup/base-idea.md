# Knowledge Handoff: Microscaling FP4 (`W4A4`) Quantization Debugging RL Environment

## 1. Project Goal & Strategic Pitch
Build a single, deeply engineered, airtight Reinforcement Learning with Verifiable Rewards (RLVR) environment task targeting **block-scaled 4-bit weight-and-activation (`W4A4`) post-training quantization collapse** (`MXFP4` / `NVFP4`) on a small proxy transformer or MoE model (~50M–150M parameters).

### Target Outcome
* **Artifact:** A self-contained, containerized RL environment following the `verifiers` / Docker `reset()`-`step()` interface, with an out-of-container cryptographic/lattice-checked verifier.
* **Empirical Proof:** Full multi-turn execution traces from 2–3 frontier models showing consistent failure (0–25% pass rate) or attempted reward hacking, paired with a clean reference oracle solution that passes all constraints.
* **Hiring Signal:** Directly addresses real production pain points in 2026 post-training stacks (e.g., low-precision rollout-trainer KL mismatch, block-scale outlier collapse, and anti-cheat systems verification).

---

## 2. Why Hasn't Anyone Built This Specific RL Environment Yet?
While standard coding and ML benchmarks (like SWE-bench or MLE-Bench) are saturated, open-source RL hubs lack low-precision numerical debugging environments for four structural reasons:

1. **Non-Scrapable Domain Physics:** Almost all 2,000+ community RL environments are scraped from GitHub PRs, competitive programming platforms, or static Q&A datasets. You cannot scrape an activation-outlier collapse under a strict 4.25 bits-per-weight budget from a Git commit—it requires constructing a controlled checkpoint, a calibration tensor distribution, and an exact hardware-grid simulator.
2. **A Narrow Skills Overlap:** Engineers who deeply understand `FP4-E2M1` non-uniform grids, `E8M0` power-of-two shared exponents, and Hadamard incoherence rarely build public RL gyms. Conversely, generalist RL environment builders rarely know how to verify block-scaled tensor lattices.
3. **The Misconception That Blackwell Silicon Is Required:** Many assume testing `NVFP4` or `MXFP4` requires physical B200 or RTX 5090 GPUs. In reality, **numerical quantization collapse is bit-exact in PyTorch fake-quantization** on any laptop CPU/MPS or free T4 GPU, provided the task scores numerical fidelity (perplexity or KL divergence) under strict format constraints rather than raw Tensor Core kernel latency.
4. **Verifier Fragility (Reward Hacking):** Naive quantization benchmarks check `tensor.dtype` or trust an agent's self-reported `quantize()` wrapper. Frontier reasoning models routinely game this by keeping hidden `BF16` residual side-channels, caching activations, or bypassing quantization at eval time. Building a byte- and lattice-verified out-of-process grader takes deliberate anti-cheat engineering.

---

## 3. Technical Background: Exact Format Specifications

To make the coding agent implement accurate fake-quantization operators without hardware dependencies, enforce these exact OCP Microscaling / NVIDIA specifications:

### A. The `FP4 (E2M1)` Value Lattice
4 bits total: 1 sign bit ($s$), 2 exponent bits ($e$, bias $= 1$), 1 mantissa bit ($m$).
* **Exact representable non-negative values (8 values):**
  $$\{0.0,\; 0.5,\; 1.0,\; 1.5,\; 2.0,\; 3.0,\; 4.0,\; 6.0\}$$
* **Full signed lattice (15 unique values, since $+0.0$ and $-0.0$ overlap):**
  $$\{\pm 0.0,\; \pm 0.5,\; \pm 1.0,\; \pm 1.5,\; \pm 2.0,\; \pm 3.0,\; \pm 4.0,\; \pm 6.0\}$$
* **Key failure property:** Notice the non-uniform step sizes—steps jump from $0.5$ to $1.0$ to $2.0$ at the top end, with a hard saturation ceiling at $6.0$.

### B. `MXFP4` vs. `NVFP4` Block Scaling

| Parameter | `MXFP4` (OCP Microscaling) | `NVFP4` (NVIDIA Blackwell Format) |
| :--- | :--- | :--- |
| **Element Grid** | `FP4 E2M1` ($\max = 6.0$) | `FP4 E2M1` ($\max = 6.0$) |
| **Block / Group Size ($G$)** | $32$ contiguous elements | $16$ contiguous elements |
| **Block Scale Format** | `E8M0` (8-bit unsigned power-of-two: $2^{k}$) | `FP8 E4M3` (fractional scale) + FP32 per-tensor global scale |
| **Effective Bit-Width** | $4 + \frac{8}{32} = \mathbf{4.25\text{ bits/elem}}$ | $4 + \frac{8}{16} = \mathbf{4.50\text{ bits/elem}}$ (+ negligible tensor scalar) |
| **Primary Vulnerability** | Power-of-two scale rounding wastes up to $50\%$ of dynamic range; $G=32$ exposes 31 elements to 1 outlier. | Contiguous 16-element grouping still suffers severe collateral underflow when a massive channel outlier lands in the block. |

---

## 4. Literature Anchor & Failure Mechanisms (2026)

Use these concrete findings when brainstorming task mechanics and baseline difficulty with your coding agent:

1. **`MXFP4` Power-of-Two Scale & Outlier Collapse (`MR-GPTQ` / Microscaling PTQ, arXiv:2509.23202):**
   * Standard INT4 methods (like basic SmoothQuant or unrotated GPTQ) fail to beat simple Round-To-Nearest (RTN) on `MXFP4` because `E8M0` restricts block scales strictly to powers of two ($2^k$), amplifying worst-case quantization noise.
   * Recovering accuracy requires **block-wise Hadamard rotations** (spreading outlier energy evenly across the 16 or 32 elements in a block) combined with **MSE-optimal scale search** rather than naive absmax scaling ($S = \max(|X|) / 6.0$).
2. **Collateral Quantization Error in `NVFP4` (`OCGQuant`, arXiv:2609.00066):**
   * Even with `NVFP4`'s smaller $G=16$ blocks and `FP8-E4M3` scales, one structured activation outlier channel forces the shared block scale upward, crushing the remaining 15 normal values in that block toward zero on the coarse `E2M1` grid.
   * Fixes include **channel permutation / companion grouping** (sorting or pairing outlier channels together into dedicated blocks before block-quantizing, then inverting the permutation via weight column reordering at zero runtime cost) or targeted clipping.
3. **Trainer–Rollout KL Divergence Explosion in RL (`QUADS`, arXiv:2607.15810 & `TRACE`, arXiv:2610.07767):**
   * Running policy rollouts in `NVFP4` while training in `BF16` causes RL training to collapse because online activation quantization shifts token log-probabilities, blowing up $\text{KL}(\pi_{\text{BF16}} \parallel \pi_{\text{FP4}})$.
   * **Task framing tip:** Scoring **$\text{KL}(\pi_{\text{BF16}} \parallel \pi_{\text{quant}})$** on a held-out prompt batch is even faster and sharper than scoring corpus perplexity, and resonates immediately with RL infrastructure teams!
4. **Coupled Low-Rank + `W4A4` Error (`HSVDQuant`, arXiv:2610.11315):**
   * Naive SVD low-rank residual branches ($W \approx Q + L_1 L_2$) extracted before considering activation quantization noise still lose significant accuracy under `W4A4` unless the residual and quantized path are jointly calibrated.
5. **Empirical LLM Failure on 4-Bit Quantization (arXiv:2611.33031) & Systems Engineering (`FrontierRSI`, Dec 2026):**
   * When handed a float model and asked to quantize to 4-bit, frontier models discuss advanced methods in prose, fail to wire the math properly, and fall back to naive RTN + simple scale clipping.
   * Across open-ended ML systems tasks on proxy models (`FrontierRSI`), top frontier reasoning models remain capped around **26%–35% success**.

---

## 5. Concrete Task Architecture Blueprint

### Option 1 (Recommended): The "`MXFP4` / `NVFP4` KL-Collapse" Task
* **Proxy Model:** A 50M–120M parameter Transformer (or tiny MoE with 8 experts, top-2 routing) pre-loaded with realistic heavy-tailed activation outliers (kurtosis $> 100$ in 2–4 specific hidden dimensions of the MLP `down_proj` inputs, matching real LLM outlier geometry).
* **Starting Repo Provided to Agent (`/workspace`):**
  * `model.py`: Clean PyTorch proxy transformer (`BF16` reference weights).
  * `quant_spec.py`: Reference `MXFP4` (or `NVFP4`) quantize-dequantize primitives and format documentation.
  * `calib_data.pt`: 128 calibration sequences (domain-matched, containing natural outlier triggers).
  * `pipeline.py`: A broken baseline `W4A4` RTN absmax quantizer where `BF16` reference perplexity is `14.2`, baseline `W4A4` collapses to `> 85.0` (and $\text{KL}(\pi_{\text{BF16}} \parallel \pi_{\text{quant}}) > 1.8\text{ nats}$).
  * `evaluate_local.py`: Public smoke-test script on a tiny dev subset so the agent can iterate and measure progress.

### Strict Rules & Constraints Enforced by the Grader
To pass, the agent must output a `quantize_and_export(model, calib_data)` pipeline producing a serialized checkpoint and forward module that meets **all four conditions simultaneously**:

1. **Bit-Budget Constraint:** Total serialized state dict + auxiliary buffers/metadata divided by total linear weight parameters must be **$\le 4.35\text{ bits/weight}$** (for `MXFP4` base $4.25$ + tiny room for Hadamard signs, channel permutation indices, or a rank-2 outlier buffer, **blocking** lazy `BF16` fallback).
2. **Strict Activation `W4A4` Hook Audit:** During the grader's forward pass, an external PyTorch `register_forward_pre_hook` attached *by the grader* verifies that inputs entering every target `Linear` / `MatMul` op actually lie on a valid block-scaled `FP4-E2M1` lattice (i.e., per block of $G$, dividing by the block scale yields values strictly inside $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ within `1e-5` tolerance).
3. **Target Quality Threshold:** Held-out $\text{KL}(\pi_{\text{BF16}} \parallel \pi_{\text{quant}}) \le 0.08\text{ nats}$ (or PPL degradation $\le +0.45$) on a **sealed test split** mounted only at grading time.
4. **Wall-Clock Budget:** Calibration + export must complete in **$< 90\text{ seconds}$** on CPU / single T4 (preventing brute-force full-model QAT re-training over 50 epochs).

### Valid Mathematical Paths the Agent Could Discover (Non-Brittle Design)
A great RL task allows multiple legitimate engineering solutions while blocking trivial hacks:
