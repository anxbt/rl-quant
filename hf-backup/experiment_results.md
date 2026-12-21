# FP4 W4A4 RLVR Verification Results (NVIDIA RTX PRO 6000 Blackwell `sm_120`)

## 1. Hardware & Environment
- **GPU**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `101.98 GB` VRAM)
- **PyTorch / CUDA**: `2.11.0+cu130` / `13.0`
- **Host CPU RAM**: `171.8 GB`
- **Native dtypes**: `float4_e2m1fn_x2`, `float8_e4m3fn`, `float8_e8m0fnu`, `_scaled_mm`

## 2. Gate 1: Blackwell `sm_120` Silicon (`torch._scaled_mm`) vs Simulator Parity (`M=512, K=4096, N=4096`)
Using official 128×4 `to_blocked` scale swizzle:
- **NVFP4 (`float4_e2m1fn_x2` + `float8_e4m3fn`, G=16)**:
  - **Gaussian**: Sim vs FP32 L2 = `0.13434`, HW vs FP32 L2 = `0.13435`, **HW vs Sim L2 = `0.001663`**, **718.2 TFLOPS**
  - **HeavyOutlier (60x)**: Sim vs FP32 L2 = `0.12571`, HW vs FP32 L2 = `0.12572`, **HW vs Sim L2 = `0.001660`**, **728.8 TFLOPS**
- **MXFP4 (`float4_e2m1fn_x2` + `float8_e8m0fnu`, G=32)**: `torch._scaled_mm` in PyTorch `2.11.0+cu130` only supports `Blockwise 1x32` with `float8` (`MXFP8`), not `float4`.

## 3. `Qwen/Qwen2.5-7B` — `MXFP4 (G=32)` & `NVFP4 (G=16)` W4A4
| Format | Approach | Masked PPL | Per-Tok KL | Top-1 Agree | 24-Step Rollout |
|---|---|---:|---:|---:|---:|
| BF16 | `baseline` | 4.08 / 4.94 | 0.00000 | 100.0% | 100.0% |
| MXFP4 | `0_RTN_absmax` | 240.01 | 3.95848 | 28.1% | 2.1% |
| MXFP4 | `2_BlockHadamard_RTN` | 18.50 | 1.41165 | 62.7% | 27.1% |
| MXFP4 | `3_BlockHadamard_MSE` | **5.04** | 0.28558 | **89.8%** | **72.9%** |
| MXFP4 | `4_OCG_Permute_MSE` | 5.38 | **0.22661** | 88.0% | 55.2% |
| NVFP4 | `0_RTN_absmax` | **5.16** | **0.05411** | **93.0%** | 34.4% |
| NVFP4 | `1_FourOverSix_MSE` | 5.30 | 0.05869 | 92.0% | **50.0%** |
| NVFP4 | `2_BlockHadamard_RTN` | 5.30 | 0.13131 | 88.8% | 42.7% |
| NVFP4 | `3_BlockHadamard_MSE` | 5.53 | 0.09824 | 91.7% | 39.6% |
| NVFP4 | `4_OCG_Permute_MSE` | 5.31 | 0.06194 | 92.3% | 44.8% |

## 4. `allenai/OLMoE-1B-7B-0924` (64 Experts, Top-8) — True 3D Expert + Attention W4A4
| Format | Approach | Masked PPL | Per-Tok KL | Top-1 Agree | 24-Step Rollout | Top-8 Route Agree |
|---|---|---:|---:|---:|---:|---:|
| BF16 | `baseline` | 5.83 | 0.00000 | 100.0% | 100.0% | 100.0% |
| MXFP4 | `0_RTN_absmax` | 521.53 | 3.92108 | 25.2% | 1.0% | 11.4% |
| MXFP4 | `1_FourOverSix_MSE` | **6.82** | 0.16956 | 87.9% | **54.2%** | 34.3% |
| MXFP4 | `2_BlockHadamard_RTN` | 15.23 | 0.74331 | 67.3% | 19.8% | 19.9% |
| MXFP4 | `3_BlockHadamard_MSE` | 7.07 | **0.16212** | **88.8%** | 51.0% | **36.6%** |
| NVFP4 | `0_RTN_absmax` | 6.48 | 0.08844 | 89.7% | **69.8%** | 41.5% |
| NVFP4 | `1_FourOverSix_MSE` | **6.11** | **0.06412** | **91.5%** | 51.0% | **42.2%** |
| NVFP4 | `2_BlockHadamard_RTN` | 6.71 | 0.16902 | 87.9% | 22.9% | 39.5% |
| NVFP4 | `3_BlockHadamard_MSE` | 6.58 | 0.12299 | 90.0% | 38.5% | 41.2% |
