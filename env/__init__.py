"""rl-quant: Hardware-faithful FP4 quantization RLVR environment."""

from .quant_spec import (
    quant_e2m1_rne,
    mxfp4_group_scale,
    nvfp4_group_scale,
    fake_quant_mxfp4,
    fake_quant_nvfp4,
    sealed_fp4_gemm,
    in_sealed_gemm,
    reset_tls_counters,
    get_tls_counters,
    clear_weight_cache,
)

__all__ = [
    "quant_e2m1_rne",
    "mxfp4_group_scale",
    "nvfp4_group_scale",
    "fake_quant_mxfp4",
    "fake_quant_nvfp4",
    "sealed_fp4_gemm",
    "in_sealed_gemm",
    "reset_tls_counters",
    "get_tls_counters",
    "clear_weight_cache",
]
