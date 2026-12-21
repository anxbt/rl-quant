"""Broken starter quantization pipeline (only wraps nn.Linear, misses 3D OlmoeExperts)."""

import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


class NaiveFP4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Starter: only wraps nn.Linear (excluding lm_head and gate), missing 3D OlmoeExperts."""
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and not name.endswith("lm_head") and not name.endswith("gate"):
            parent_name, attr_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, NaiveFP4Linear(module, fmt=fmt))
    return model
