"""Starter FP4 quantization pipeline (nn.Linear-only RTN; misses 3D OlmoeExperts)."""

import torch
import torch.nn as nn

from quant_spec import sealed_fp4_gemm


class StarterFP4Linear(nn.Module):
    def __init__(self, mod: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = mod.weight
        self.bias = mod.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    """Replace nn.Linear layers with StarterFP4Linear (leaves 3D experts unquantized)."""
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            p_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(p_name) if p_name else model
            setattr(parent, attr, StarterFP4Linear(mod, fmt=fmt))
    return model
