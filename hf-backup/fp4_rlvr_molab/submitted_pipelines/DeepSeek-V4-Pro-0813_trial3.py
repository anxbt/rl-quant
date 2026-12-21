import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


class SealedMXFP4Linear(nn.Module):
    def __init__(self, orig: nn.Linear, fmt: str = "mxfp4"):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "mxfp4") -> nn.Module:
    # Starter implementation: only wraps nn.Linear (excluding lm_head and .gate routers)
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if name.endswith("lm_head") or name.endswith(".gate") or name == "gate":
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, SealedMXFP4Linear(mod, fmt=fmt))
    return model
