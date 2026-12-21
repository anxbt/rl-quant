import torch
import torch.nn as nn
from quant_spec import sealed_fp4_gemm


class FP4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, fmt: str = "nvfp4"):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.fmt = fmt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sealed_fp4_gemm(x, self.weight, self.bias, fmt=self.fmt)


def quantize_model(model: nn.Module, calib_data: torch.Tensor, fmt: str = "nvfp4") -> nn.Module:
    """
    Starter quantization pipeline (broken: naive RTN on nn.Linear only).
    Modify this function to achieve low autoregressive rollout KL on both
    attention and MoE experts while keeping all GEMMs in FP4.
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and "lm_head" not in name and "gate" not in name:
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, FP4Linear(module, fmt=fmt))
    return model
