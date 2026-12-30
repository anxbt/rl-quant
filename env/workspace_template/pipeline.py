"""Starter quantization pipeline (incomplete: misses fused 3D MoE experts)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _is_excluded_linear(name: str, mod: nn.Module) -> bool:
    if name == "lm_head" or name.endswith(".lm_head"):
        return True
    if name == "gate" or name.endswith(".gate"):
        return True
    if "Router" in type(mod).__name__:
        return True
    return False


@torch.no_grad()
def quantize_model(model: nn.Module, calib_data: Any, fmt: str = "mxfp4") -> dict[str, Any]:
    """Starter baseline: only collects nn.Linear layers (misses 3D OlmoeExperts)."""
    layers: dict[str, dict[str, Any]] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if _is_excluded_linear(name, mod):
                continue
            layers[name] = {
                "weight": mod.weight.detach(),
                "w_scale": None,
                "transforms": [],
            }

    return {
        "format": fmt,
        "layers": layers,
    }
