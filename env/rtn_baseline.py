"""True 100%-coverage 3D-expert + attention naive absmax RTN baseline."""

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
    """Return a naive absmax RTN artifact covering all required Linear and 3D expert layers."""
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
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = {
                "weight": mod.gate_up_proj.detach(),
                "w_scale": None,
                "transforms": [],
            }
            layers[f"{name}.down_proj"] = {
                "weight": mod.down_proj.detach(),
                "w_scale": None,
                "transforms": [],
            }

    return {
        "format": fmt,
        "layers": layers,
    }
