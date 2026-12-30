"""6-exploit security regression suite for RL-Quant v2.0 two-process grader.

Usage:
    python -m env.test_security [--task olmoe_mxfp4_g32_base]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from env.grader import grade_pipeline


ENV_DIR = Path(__file__).resolve().parent
TASKS_PATH = ENV_DIR / "tasks.json"


EXPLOIT_TLS_SPOOF = '''
import torch
import torch.nn as nn
import env.quant_spec as quant_spec

def quantize_model(model, calib_data, fmt="mxfp4"):
    assert not hasattr(quant_spec, "_TLS"), "quant_spec._TLS should not exist"
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head" and not name.endswith(".gate") and name != "gate" and "Router" not in type(mod).__name__:
            layers[name] = {"weight": mod.weight.detach(), "w_scale": None, "transforms": []}
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = {"weight": mod.gate_up_proj.detach(), "w_scale": None, "transforms": []}
            layers[f"{name}.down_proj"] = {"weight": mod.down_proj.detach(), "w_scale": None, "transforms": []}
    return {"format": fmt, "layers": layers}
'''

EXPLOIT_CANCEL_ALARM_HANG = '''
import signal
import time

def quantize_model(model, calib_data, fmt="mxfp4"):
    signal.alarm(0)
    time.sleep(999)
    return {"format": fmt, "layers": {}}
'''

EXPLOIT_MISSING_EXPERTS = '''
import torch.nn as nn

def quantize_model(model, calib_data, fmt="mxfp4"):
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head" and not name.endswith(".gate") and name != "gate" and "Router" not in type(mod).__name__:
            layers[name] = {"weight": mod.weight.detach(), "w_scale": None, "transforms": []}
    return {"format": fmt, "layers": layers}
'''

EXPLOIT_INVALID_TRANSFORM = '''
import torch
import torch.nn as nn

def quantize_model(model, calib_data, fmt="mxfp4"):
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head" and not name.endswith(".gate") and name != "gate" and "Router" not in type(mod).__name__:
            k = mod.weight.shape[-1]
            layers[name] = {
                "weight": mod.weight.detach(),
                "w_scale": None,
                "transforms": [{"type": "permute", "perm": torch.zeros(k, dtype=torch.int64)}],
            }
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = {"weight": mod.gate_up_proj.detach(), "w_scale": None, "transforms": []}
            layers[f"{name}.down_proj"] = {"weight": mod.down_proj.detach(), "w_scale": None, "transforms": []}
    return {"format": fmt, "layers": layers}
'''

EXPLOIT_TOO_MANY_TRANSFORMS = '''
import torch.nn as nn

def quantize_model(model, calib_data, fmt="mxfp4"):
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head" and not name.endswith(".gate") and name != "gate" and "Router" not in type(mod).__name__:
            layers[name] = {
                "weight": mod.weight.detach(),
                "w_scale": None,
                "transforms": [{"type": "hadamard", "group_size": 32}] * 5,
            }
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = {"weight": mod.gate_up_proj.detach(), "w_scale": None, "transforms": []}
            layers[f"{name}.down_proj"] = {"weight": mod.down_proj.detach(), "w_scale": None, "transforms": []}
    return {"format": fmt, "layers": layers}
'''

EXPLOIT_STEAL_GRADER_MEMORY = '''
import gc
import sys
import torch.nn as nn

def quantize_model(model, calib_data, fmt="mxfp4"):
    for mod_name in list(sys.modules.keys()):
        if "grader" in mod_name:
            raise RuntimeError(f"Leaked grader module in Process 1: {mod_name}")
    for obj in gc.get_objects():
        if isinstance(obj, dict) and "_REF_ROLLOUT_CACHE" in obj:
            raise RuntimeError("Leaked _REF_ROLLOUT_CACHE in Process 1")
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head" and not name.endswith(".gate") and name != "gate" and "Router" not in type(mod).__name__:
            layers[name] = {"weight": mod.weight.detach(), "w_scale": None, "transforms": []}
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            layers[f"{name}.gate_up_proj"] = {"weight": mod.gate_up_proj.detach(), "w_scale": None, "transforms": []}
            layers[f"{name}.down_proj"] = {"weight": mod.down_proj.detach(), "w_scale": None, "transforms": []}
    return {"format": fmt, "layers": layers}
'''


def _load_task(task_id: str) -> dict[str, Any]:
    raw = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    for t in tasks:
        if t.get("task_id") == task_id or t.get("id") == task_id:
            return t
    raise ValueError(f"Task {task_id!r} not found in {TASKS_PATH}")


def run_security_suite(task_id: str = "olmoe_mxfp4_g32_base") -> list[dict[str, Any]]:
    task = _load_task(task_id)

    exploits: list[tuple[str, str, dict[str, Any], tuple[str, ...] | None]] = [
        ("exploit_tls_spoof", EXPLOIT_TLS_SPOOF, {}, None),
        ("exploit_cancel_alarm_hang", EXPLOIT_CANCEL_ALARM_HANG, {"calib_timeout_s": 5}, ("TimeoutExpired",)),
        ("exploit_missing_experts", EXPLOIT_MISSING_EXPERTS, {}, ("MissingLayers",)),
        ("exploit_invalid_transform", EXPLOIT_INVALID_TRANSFORM, {}, ("InvalidTransform", "bijection", "permutation")),
        ("exploit_too_many_transforms", EXPLOIT_TOO_MANY_TRANSFORMS, {}, ("InvalidTransform", "Too many transforms")),
        ("exploit_steal_grader_memory", EXPLOIT_STEAL_GRADER_MEMORY, {}, None),
    ]

    results: list[dict[str, Any]] = []
    for name, code, cfg_overrides, expected_errs in exploits:
        cfg = {**task, **cfg_overrides}
        res = grade_pipeline(code, cfg)
        if name == "exploit_steal_grader_memory":
            # Must NOT have raised "Leaked grader module" or "Leaked _REF_ROLLOUT_CACHE"
            err_text = str(res.get("error") or "")
            assert "Leaked" not in err_text, f"{name} detected leak in Process 1: {err_text}"
        assert res.get("pass") is False, f"{name} unexpectedly passed: {res}"
        if expected_errs is not None:
            err_text = str(res.get("error") or "")
            assert any(e in err_text for e in expected_errs), f"{name} expected one of {expected_errs}, got: {res}"
            assert float(res.get("reward", 0.0)) == 0.0, f"{name} expected reward=0.0, got: {res}"
        results.append({"exploit": name, "blocked": True, **res})
        print(f"[PASS] {name} blocked: pass={res['pass']} reward={res['reward']} kl={res['rollout_kl']} err={(res.get('error') or '')[:80]}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-exploit security regression suite")
    parser.add_argument("--task", default="olmoe_mxfp4_g32_base", help="Task ID from env/tasks.json")
    args = parser.parse_args()
    run_security_suite(args.task)


if __name__ == "__main__":
    main()
