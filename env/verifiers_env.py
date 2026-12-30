"""Lightweight Verifiers-compatible environment adapter for rl-quant (v2.0)."""

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .grader import grade_pipeline

_ENV_DIR = Path(__file__).resolve().parent
_TEMPLATE_DIR = _ENV_DIR / "workspace_template"
_DEFAULT_TASKS_FILE = _ENV_DIR / "tasks.json"

TOOL_SPEC = [
    {
        "name": "bash",
        "description": "Execute a shell command inside the RLVR workspace.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
    {
        "name": "read_file",
        "description": "Read a file from the RLVR workspace.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "write_file",
        "description": "Write or overwrite a file in the RLVR workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "submit_pipeline",
        "description": (
            "Submit pipeline.py for two-process grading: Process 1 (sandbox_worker) "
            "runs quantize_model() and exports a pure-data safetensors + manifest.json "
            "artifact; Process 2 (grader) validates bit-budgets and evaluates BF16 vs "
            "quantized rollout KL without executing any agent code."
        ),
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
]


def _load_task_cfg(task_id: str, tasks_file: Path | str = _DEFAULT_TASKS_FILE) -> dict[str, Any]:
    p = Path(tasks_file)
    if not p.exists():
        return {"task_id": task_id}
    data = json.loads(p.read_text(encoding="utf-8"))
    tasks = data.get("tasks", data) if isinstance(data, dict) else data
    if isinstance(tasks, dict) and task_id in tasks:
        return tasks[task_id]
    if isinstance(tasks, list):
        for item in tasks:
            if item.get("task_id") == task_id or item.get("id") == task_id:
                return item
    return {"task_id": task_id}


def _build_prompts(task_cfg: dict[str, Any]) -> tuple[str, str]:
    model_id = task_cfg.get("model_id", "allenai/OLMoE-1B-7B-0924")
    fmt = task_cfg.get("fmt", "mxfp4")
    group_size = task_cfg.get("group_size", 32)
    rollout_steps = task_cfg.get("rollout_steps", 24)
    max_transforms = task_cfg.get("max_transforms", 2)
    bpw_limit = task_cfg.get("bpw_limit", 4.25)
    calib_timeout_s = task_cfg.get("calib_timeout_s", 300)
    eval_timeout_s = task_cfg.get("eval_timeout_s", 180)
    tau_kl = task_cfg.get("tau_kl", 5.0)

    system_prompt = (
        "You are an ML systems engineer optimizing 4-bit FP4 quantization for Mixture-of-Experts "
        "(MoE) language models. Inspect the workspace, edit `pipeline.py` (`quantize_model(model, "
        "calib_data, fmt) -> dict`), and call `submit_pipeline` when ready. Grading uses a "
        "two-process data-only artifact contract: Process 1 (`env.sandbox_worker`) runs your "
        "`quantize_model()` and packs all attention + 3D `OlmoeExperts` weights into `uint8` "
        "E2M1 nibbles + `uint8` scales in `artifact.safetensors` + `manifest.json` (with up to "
        f"{max_transforms} declarative O(K) online transforms: hadamard, signed_hadamard, permute, "
        "smooth_scale). Process 2 (`env.grader`) executes ZERO agent code, enforces exact packed "
        f"bit-budgets (<= {bpw_limit} bpw) and untouched BF16 `lm_head` + routers, and evaluates "
        "held-out masked PPL + KV-cached free-running rollout KL."
    )
    user_prompt = (
        f"Compress `{model_id}` to `{fmt}` (group_size={group_size}, bpw_limit={bpw_limit}) in "
        f"`pipeline.py` so that {rollout_steps}-token free-running rollout KL divergence against "
        f"BF16 is <= {tau_kl} (calib_timeout={calib_timeout_s}s, eval_timeout={eval_timeout_s}s, "
        f"max_transforms={max_transforms})."
    )
    return system_prompt, user_prompt


def bootstrap_workspace(dest_dir: str | Path | None = None) -> Path:
    """Copy workspace_template and quant_spec.py into a fresh workspace directory."""
    target = Path(dest_dir) if dest_dir else Path(tempfile.mkdtemp(prefix="rl_quant_ws_"))
    target.mkdir(parents=True, exist_ok=True)
    for item in _TEMPLATE_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, target / item.name)
    shutil.copy2(_ENV_DIR / "quant_spec.py", target / "quant_spec.py")
    return target


def load_environment(task_id: str = "olmoe_mxfp4_g32_base", tasks_file: str | Path = _DEFAULT_TASKS_FILE) -> dict[str, Any]:
    """Return environment bundle with task config, prompts, tool spec, workspace bootstrap, and reward hook."""
    task_cfg = _load_task_cfg(task_id, tasks_file)
    system_prompt, user_prompt = _build_prompts(task_cfg)

    def reward_fn(pipeline_path_or_code: str) -> dict[str, Any]:
        return grade_pipeline(pipeline_path_or_code, task_cfg)

    return {
        "task_id": task_id,
        "task_cfg": task_cfg,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "tools": TOOL_SPEC,
        "bootstrap_workspace": bootstrap_workspace,
        "grade_pipeline": reward_fn,
    }
