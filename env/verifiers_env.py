"""Lightweight Verifiers-compatible environment adapter for rl-quant."""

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
        "description": "Submit pipeline.py for grading against the frozen BF16 reference model.",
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
    """Return environment bundle with task config, tool spec, workspace bootstrap, and reward hook."""
    task_cfg = _load_task_cfg(task_id, tasks_file)

    def reward_fn(pipeline_path_or_code: str) -> dict[str, Any]:
        return grade_pipeline(pipeline_path_or_code, task_cfg)

    return {
        "task_id": task_id,
        "task_cfg": task_cfg,
        "tools": TOOL_SPEC,
        "bootstrap_workspace": bootstrap_workspace,
        "grade_pipeline": reward_fn,
    }
