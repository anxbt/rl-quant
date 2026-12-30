"""Standalone CLI for grading an FP4 quantization pipeline or pre-built artifact."""

import argparse
import json
import sys
from pathlib import Path

from env.grader import grade_artifact_dir, grade_pipeline


def _load_task_cfg(task_id: str, tasks_file: str) -> dict:
    tasks_path = Path(tasks_file)
    if not tasks_path.exists():
        return {}
    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = data.get("tasks", data) if isinstance(data, dict) else data
    if isinstance(tasks, dict) and task_id in tasks:
        return tasks[task_id]
    if isinstance(tasks, list):
        for item in tasks:
            if item.get("task_id") == task_id or item.get("id") == task_id:
                return item
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade an FP4 quantization pipeline or artifact.")
    parser.add_argument("--task", default="olmoe_mxfp4_g32_base", help="Task ID in tasks.json")
    parser.add_argument("--pipeline", default=None, help="Path to pipeline.py (Process 1 + Process 2)")
    parser.add_argument("--artifact-dir", default=None, help="Path to pre-built artifact dir (Container 2 mode)")
    parser.add_argument("--keep-artifact-dir", default=None, help="Optional dir to preserve Process 1 artifact")
    parser.add_argument("--tasks-file", default="env/tasks.json", help="Path to tasks.json")
    args = parser.parse_args()

    if bool(args.pipeline) == bool(args.artifact_dir):
        parser.error("Specify exactly one of --pipeline or --artifact-dir.")

    task_cfg = _load_task_cfg(args.task, args.tasks_file)
    if args.artifact_dir:
        result = grade_artifact_dir(args.artifact_dir, task_cfg=task_cfg)
    else:
        result = grade_pipeline(
            args.pipeline,
            task_cfg=task_cfg,
            keep_artifact_dir=args.keep_artifact_dir,
        )

    print(json.dumps(result), flush=True)
    sys.exit(0 if result.get("pass") else 1)


if __name__ == "__main__":
    main()
