"""Standalone CLI for grading an FP4 quantization pipeline."""

import argparse
import json
import sys
from pathlib import Path

from env.grader import grade_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade an FP4 quantization pipeline.")
    parser.add_argument("--task", default="olmoe_mxfp4_g32_base", help="Task ID in tasks.json")
    parser.add_argument("--pipeline", required=True, help="Path to pipeline.py")
    parser.add_argument("--tasks-file", default="env/tasks.json", help="Path to tasks.json")
    args = parser.parse_args()

    task_cfg = {}
    tasks_path = Path(args.tasks_file)
    if tasks_path.exists():
        data = json.loads(tasks_path.read_text(encoding="utf-8"))
        tasks = data.get("tasks", data) if isinstance(data, dict) else data
        if isinstance(tasks, dict) and args.task in tasks:
            task_cfg = tasks[args.task]
        elif isinstance(tasks, list):
            for item in tasks:
                if item.get("task_id") == args.task or item.get("id") == args.task:
                    task_cfg = item
                    break

    result = grade_pipeline(args.pipeline, task_cfg)
    print(json.dumps(result), flush=True)
    sys.exit(0 if result.get("pass") else 1)


if __name__ == "__main__":
    main()
