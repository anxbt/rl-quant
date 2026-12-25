"""GPU calibration script for rl-quant task variants.

Loads env/tasks.json, runs BF16 reference, starter, RTN, and env/oracle_solution.py
via env/grader.py for selected tasks (--tier fast or --task <task_id>), recommends
a calibrated tau_kl, verifies oracle=1.0 and RTN fails, and writes
env/calibration_matrix.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ENV_DIR = Path(__file__).resolve().parent
TASKS_PATH = ENV_DIR / "tasks.json"
ORACLE_PATH = ENV_DIR / "oracle_solution.py"
STARTER_PATH = ENV_DIR / "pipeline.py"
OUTPUT_PATH = ENV_DIR / "calibration_matrix.json"


def load_tasks(tier: str | None, task_id: str | None) -> list[dict[str, Any]]:
    with TASKS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    tasks = data["tasks"]
    if task_id:
        tasks = [t for t in tasks if t["task_id"] == task_id]
        if not tasks:
            raise ValueError(f"Unknown task_id: {task_id}")
    elif tier:
        tasks = [t for t in tasks if t.get("tier") == tier]
    return tasks


def recommend_tau_kl(oracle_kl: float, rtn_kl: float) -> float:
    """Place tau_kl between oracle_kl and rtn_kl with headroom for oracle."""
    if rtn_kl <= oracle_kl:
        return round(oracle_kl * 1.2 + 0.25, 2)
    return round(oracle_kl + 0.25 * (rtn_kl - oracle_kl), 2)


def calibrate_task(task: dict[str, Any]) -> dict[str, Any]:
    import grader  # noqa: PLC0415 - GPU-side import

    oracle_code = ORACLE_PATH.read_text(encoding="utf-8")
    starter_code = STARTER_PATH.read_text(encoding="utf-8") if STARTER_PATH.exists() else ""

    bf16_res = grader.grade_baseline(task, mode="bf16")
    starter_res = grader.grade_submission(starter_code, task) if starter_code else {"reward": 0.0}
    rtn_res = grader.grade_baseline(task, mode="rtn")
    oracle_res = grader.grade_submission(oracle_code, task)

    oracle_kl = float(oracle_res.get("rollout_kl", 999.0))
    rtn_kl = float(rtn_res.get("rollout_kl", 999.0))
    rec_tau = recommend_tau_kl(oracle_kl, rtn_kl)

    oracle_ok = float(oracle_res.get("reward", 0.0)) == 1.0
    rtn_fails = float(rtn_res.get("reward", 0.0)) < 1.0

    return {
        "task_id": task["task_id"],
        "tier": task["tier"],
        "configured_tau_kl": task["tau_kl"],
        "recommended_tau_kl": rec_tau,
        "oracle_passes": oracle_ok,
        "rtn_fails": rtn_fails,
        "bf16": bf16_res,
        "starter": starter_res,
        "rtn": rtn_res,
        "oracle": oracle_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate rl-quant task variants on GPU.")
    parser.add_argument("--tier", default="fast", choices=["fast", "optional_large", "all"])
    parser.add_argument("--task", default=None, help="Single task_id to calibrate.")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="Output JSON path.")
    args = parser.parse_args()

    tier_filter = None if args.tier == "all" else args.tier
    tasks = load_tasks(tier=tier_filter, task_id=args.task)
    results = [calibrate_task(t) for t in tasks]

    out_path = Path(args.output)
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} calibrated task entries to {out_path}")


if __name__ == "__main__":
    main()
