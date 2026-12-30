"""Calibrate task tau_kl thresholds across starter, true 3D RTN, and oracle submissions.

Usage:
    python -m env.calibrate_variants --tier fast [--update-tasks] [--task <id>]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from env.grader import grade_pipeline


ENV_DIR = Path(__file__).resolve().parent
TASKS_PATH = ENV_DIR / "tasks.json"
MATRIX_PATH = ENV_DIR / "calibration_matrix.json"
STARTER_PATH = ENV_DIR / "workspace_template" / "pipeline.py"
RTN_PATH = ENV_DIR / "rtn_baseline.py"
ORACLE_PATH = ENV_DIR / "oracle_solution.py"


def _compute_reward(kl: float, tau_kl: float, beta: float) -> tuple[bool, float]:
    passed = kl <= tau_kl
    if passed:
        return True, 1.0
    return False, round(float(math.exp(-beta * max(0.0, kl - tau_kl))), 6)


def calibrate_task(task: dict[str, Any], update_task: bool = False) -> dict[str, Any]:
    task_id = task["task_id"]
    beta = float(task.get("beta", 50.0))

    starter_res = grade_pipeline(STARTER_PATH, task)
    assert starter_res.get("pass") is False, f"{task_id}: starter unexpectedly passed: {starter_res}"
    err_str = str(starter_res.get("error") or "")
    assert "MissingLayers" in err_str, f"{task_id}: starter did not fail with MissingLayers: {starter_res}"

    rtn_res = grade_pipeline(RTN_PATH, task)
    assert rtn_res.get("error") is None, f"{task_id}: RTN baseline errored: {rtn_res}"

    oracle_res = grade_pipeline(ORACLE_PATH, task)
    assert oracle_res.get("error") is None, f"{task_id}: oracle errored: {oracle_res}"

    rtn_kl = float(rtn_res["rollout_kl"])
    oracle_kl = float(oracle_res["rollout_kl"])
    gap = rtn_kl - oracle_kl
    assert gap > 0.0, f"{task_id}: oracle_kl ({oracle_kl}) did not beat rtn_kl ({rtn_kl})"

    tau_kl = round(oracle_kl + 0.35 * gap, 4)
    oracle_pass, oracle_reward = _compute_reward(oracle_kl, tau_kl, beta)
    rtn_pass, rtn_reward = _compute_reward(rtn_kl, tau_kl, beta)

    assert oracle_pass and oracle_reward == 1.0, (
        f"{task_id}: oracle failed under calibrated tau_kl={tau_kl} (oracle_kl={oracle_kl})"
    )
    assert not rtn_pass, (
        f"{task_id}: rtn unexpectedly passed under calibrated tau_kl={tau_kl} (rtn_kl={rtn_kl})"
    )

    rtn_res = {**rtn_res, "pass": rtn_pass, "reward": rtn_reward}
    oracle_res = {**oracle_res, "pass": oracle_pass, "reward": oracle_reward}

    if update_task:
        task["tau_kl"] = tau_kl
        task["beta"] = beta

    return {
        "task_id": task_id,
        "fmt": task["fmt"],
        "tau_kl": tau_kl,
        "beta": beta,
        "kl_reduction_pct": round(100.0 * gap / max(rtn_kl, 1e-12), 2),
        "starter": starter_res,
        "rtn": rtn_res,
        "oracle": oracle_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate RL-Quant v2.0 task thresholds")
    parser.add_argument("--tier", default="fast", help="Task tier filter (fast, optional_large, all)")
    parser.add_argument("--task", default=None, help="Optional single task_id to calibrate")
    parser.add_argument("--update-tasks", action="store_true", help="Update tau_kl in env/tasks.json")
    args = parser.parse_args()

    raw_tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = raw_tasks["tasks"] if isinstance(raw_tasks, dict) and "tasks" in raw_tasks else raw_tasks

    selected = [
        t for t in tasks
        if (args.task is not None and t["task_id"] == args.task)
        or (args.task is None and (args.tier == "all" or t.get("tier") == args.tier))
    ]

    results = []
    for t in selected:
        row = calibrate_task(t, update_task=args.update_tasks)
        results.append(row)
        print(
            f"[CALIB] {row['task_id']} ({row['fmt']}) | rtn_kl={row['rtn']['rollout_kl']:.4f} (rew={row['rtn']['reward']:.3f}) "
            f"| ora_kl={row['oracle']['rollout_kl']:.4f} (rew={row['oracle']['reward']:.3f}) "
            f"| tau_kl={row['tau_kl']:.4f} (-{row['kl_reduction_pct']:.1f}%)",
            flush=True,
        )

    if args.update_tasks:
        raw_tasks["tasks"] = tasks
        TASKS_PATH.write_text(json.dumps(raw_tasks, indent=2) + "\n", encoding="utf-8")

    MATRIX_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Calibrated {len(results)} tasks -> {MATRIX_PATH}")


if __name__ == "__main__":
    main()
