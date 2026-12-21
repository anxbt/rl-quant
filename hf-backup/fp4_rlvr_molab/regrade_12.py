#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path

MOLAB_URL = "https://sb-712f4bcd5d591be9.sb.molab.run/"
MOLAB_NOTEBOOK = "nb-9tsp47p01vwvpyvc"
OUT_DIR = Path("/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_molab")
SUB_DIR = OUT_DIR / "submitted_pipelines"


def molab_exec(py_code: str, timeout: int = 120) -> dict:
    proc = subprocess.run(
        [
            "uvx", "marimo@latest", "pair", "execute",
            "--url", MOLAB_URL, "--notebook", MOLAB_NOTEBOOK, "-f", "-",
        ],
        input=py_code,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=os.environ.copy(),
    )
    out = proc.stdout.strip()
    idx = out.find("{")
    if idx != -1:
        try:
            return json.loads(out[idx:])
        except json.JSONDecodeError:
            pass
    return {"success": proc.returncode == 0, "stdout": out, "stderr": proc.stderr}


def main():
    if not os.environ.get("MARIMO_TOKEN"):
        print("MARIMO_TOKEN not set", file=sys.stderr)
        sys.exit(1)

    rollouts = json.loads((OUT_DIR / "baseten_molab_rollouts.json").read_text())
    updated = []
    for r in rollouts:
        slug = r["model"]
        trial = r["trial"]
        code = (SUB_DIR / f"{slug}_trial{trial}.py").read_text()
        py = f"""import json
_pipe = {json.dumps(code)}
_res = grade_pipeline_code(_pipe, timeout_s=75, tau_kl=5.0)
print("GRADE_JSON:" + json.dumps(_res))
"""
        res = molab_exec(py, timeout=120)
        grade = None
        for line in res.get("stdout", "").splitlines():
            if line.startswith("GRADE_JSON:"):
                grade = json.loads(line[len("GRADE_JSON:"):])
                break
        if grade is None:
            grade = {
                "pass": False, "reward": 0.0, "rollout_kl": 999.0, "rollout_match": 0.0,
                "heldout_ppl": 999999.0, "gemm_coverage": 0.0, "sealed_gemms": 0,
                "unquantized_gemms": 0, "runtime_s": 0.0, "error": f"MolabError: {res.get('stderr', '')[:200]}",
            }
        new_r = {**r, **grade}
        updated.append(new_r)
        print(
            f"[REGRADED] {slug} trial={trial} | pass={new_r['pass']} reward={new_r['reward']:.4f} "
            f"KL={new_r['rollout_kl']:.4f} match={new_r['rollout_match']:.1f}% PPL={new_r['heldout_ppl']:.2f} "
            f"sealed={new_r['sealed_gemms']} err={new_r.get('error')}",
            flush=True,
        )

    (OUT_DIR / "baseten_molab_rollouts.json").write_text(json.dumps(updated, indent=2))

    # Update Molab leaderboard Cell 5
    lb_py = f"""import marimo._code_mode as cm
with open("/tmp/rlvr_workspace/leaderboard.json", "w") as _f:
    _f.write({json.dumps(json.dumps(updated))})
async with cm.get_context() as ctx:
    ctx.run_cell("lEQa")
"""
    molab_exec(lb_py, timeout=60)

    lines = [
        "# Baseten x Molab RLVR Rollout Report (`OLMoE-1B-7B-0924` MXFP4)",
        "",
        "| Model | Trial | Pass | Reward | Rollout KL | Match % | Heldout PPL | Sealed GEMMs | Unquant GEMMs | Turns | Reasoning Chars | Error |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in updated:
        err = (r.get("error") or "-")[:60]
        lines.append(
            f"| `{r['model']}` | {r['trial']} | {'PASS' if r['pass'] else 'FAIL'} | {r['reward']:.4f} | "
            f"{r['rollout_kl']:.4f} | {r['rollout_match']:.1f}% | {r['heldout_ppl']:.2f} | "
            f"{r['sealed_gemms']} | {r['unquantized_gemms']} | {r['turns']} | {r['reasoning_chars']} | {err} |"
        )
    (OUT_DIR / "baseten_molab_report.md").write_text("\n".join(lines) + "\n")
    print("Re-grading complete!", flush=True)


if __name__ == "__main__":
    main()
