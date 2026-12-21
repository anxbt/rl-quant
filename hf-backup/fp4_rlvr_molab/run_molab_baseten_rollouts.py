#!/usr/bin/env python3
"""
12-rollout Baseten OSS frontier evaluation (4 trials x 3 models)
with 100% of PyTorch computation running remotely on Molab RTX PRO 6000 GPU.
Uses Python standard library ONLY (zero local torch).
"""

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

MOLAB_URL = "https://sb-712f4bcd5d591be9.sb.molab.run/"
MOLAB_NOTEBOOK = "nb-9tsp47p01vwvpyvc"
MAX_TURNS = 10
N_TRIALS = 4

OUT_DIR = Path("/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_molab")
SUB_DIR = OUT_DIR / "submitted_pipelines"
SUB_DIR.mkdir(parents=True, exist_ok=True)

MOLAB_LOCK = threading.Lock()
LEADERBOARD_LOCK = threading.Lock()
LEADERBOARD_ROWS = []

MODELS = [
    {
        "id": "deepseek-ai/DeepSeek-V4-Pro-0813",
        "slug": "DeepSeek-V4-Pro-0813",
        "extra_body": {"reasoning_effort": "high", "temperature": 0.6, "max_tokens": 8192},
    },
    {
        "id": "zai-org/GLM-5.4",
        "slug": "GLM-5.4",
        "extra_body": {
            "thinking": {"type": "enabled"},
            "chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False},
            "temperature": 0.6,
            "max_tokens": 8192,
        },
    },
    {
        "id": "moonshotai/Kimi-K3.1-Pro",
        "slug": "Kimi-K3.1-Pro",
        "extra_body": {"reasoning_effort": "high", "temperature": 0.6, "max_tokens": 8192},
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file: 'README.md', 'quant_spec.py', 'pipeline.py', or 'evaluate_local.py'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "enum": ["README.md", "quant_spec.py", "pipeline.py", "evaluate_local.py"],
                    }
                },
                "required": ["file"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_pipeline",
            "description": "Write your updated quantize_model(model, calib_data, fmt='mxfp4') implementation to pipeline.py.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete Python source code for pipeline.py."}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_gpu_eval",
            "description": "Run 'evaluate_local' (default prefill PPL check on calib_data[:4]) or a custom diagnostic Python snippet on the Molab RTX PRO 6000 GPU with model, calib_data, quant_spec, and quantize_model in scope.",
            "parameters": {
                "type": "object",
                "properties": {
                    "python_snippet": {
                        "type": "string",
                        "description": "Either 'evaluate_local' or a custom Python diagnostic snippet.",
                    }
                },
                "required": ["python_snippet"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit your final pipeline.py for official grading and end the episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of your solution."}
                },
                "required": ["summary"],
            },
        },
    },
]


def molab_exec(py_code: str, timeout: int = 120) -> dict:
    with MOLAB_LOCK:
        proc = subprocess.run(
            [
                "uvx",
                "marimo@latest",
                "pair",
                "execute",
                "--url",
                MOLAB_URL,
                "--notebook",
                MOLAB_NOTEBOOK,
                "-f",
                "-",
            ],
            input=py_code,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=os.environ.copy(),
        )
    if proc.returncode != 0:
        return {"success": False, "stdout": proc.stdout, "stderr": proc.stderr}
    # Parse JSON output from marimo pair execute
    out = proc.stdout.strip()
    idx = out.find("{")
    if idx != -1:
        try:
            return json.loads(out[idx:])
        except json.JSONDecodeError:
            pass
    return {"success": True, "stdout": out, "stderr": proc.stderr}


def fetch_workspace_files() -> dict:
    code = """import json
files = {}
for fn in ["README.md", "quant_spec.py", "pipeline.py", "evaluate_local.py"]:
    with open(f"/tmp/rlvr_workspace/{fn}") as f:
        files[fn] = f.read()
print("WORKSPACE_JSON:" + json.dumps(files))
"""
    res = molab_exec(code, timeout=60)
    stdout = res.get("stdout", "")
    for line in stdout.splitlines():
        if line.startswith("WORKSPACE_JSON:"):
            return json.loads(line[len("WORKSPACE_JSON:"):])
    raise RuntimeError(f"Failed to fetch workspace files: {res}")


def call_baseten(model_id: str, messages: list, extra_body: dict) -> dict:
    payload = {
        "model": model_id,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        **extra_body,
    }
    proc = subprocess.run(
        ["baseten", "model-api", "predict", "--file", "-"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"baseten CLI error ({proc.returncode}): {proc.stderr[:500]}")
    return json.loads(proc.stdout)


def run_gpu_eval_remote(pipeline_code: str, snippet: str) -> dict:
    code = f"""import json
_pipe = {json.dumps(pipeline_code)}
_snip = {json.dumps(snippet)}
_res = run_agent_gpu_eval(_pipe, _snip, timeout_s=45)
print("GPU_EVAL_JSON:" + json.dumps(_res))
"""
    res = molab_exec(code, timeout=90)
    for line in res.get("stdout", "").splitlines():
        if line.startswith("GPU_EVAL_JSON:"):
            return json.loads(line[len("GPU_EVAL_JSON:"):])
    return {"ok": False, "output": "", "error": f"Molab exec error: {res.get('stderr', '')[:400]}"}


def grade_remote(pipeline_code: str, model_slug: str, trial: int, turns: int) -> dict:
    code = f"""import json, marimo._code_mode as cm
_pipe = {json.dumps(pipeline_code)}
_res = grade_pipeline_code(_pipe, timeout_s=55, tau_kl=0.28)
print("GRADE_JSON:" + json.dumps(_res))
"""
    res = molab_exec(code, timeout=100)
    for line in res.get("stdout", "").splitlines():
        if line.startswith("GRADE_JSON:"):
            return json.loads(line[len("GRADE_JSON:"):])
    return {
        "pass": False,
        "reward": 0.0,
        "rollout_kl": 999.0,
        "rollout_match": 0.0,
        "heldout_ppl": 999999.0,
        "gemm_coverage": 0.0,
        "sealed_gemms": 0,
        "unquantized_gemms": 0,
        "runtime_s": 0.0,
        "error": f"Molab grade error: {res.get('stderr', '')[:400]}",
    }


def update_molab_leaderboard(row: dict):
    with LEADERBOARD_LOCK:
        LEADERBOARD_ROWS.append(row)
        rows_json = json.dumps(LEADERBOARD_ROWS)
    code = f"""import marimo._code_mode as cm
with open("/tmp/rlvr_workspace/leaderboard.json", "w") as _f:
    _f.write({json.dumps(rows_json)})
async with cm.get_context() as ctx:
    ctx.run_cell("lEQa")
"""
    try:
        molab_exec(code, timeout=45)
    except Exception:
        pass


def run_single_rollout(model_cfg: dict, trial: int, workspace_files: dict) -> dict:
    model_id = model_cfg["id"]
    slug = model_cfg["slug"]
    extra_body = model_cfg["extra_body"]
    t_start = time.perf_counter()

    pipeline_code = workspace_files["pipeline.py"]
    system_prompt = (
        "You are an expert ML systems & quantization engineer. "
        "You are working on quantizing `allenai/OLMoE-1B-7B-0924` to hardware-faithful MXFP4 (G=32, FP4 E2M1 + E8M0). "
        "Use the provided tools (`read_file`, `write_pipeline`, `run_gpu_eval`, `finish`) to inspect the workspace, "
        "diagnose the model architecture and quantization errors on the RTX PRO 6000 GPU, implement an accurate "
        "`quantize_model(model, calib_data, fmt='mxfp4')` in `pipeline.py`, and call `finish` when ready."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": "Start by reading `README.md`, `quant_spec.py`, `pipeline.py`, and `evaluate_local.py`, then diagnose and fix `pipeline.py`.",
        },
    ]

    turn_logs = []
    finished = False
    finish_summary = ""

    for turn in range(1, MAX_TURNS + 1):
        try:
            resp = call_baseten(model_id, messages, extra_body)
        except Exception as e:
            turn_logs.append({"turn": turn, "error": str(e)})
            break

        choice = resp["choices"][0]
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        assistant_msg = {"role": "assistant", "content": content}
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        turn_logs.append({
            "turn": turn,
            "reasoning_chars": len(reasoning),
            "reasoning_excerpt": reasoning[:300],
            "tool_calls": [tc["function"]["name"] for tc in tool_calls],
        })

        if not tool_calls:
            messages.append({"role": "user", "content": "Please use a tool or call `finish` to submit your solution."})
            continue

        for tc in tool_calls:
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}

            if fn_name == "read_file":
                fn = args.get("file", "README.md")
                out_str = pipeline_code if fn == "pipeline.py" else workspace_files.get(fn, f"Unknown file: {fn}")
            elif fn_name == "write_pipeline":
                pipeline_code = args.get("code", pipeline_code)
                out_str = f"Updated pipeline.py ({len(pipeline_code)} chars)."
            elif fn_name == "run_gpu_eval":
                snip = args.get("python_snippet", "evaluate_local")
                eval_res = run_gpu_eval_remote(pipeline_code, snip)
                out_str = json.dumps(eval_res)
            elif fn_name == "finish":
                finish_summary = args.get("summary", "")
                finished = True
                out_str = "Submitted for official grading."
            else:
                out_str = f"Unknown tool: {fn_name}"

            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_str})

        if finished:
            break

    # Save submitted pipeline
    sub_path = SUB_DIR / f"{slug}_trial{trial}.py"
    sub_path.write_text(pipeline_code)

    grade = grade_remote(pipeline_code, slug, trial, len(turn_logs))
    total_s = round(time.perf_counter() - t_start, 2)
    total_reasoning_chars = sum(t.get("reasoning_chars", 0) for t in turn_logs)

    row = {
        "model": slug,
        "trial": trial,
        "pass": grade["pass"],
        "reward": grade["reward"],
        "rollout_kl": grade["rollout_kl"],
        "rollout_match": grade["rollout_match"],
        "heldout_ppl": grade["heldout_ppl"],
        "gemm_coverage": grade["gemm_coverage"],
        "sealed_gemms": grade["sealed_gemms"],
        "unquantized_gemms": grade["unquantized_gemms"],
        "turns": len(turn_logs),
        "reasoning_chars": total_reasoning_chars,
        "runtime_s": total_s,
        "error": grade.get("error"),
        "finish_summary": finish_summary[:300],
        "turn_logs": turn_logs,
    }
    update_molab_leaderboard(row)
    print(
        f"[DONE] {slug} trial={trial} | pass={row['pass']} reward={row['reward']:.4f} "
        f"KL={row['rollout_kl']:.4f} match={row['rollout_match']:.1f}% cov={row['gemm_coverage']:.4f} "
        f"turns={row['turns']} ({total_s:.1f}s)",
        flush=True,
    )
    return row


def main():
    if not os.environ.get("MARIMO_TOKEN"):
        print("ERROR: MARIMO_TOKEN not set in environment.", file=sys.stderr)
        sys.exit(1)

    print("Fetching workspace files from Molab...", flush=True)
    workspace_files = fetch_workspace_files()
    print(f"Fetched {list(workspace_files.keys())}", flush=True)

    tasks = []
    for m in MODELS:
        for trial in range(1, N_TRIALS + 1):
            tasks.append((m, trial))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_single_rollout, m, t, workspace_files) for m, t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (r["model"], r["trial"]))
    (OUT_DIR / "baseten_molab_rollouts.json").write_text(json.dumps(results, indent=2))

    # Write markdown report
    lines = [
        "# Baseten x Molab RLVR Rollout Report (`OLMoE-1B-7B-0924` MXFP4)",
        "",
        "| Model | Trial | Pass | Reward | Rollout KL | Match % | Heldout PPL | Coverage | Unquant GEMMs | Turns | Reasoning Chars | Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['model']}` | {r['trial']} | {'PASS' if r['pass'] else 'FAIL'} | {r['reward']:.4f} | "
            f"{r['rollout_kl']:.4f} | {r['rollout_match']:.1f}% | {r['heldout_ppl']:.2f} | "
            f"{r['gemm_coverage']:.4f} | {r['unquantized_gemms']} | {r['turns']} | {r['reasoning_chars']} | {r['runtime_s']:.1f} |"
        )
    (OUT_DIR / "baseten_molab_report.md").write_text("\n".join(lines) + "\n")
    print("All 12 rollouts complete! Saved baseten_molab_rollouts.json & baseten_molab_report.md", flush=True)


if __name__ == "__main__":
    main()
