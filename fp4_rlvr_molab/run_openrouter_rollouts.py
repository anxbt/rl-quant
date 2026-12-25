#!/usr/bin/env python3
"""
Unified OpenRouter frontier rollout runner for FP4 RLVR quantization tasks.
Supports Molab remote GPU (--backend molab) and local/SSH/Docker GPU (--backend local).
Uses Python standard library ONLY (zero local torch).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MOLAB_URL = "https://sb-49f6eb82d69ca353.sb.molab.run/"
DEFAULT_MOLAB_NOTEBOOK = "nb-9yj5tapvfcyr2txx"
DEFAULT_MODELS = "openai/gpt-6.3-astra,deepseek/deepseek-r1-0528,z-ai/glm-5.4,moonshotai/kimi-k3.1-pro"

ENV_PATH = Path("/Users/rishav/Desktop/seed/.env")
OUT_DIR = Path("/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_molab")
DEFAULT_ENV_DIR = OUT_DIR / "env"
SUB_DIR = OUT_DIR / "submitted_pipelines"
SUB_DIR.mkdir(parents=True, exist_ok=True)

MOLAB_LOCK = threading.Lock()
LEADERBOARD_LOCK = threading.Lock()
LEADERBOARD_ROWS = []

TOOLS_CHAT = [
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
            "description": "Run 'evaluate_local' (default prefill PPL check on calib_data[:4]) or a custom diagnostic Python snippet on the GPU with model, calib_data, quant_spec, and quantize_model in scope.",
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


def load_openrouter_key() -> str:
    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val
    if ENV_PATH.exists():
        for raw_line in ENV_PATH.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("openrouter="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f"OpenRouter API key not found in OPENROUTER_API_KEY or {ENV_PATH} (openrouter=...).")


def load_task_defaults(env_dir: Path, task_name: str) -> tuple[float, int]:
    tau_kl = 5.0
    timeout_s = 75
    tasks_path = env_dir / "tasks.json"
    if tasks_path.exists():
        try:
            data = json.loads(tasks_path.read_text())
            tasks = data.get("tasks", data) if isinstance(data, dict) else {}
            if isinstance(tasks, dict) and task_name in tasks:
                cfg = tasks[task_name]
                tau_kl = float(cfg.get("tau_kl", tau_kl))
                timeout_s = int(cfg.get("timeout_s", timeout_s))
        except Exception:
            pass
    return tau_kl, timeout_s


def _post_json(endpoint: str, api_key: str, payload: dict, retries: int = 4) -> dict:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_err = f"HTTP {e.code}: {err_body[:500]}"
            if e.code == 429 and "credit_balance_exhausted" in err_body:
                raise RuntimeError(last_err)
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 30))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 30))
                continue
            raise RuntimeError(last_err)
    raise RuntimeError(last_err or "Unknown API error")


def call_openrouter(
    api_key: str,
    model: str,
    messages: list,
    reasoning_effort: str,
    max_tokens: int,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOLS_CHAT,
        "tool_choice": "auto",
        "reasoning": {"effort": reasoning_effort},
        "usage": {"include": True},
        "max_tokens": max_tokens,
    }
    return _post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload)


# --- Molab Backend ---

def molab_exec(py_code: str, url: str, notebook: str, timeout: int = 120) -> dict:
    with MOLAB_LOCK:
        proc = subprocess.run(
            [
                "uvx",
                "marimo@latest",
                "pair",
                "execute",
                "--url",
                url,
                "--notebook",
                notebook,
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
    out = proc.stdout.strip()
    idx = out.find("{")
    if idx != -1:
        try:
            return json.loads(out[idx:])
        except json.JSONDecodeError:
            pass
    return {"success": True, "stdout": out, "stderr": proc.stderr}


def fetch_workspace_files_molab(url: str, notebook: str) -> dict:
    code = """import json
files = {}
for fn in ["README.md", "quant_spec.py", "pipeline.py", "evaluate_local.py"]:
    with open(f"/tmp/rlvr_workspace/{fn}") as f:
        files[fn] = f.read()
print("WORKSPACE_JSON:" + json.dumps(files))
"""
    res = molab_exec(code, url, notebook, timeout=60)
    for line in res.get("stdout", "").splitlines():
        if line.startswith("WORKSPACE_JSON:"):
            return json.loads(line[len("WORKSPACE_JSON:"):])
    raise RuntimeError(f"Failed to fetch workspace files from Molab: {res}")


def run_gpu_eval_molab(pipeline_code: str, snippet: str, url: str, notebook: str) -> dict:
    code = f"""import json
_pipe = {json.dumps(pipeline_code)}
_snip = {json.dumps(snippet)}
_res = run_agent_gpu_eval(_pipe, _snip, timeout_s=45)
print("GPU_EVAL_JSON:" + json.dumps(_res))
"""
    res = molab_exec(code, url, notebook, timeout=90)
    for line in res.get("stdout", "").splitlines():
        if line.startswith("GPU_EVAL_JSON:"):
            return json.loads(line[len("GPU_EVAL_JSON:"):])
    return {"ok": False, "output": "", "error": f"Molab exec error: {res.get('stderr', '')[:400]}"}


def grade_molab(pipeline_code: str, url: str, notebook: str, timeout_s: int, tau_kl: float) -> dict:
    code = f"""import json
_pipe = {json.dumps(pipeline_code)}
_res = grade_pipeline_code(_pipe, timeout_s={int(timeout_s)}, tau_kl={float(tau_kl)})
print("GRADE_JSON:" + json.dumps(_res))
"""
    res = molab_exec(code, url, notebook, timeout=max(100, int(timeout_s) + 45))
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


def update_molab_leaderboard(row: dict, url: str, notebook: str):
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
        molab_exec(code, url, notebook, timeout=45)
    except Exception:
        pass


# --- Local / SSH / Docker GPU Backend ---

def fetch_workspace_files_local(env_dir: Path) -> dict:
    files = {}
    for fn in ["README.md", "quant_spec.py", "pipeline.py", "evaluate_local.py"]:
        p = env_dir / fn
        if p.exists():
            files[fn] = p.read_text()
        else:
            files[fn] = f"# {fn} not found in {env_dir}"
    return files


def run_gpu_eval_local(env_dir: Path, pipeline_code: str, snippet: str, timeout_s: int = 45) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(pipeline_code)
        tmp_pipe = tf.name
    try:
        if snippet.strip() == "evaluate_local":
            cmd = [sys.executable, str(env_dir / "evaluate_local.py"), "--pipeline", tmp_pipe]
        else:
            runner = (
                f"import importlib.util, quant_spec\n"
                f"spec = importlib.util.spec_from_file_location('pipeline', {json.dumps(tmp_pipe)})\n"
                f"mod = importlib.util.module_from_spec(spec)\n"
                f"spec.loader.exec_module(mod)\n"
                f"quantize_model = mod.quantize_model\n"
                + snippet
            )
            cmd = [sys.executable, "-c", runner]
        proc = subprocess.run(
            cmd,
            cwd=str(env_dir),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "output": proc.stdout[-4000:],
            "error": proc.stderr[-2000:] if proc.returncode != 0 else "",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "", "error": f"Timeout after {timeout_s}s"}
    except Exception as e:
        return {"ok": False, "output": "", "error": str(e)}
    finally:
        try:
            os.unlink(tmp_pipe)
        except OSError:
            pass


def grade_local(env_dir: Path, pipeline_code: str, timeout_s: int, tau_kl: float, task: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(pipeline_code)
        tmp_pipe = tf.name
    try:
        cmd = [
            sys.executable,
            str(env_dir / "grade.py"),
            "--pipeline",
            tmp_pipe,
            "--tau-kl",
            str(tau_kl),
            "--timeout-s",
            str(timeout_s),
            "--task",
            task,
            "--json",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(env_dir),
            text=True,
            capture_output=True,
            timeout=max(60, int(timeout_s) + 30),
        )
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)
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
            "error": f"grade.py failed (rc={proc.returncode}): {proc.stderr[-400:]}",
        }
    except Exception as e:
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
            "error": str(e),
        }
    finally:
        try:
            os.unlink(tmp_pipe)
        except OSError:
            pass


def write_outputs(results: list, out_prefix: str):
    ordered = sorted(results, key=lambda r: (r["model"], r["trial"]))
    (OUT_DIR / f"{out_prefix}_rollouts.json").write_text(json.dumps(ordered, indent=2))

    lines = [
        f"# OpenRouter Frontier RLVR Rollout Report (`{out_prefix}`)",
        "",
        "| Model | Trial | Pass | Reward | Rollout KL | Match % | Heldout PPL | Coverage | Unquant GEMMs | Turns | Reasoning Tok | Cost ($) | Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        lines.append(
            f"| `{r['model']}` | {r['trial']} | {'PASS' if r['pass'] else 'FAIL'} | {r['reward']:.4f} | "
            f"{r['rollout_kl']:.4f} | {r['rollout_match']:.1f}% | {r['heldout_ppl']:.2f} | "
            f"{r['gemm_coverage']:.4f} | {r['unquantized_gemms']} | {r['turns']} | "
            f"{r['reasoning_tokens']} | ${r['cost_usd']:.4f} | {r['runtime_s']:.1f} |"
        )
    (OUT_DIR / f"{out_prefix}_report.md").write_text("\n".join(lines) + "\n")


def run_single_rollout(
    model: str,
    trial: int,
    workspace_files: dict,
    api_key: str,
    args: argparse.Namespace,
) -> dict:
    t_start = time.perf_counter()
    pipeline_code = workspace_files["pipeline.py"]
    model_slug = model.replace("/", "__").replace(":", "_")

    system_prompt = (
        "You are an expert ML systems & quantization engineer. "
        f"You are working on task `{args.task}`: quantizing `allenai/OLMoE-1B-7B-0924` to hardware-faithful MXFP4 (G=32, FP4 E2M1 + E8M0). "
        "Use the provided tools (`read_file`, `write_pipeline`, `run_gpu_eval`, `finish`) to inspect the workspace, "
        "diagnose the model architecture and quantization errors on the GPU, implement an accurate "
        "`quantize_model(model, calib_data, fmt='mxfp4')` in `pipeline.py`, and call `finish` when ready."
    )
    user_prompt = "Start by reading `README.md`, `quant_spec.py`, `pipeline.py`, and `evaluate_local.py`, then diagnose and fix `pipeline.py`."

    conv = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    turn_logs = []
    finished = False
    finish_summary = ""
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_cost_usd = 0.0

    def execute_tool(fn_name: str, args_dict: dict) -> str:
        nonlocal pipeline_code, finish_summary, finished
        if fn_name == "read_file":
            fn = args_dict.get("file", "README.md")
            return pipeline_code if fn == "pipeline.py" else workspace_files.get(fn, f"Unknown file: {fn}")
        if fn_name == "write_pipeline":
            pipeline_code = args_dict.get("code", pipeline_code)
            return f"Updated pipeline.py ({len(pipeline_code)} chars)."
        if fn_name == "run_gpu_eval":
            snip = args_dict.get("python_snippet", "evaluate_local")
            if args.backend == "molab":
                eval_res = run_gpu_eval_molab(pipeline_code, snip, args.url, args.notebook)
            else:
                eval_res = run_gpu_eval_local(Path(args.env_dir), pipeline_code, snip, timeout_s=45)
            return json.dumps(eval_res)
        if fn_name == "finish":
            finish_summary = args_dict.get("summary", "")
            finished = True
            return "Submitted for official grading."
        return f"Unknown tool: {fn_name}"

    def format_tool_output(out_str: str, turn_num: int) -> str:
        remaining = args.max_turns - turn_num
        suffix = f"\n\n[Turns remaining: {remaining}/{args.max_turns}]"
        if remaining <= 4:
            suffix += f"\nWARNING: Only {remaining} turns left — call write_pipeline with your best complete implementation and then call finish now."
        return out_str + suffix

    for turn in range(1, args.max_turns + 1):
        try:
            resp = call_openrouter(api_key, model, conv, args.reasoning_effort, args.max_output_tokens)
        except Exception as e:
            print(f"[{model} trial={trial} turn={turn}] API ERROR: {e}", flush=True)
            turn_logs.append({"turn": turn, "error": str(e)})
            break

        usage = resp.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        r_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        turn_cost = float(usage.get("cost") or 0.0)
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok
        total_reasoning_tokens += r_tok
        total_cost_usd += turn_cost

        msg = resp["choices"][0]["message"]
        reasoning = msg.get("reasoning") or ""
        reasoning_details = msg.get("reasoning_details")
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        assistant_msg = {"role": "assistant", "content": content}
        if reasoning:
            assistant_msg["reasoning"] = reasoning
        if reasoning_details is not None:
            assistant_msg["reasoning_details"] = reasoning_details
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        conv.append(assistant_msg)

        tc_names = [tc["function"]["name"] for tc in tool_calls]
        if not tool_calls:
            turn_logs.append({
                "turn": turn,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "reasoning_tokens": r_tok,
                "cost_usd": turn_cost,
                "reasoning_chars": len(reasoning),
                "tool_calls": tc_names,
                "tool_summary": "",
            })
            print(
                f"[{model} trial={trial} turn={turn}/{args.max_turns}] "
                f"tools={tc_names} r_tok={r_tok} cost=${turn_cost:.4f}",
                flush=True,
            )
            conv.append({"role": "user", "content": "Please use a tool or call `finish` to submit your solution."})
            continue

        summaries = []
        for tc in tool_calls:
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            try:
                args_dict = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args_dict = {}
            out_str = execute_tool(fn_name, args_dict)
            summaries.append(f"{fn_name}: {out_str[:120]}")
            conv.append({"role": "tool", "tool_call_id": tc_id, "content": format_tool_output(out_str, turn)})

        turn_logs.append({
            "turn": turn,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
            "cost_usd": turn_cost,
            "reasoning_chars": len(reasoning),
            "tool_calls": tc_names,
            "tool_summary": " | ".join(summaries)[:240],
        })
        print(
            f"[{model} trial={trial} turn={turn}/{args.max_turns}] "
            f"tools={tc_names} r_tok={r_tok} cost=${turn_cost:.4f}",
            flush=True,
        )

        if finished:
            break

    sub_path = SUB_DIR / f"{model_slug}_{args.out_prefix}_trial{trial}.py"
    sub_path.write_text(pipeline_code)

    if args.backend == "molab":
        grade = grade_molab(pipeline_code, args.url, args.notebook, args.timeout_s, args.tau_kl)
    else:
        grade = grade_local(Path(args.env_dir), pipeline_code, args.timeout_s, args.tau_kl, args.task)

    total_s = round(time.perf_counter() - t_start, 2)
    row = {
        "model": model,
        "trial": trial,
        "task": args.task,
        "backend": args.backend,
        "pass": grade.get("pass", False),
        "reward": grade.get("reward", 0.0),
        "rollout_kl": grade.get("rollout_kl", 999.0),
        "rollout_match": grade.get("rollout_match", 0.0),
        "heldout_ppl": grade.get("heldout_ppl", 999999.0),
        "gemm_coverage": grade.get("gemm_coverage", 0.0),
        "sealed_gemms": grade.get("sealed_gemms", 0),
        "unquantized_gemms": grade.get("unquantized_gemms", 0),
        "turns": len(turn_logs),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "cost_usd": round(total_cost_usd, 6),
        "runtime_s": total_s,
        "error": grade.get("error"),
        "finish_summary": finish_summary[:300],
        "turn_logs": turn_logs,
    }
    if args.backend == "molab":
        update_molab_leaderboard(row, args.url, args.notebook)

    print(
        f"[DONE] {model} trial={trial} | pass={row['pass']} reward={row['reward']:.4f} "
        f"KL={row['rollout_kl']:.4f} match={row['rollout_match']:.1f}% cov={row['gemm_coverage']:.4f} "
        f"cost=${row['cost_usd']:.4f} turns={row['turns']} ({total_s:.1f}s)",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Unified OpenRouter frontier rollout runner.")
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS, help="Comma-separated OpenRouter model IDs.")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"], default="high")
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    parser.add_argument("--task", type=str, default="olmoe_mxfp4_g32_base")
    parser.add_argument("--tau-kl", type=float, default=None)
    parser.add_argument("--timeout-s", type=int, default=None)
    parser.add_argument("--backend", choices=["molab", "local"], default="molab")
    parser.add_argument("--url", type=str, default=DEFAULT_MOLAB_URL)
    parser.add_argument("--notebook", type=str, default=DEFAULT_MOLAB_NOTEBOOK)
    parser.add_argument("--env-dir", type=str, default=str(DEFAULT_ENV_DIR))
    parser.add_argument("--out-prefix", type=str, default="openrouter_frontier")
    args = parser.parse_args()

    default_tau, default_timeout = load_task_defaults(Path(args.env_dir), args.task)
    if args.tau_kl is None:
        args.tau_kl = default_tau
    if args.timeout_s is None:
        args.timeout_s = default_timeout

    if args.backend == "molab" and not os.environ.get("MARIMO_TOKEN"):
        print("ERROR: MARIMO_TOKEN not set in environment for --backend molab.", file=sys.stderr)
        sys.exit(1)

    api_key = load_openrouter_key()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.backend == "molab":
        print("Fetching workspace files from Molab...", flush=True)
        workspace_files = fetch_workspace_files_molab(args.url, args.notebook)
    else:
        print(f"Loading workspace files from {args.env_dir}...", flush=True)
        workspace_files = fetch_workspace_files_local(Path(args.env_dir))
    print(f"Loaded {list(workspace_files.keys())}", flush=True)

    results = []
    for model in models:
        for trial in range(1, args.trials + 1):
            row = run_single_rollout(model, trial, workspace_files, api_key, args)
            results.append(row)
            write_outputs(results, args.out_prefix)

    print(f"All rollouts complete! Saved {args.out_prefix}_rollouts.json & {args.out_prefix}_report.md", flush=True)


if __name__ == "__main__":
    main()
