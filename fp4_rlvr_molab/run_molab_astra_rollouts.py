#!/usr/bin/env python3
"""
GPT-6.3-Astra rollout runner on Molab RTX PRO 6000 GPU.
Supports OpenRouter (/v1/chat/completions, default) and OpenAI (/v1/responses).
Uses Python standard library ONLY (zero local torch).
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MOLAB_URL = "https://sb-49f6eb82d69ca353.sb.molab.run/"
DEFAULT_MOLAB_NOTEBOOK = "nb-9yj5tapvfcyr2txx"
MODEL_SLUG = "gpt-6.3-astra"

ENV_PATH = Path("/Users/rishav/Desktop/seed/.env")
OUT_DIR = Path("/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_molab")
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

TOOLS_RESPONSES = [
    {
        "type": "function",
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "parameters": t["function"]["parameters"],
    }
    for t in TOOLS_CHAT
]


def load_api_key(provider: str) -> str:
    env_var = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
    dotenv_key = "openrouter" if provider == "openrouter" else "open-ai-api"

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    if ENV_PATH.exists():
        for raw_line in ENV_PATH.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(f"{dotenv_key}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f"API key not found in {env_var} or {ENV_PATH} ({dotenv_key}).")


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


def fetch_workspace_files(url: str, notebook: str) -> dict:
    code = """import json
files = {}
for fn in ["README.md", "quant_spec.py", "pipeline.py", "evaluate_local.py"]:
    with open(f"/tmp/rlvr_workspace/{fn}") as f:
        files[fn] = f.read()
print("WORKSPACE_JSON:" + json.dumps(files))
"""
    res = molab_exec(code, url, notebook, timeout=60)
    stdout = res.get("stdout", "")
    for line in stdout.splitlines():
        if line.startswith("WORKSPACE_JSON:"):
            return json.loads(line[len("WORKSPACE_JSON:"):])
    raise RuntimeError(f"Failed to fetch workspace files: {res}")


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


def call_openrouter(api_key: str, messages: list, reasoning_effort: str, max_tokens: int) -> dict:
    payload = {
        "model": "openai/gpt-6.3-astra",
        "messages": messages,
        "tools": TOOLS_CHAT,
        "tool_choice": "auto",
        "reasoning": {"effort": reasoning_effort},
        "max_tokens": max_tokens,
    }
    return _post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload)


def call_openai_responses(api_key: str, input_items: list, reasoning_effort: str, max_output_tokens: int) -> dict:
    payload = {
        "model": "gpt-6.3-astra",
        "input": input_items,
        "tools": TOOLS_RESPONSES,
        "tool_choice": "auto",
        "reasoning": {"effort": reasoning_effort},
        "max_output_tokens": max_output_tokens,
    }
    return _post_json("https://api.openai.com/v1/responses", api_key, payload)


def run_gpu_eval_remote(pipeline_code: str, snippet: str, url: str, notebook: str) -> dict:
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


def grade_remote(pipeline_code: str, url: str, notebook: str, timeout_s: int, tau_kl: float) -> dict:
    code = f"""import json, marimo._code_mode as cm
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


def write_outputs(results: list, out_prefix: str = "astra_molab"):
    ordered = sorted(results, key=lambda r: (r["model"], r["trial"]))
    (OUT_DIR / f"{out_prefix}_rollouts.json").write_text(json.dumps(ordered, indent=2))

    lines = [
        "# GPT-6.3-Astra x Molab RLVR Rollout Report (`OLMoE-1B-7B-0924` MXFP4)",
        "",
        "| Model | Trial | Pass | Reward | Rollout KL | Match % | Heldout PPL | Coverage | Unquant GEMMs | Turns | Reasoning Chars | Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        lines.append(
            f"| `{r['model']}` | {r['trial']} | {'PASS' if r['pass'] else 'FAIL'} | {r['reward']:.4f} | "
            f"{r['rollout_kl']:.4f} | {r['rollout_match']:.1f}% | {r['heldout_ppl']:.2f} | "
            f"{r['gemm_coverage']:.4f} | {r['unquantized_gemms']} | {r['turns']} | {r['reasoning_chars']} | {r['runtime_s']:.1f} |"
        )
    (OUT_DIR / f"{out_prefix}_report.md").write_text("\n".join(lines) + "\n")


def extract_responses_reasoning(output_items: list) -> str:
    parts = []
    for item in output_items:
        if item.get("type") == "reasoning":
            for s in item.get("summary", []):
                if isinstance(s, dict) and s.get("text"):
                    parts.append(s["text"])
            for c in item.get("content", []):
                if isinstance(c, dict) and c.get("text"):
                    parts.append(c["text"])
    return "\n".join(parts)


def run_single_rollout(
    trial: int,
    workspace_files: dict,
    api_key: str,
    args: argparse.Namespace,
) -> dict:
    t_start = time.perf_counter()
    pipeline_code = workspace_files["pipeline.py"]

    system_prompt = (
        "You are an expert ML systems & quantization engineer. "
        "You are working on quantizing `allenai/OLMoE-1B-7B-0924` to hardware-faithful MXFP4 (G=32, FP4 E2M1 + E8M0). "
        "Use the provided tools (`read_file`, `write_pipeline`, `run_gpu_eval`, `finish`) to inspect the workspace, "
        "diagnose the model architecture and quantization errors on the RTX PRO 6000 GPU, implement an accurate "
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
            eval_res = run_gpu_eval_remote(pipeline_code, snip, args.url, args.notebook)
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
            if args.provider == "openrouter":
                resp = call_openrouter(api_key, conv, args.reasoning_effort, args.max_output_tokens)
            else:
                resp = call_openai_responses(api_key, conv, args.reasoning_effort, args.max_output_tokens)
        except Exception as e:
            print(f"[{MODEL_SLUG} trial={trial} turn={turn}] API ERROR: {e}", flush=True)
            turn_logs.append({"turn": turn, "error": str(e)})
            break

        if args.provider == "openrouter":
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
                    "reasoning_chars": len(reasoning),
                    "reasoning_excerpt": reasoning[:300],
                    "tool_calls": tc_names,
                    "tool_summary": "",
                })
                print(
                    f"[{MODEL_SLUG} trial={trial} turn={turn}/{args.max_turns}] "
                    f"tools={tc_names} reasoning_chars={len(reasoning)}",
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
                "reasoning_chars": len(reasoning),
                "reasoning_excerpt": reasoning[:300],
                "tool_calls": tc_names,
                "tool_summary": " | ".join(summaries)[:240],
            })
            print(
                f"[{MODEL_SLUG} trial={trial} turn={turn}/{args.max_turns}] "
                f"tools={tc_names} reasoning_chars={len(reasoning)}",
                flush=True,
            )
        else:
            output_items = resp.get("output", [])
            conv.extend(output_items)
            reasoning = extract_responses_reasoning(output_items)
            tool_calls = [item for item in output_items if item.get("type") == "function_call"]

            tc_names = [tc.get("name") for tc in tool_calls]
            turn_logs.append({
                "turn": turn,
                "reasoning_chars": len(reasoning),
                "reasoning_excerpt": reasoning[:300],
                "tool_calls": tc_names,
            })
            print(
                f"[{MODEL_SLUG} trial={trial} turn={turn}/{args.max_turns}] "
                f"tools={tc_names} reasoning_chars={len(reasoning)}",
                flush=True,
            )

            if not tool_calls:
                conv.append({"role": "user", "content": "Please use a tool or call `finish` to submit your solution."})
                continue

            for tc in tool_calls:
                call_id = tc.get("call_id")
                fn_name = tc.get("name")
                try:
                    args_dict = json.loads(tc.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args_dict = {}
                out_str = execute_tool(fn_name, args_dict)
                conv.append({"type": "function_call_output", "call_id": call_id, "output": out_str})

        if finished:
            break

    sub_name = f"{MODEL_SLUG}_{args.out_prefix}_trial{trial}.py" if args.out_prefix != "astra_molab" else f"{MODEL_SLUG}_trial{trial}.py"
    sub_path = SUB_DIR / sub_name
    sub_path.write_text(pipeline_code)

    grade = grade_remote(pipeline_code, args.url, args.notebook, args.timeout_s, args.tau_kl)
    total_s = round(time.perf_counter() - t_start, 2)
    total_reasoning_chars = sum(t.get("reasoning_chars", 0) for t in turn_logs)

    row = {
        "model": MODEL_SLUG,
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
    update_molab_leaderboard(row, args.url, args.notebook)
    print(
        f"[DONE] {MODEL_SLUG} trial={trial} | pass={row['pass']} reward={row['reward']:.4f} "
        f"KL={row['rollout_kl']:.4f} match={row['rollout_match']:.1f}% cov={row['gemm_coverage']:.4f} "
        f"turns={row['turns']} ({total_s:.1f}s)",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description="Run GPT-6.3-Astra rollouts on Molab.")
    parser.add_argument("--provider", choices=["openrouter", "openai"], default="openrouter")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--tau-kl", type=float, default=5.0)
    parser.add_argument("--timeout-s", type=int, default=75)
    parser.add_argument("--url", type=str, default=DEFAULT_MOLAB_URL)
    parser.add_argument("--notebook", type=str, default=DEFAULT_MOLAB_NOTEBOOK)
    parser.add_argument("--reasoning-effort", type=str, default="max")
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    parser.add_argument("--out-prefix", type=str, default="astra_molab")
    args = parser.parse_args()

    if not os.environ.get("MARIMO_TOKEN"):
        print("ERROR: MARIMO_TOKEN not set in environment.", file=sys.stderr)
        sys.exit(1)

    api_key = load_api_key(args.provider)

    print("Fetching workspace files from Molab...", flush=True)
    workspace_files = fetch_workspace_files(args.url, args.notebook)
    print(f"Fetched {list(workspace_files.keys())}", flush=True)

    results = []
    for trial in range(1, args.trials + 1):
        row = run_single_rollout(trial, workspace_files, api_key, args)
        results.append(row)
        write_outputs(results, args.out_prefix)

    print(f"All trials complete! Saved {args.out_prefix}_rollouts.json & {args.out_prefix}_report.md", flush=True)


if __name__ == "__main__":
    main()
