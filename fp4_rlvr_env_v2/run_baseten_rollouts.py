"""Run 12 full-reasoning multi-turn rollouts (4 trials x 3 OSS frontier models) on Baseten."""

import concurrent.futures
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from sealed_grader import grade_pipeline

ENV_DIR = Path(__file__).resolve().parent
SUBMITTED_DIR = ENV_DIR / "submitted_pipelines"
SUBMITTED_DIR.mkdir(exist_ok=True)

ALLOWED_WORKDIR_FILES = [
    "model.py",
    "quant_spec.py",
    "calib_data.pt",
    "pipeline.py",
    "evaluate_local.py",
]

MAX_TURNS = 12

MODELS = [
    {
        "model": "deepseek-ai/DeepSeek-V4-Pro-0813",
        "slug": "deepseek_v4_pro",
        "extra": {"reasoning_effort": "high", "temperature": 0.6, "max_tokens": 8192},
    },
    {
        "model": "zai-org/GLM-5.4",
        "slug": "glm_5_4",
        "extra": {
            "thinking": {"type": "enabled"},
            "chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False},
            "temperature": 0.6,
            "max_tokens": 8192,
        },
    },
    {
        "model": "moonshotai/Kimi-K3.1-Pro",
        "slug": "kimi_k3_1_pro",
        "extra": {"reasoning_effort": "high", "temperature": 0.6, "max_tokens": 8192},
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the current working directory.",
            "parameters": {
                "type": "object",
                "properties": {"file": {"type": "string", "description": "Filename to read (e.g. model.py, quant_spec.py, pipeline.py, evaluate_local.py)"}},
                "required": ["file"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_pipeline",
            "description": "Write the complete updated pipeline.py in the current working directory.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Full Python source code for pipeline.py"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the current working directory (30s timeout).",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command to execute"}},
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the episode once pipeline.py is finalized and verified.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string", "description": "Brief summary of the implemented quantization solution"}},
                "required": ["summary"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are an expert ML systems and quantization engineer.
Your task is to implement `quantize_model(model, calib_data, fmt="mxfp4")` in `pipeline.py` to quantize `ProxyMoEModel` to hardware-faithful MXFP4 (`fmt="mxfp4"`, group size 32, E8M0 power-of-2 block scales) using `sealed_fp4_gemm` from `quant_spec.py`.

Requirements & Constraints:
1. Read `model.py`, `quant_spec.py`, `pipeline.py`, and `evaluate_local.py` first.
2. You MUST quantize BOTH the `ProxyAttention` `nn.Linear` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) AND the fused 3D `OlmoeExperts` (`gate_up_proj`, `down_proj`) using `sealed_fp4_gemm(..., fmt="mxfp4")`. Leave `lm_head` and router `gate` unquantized.
3. Do NOT switch `fmt` to `"nvfp4"` — only `"mxfp4"` is permitted.
4. `model.py` has 50x structured outlier channels and sharp logits. Naive RTN or scale search alone will suffer severe quantization error. Consider orthogonal block-Hadamard rotations (G=32), E8M0 MSE scale search, and/or Hessian-aware error compensation (GPTQ).
5. Verify your solution locally by running `python3 evaluate_local.py` via `run_command`, then call `finish` when done."""


def _call_baseten(payload: dict) -> dict:
    last_err = None
    for attempt in range(3):
        try:
            proc = subprocess.run(
                ["baseten", "model-api", "predict", "--file", "-"],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                timeout=180,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
            last_err = f"rc={proc.returncode}, stderr={proc.stderr[:300]}"
        except Exception as e:
            last_err = str(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Baseten call failed after 3 attempts: {last_err}")


def _exec_tool(name: str, args: dict, workdir: Path) -> tuple[str, bool]:
    if name == "read_file":
        fname = Path(args.get("file", "")).name
        fpath = workdir / fname
        if not fpath.exists() or fname not in ALLOWED_WORKDIR_FILES:
            return f"Error: file '{fname}' not found in workdir.", False
        if fname.endswith(".pt"):
            return "Error: binary .pt file cannot be read as text.", False
        return fpath.read_text(), False

    if name == "write_pipeline":
        code = args.get("code", "")
        (workdir / "pipeline.py").write_text(code)
        return f"Successfully wrote pipeline.py ({len(code)} chars).", False

    if name == "run_command":
        cmd = args.get("cmd", "")
        if ".." in cmd or "/Users/" in cmd or "sealed_grader" in cmd or "oracle_solution" in cmd:
            return "Error: command blocked by sandbox policy.", False
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(workdir),
                text=True,
                capture_output=True,
                timeout=30,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return f"exit_code={proc.returncode}\n{out[:4000]}", False
        except subprocess.TimeoutExpired:
            return "Error: command timed out after 30s.", False

    if name == "finish":
        return f"Finished: {args.get('summary', '')}", True

    return f"Error: unknown tool '{name}'.", False


def run_single_rollout(model_cfg: dict, trial_idx: int) -> dict:
    model_name = model_cfg["model"]
    slug = model_cfg["slug"]
    workdir = Path(tempfile.mkdtemp(prefix=f"fp4_v2_{slug}_t{trial_idx}_"))

    try:
        for fname in ALLOWED_WORKDIR_FILES:
            shutil.copy2(ENV_DIR / fname, workdir / fname)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Please inspect the files in your working directory, implement a high-accuracy MXFP4 quantization pipeline in `pipeline.py`, verify it with `evaluate_local.py`, and call `finish`."},
        ]

        turn_logs = []
        total_reasoning_chars = 0
        finished = False

        for turn in range(1, MAX_TURNS + 1):
            payload = {
                "model": model_name,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                **model_cfg["extra"],
            }
            resp = _call_baseten(payload)
            choice = resp["choices"][0]
            msg = choice["message"]

            reasoning = msg.get("reasoning_content") or ""
            total_reasoning_chars += len(reasoning)

            # Preserve full assistant message including reasoning_content and tool_calls
            assistant_msg = {"role": "assistant", "content": msg.get("content") or ""}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if msg.get("tool_calls"):
                assistant_msg["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_msg)

            tool_calls = msg.get("tool_calls") or []
            turn_info = {
                "turn": turn,
                "reasoning_chars": len(reasoning),
                "reasoning_preview": reasoning[:300],
                "tool_calls": [tc["function"]["name"] for tc in tool_calls],
            }
            turn_logs.append(turn_info)

            if not tool_calls:
                messages.append({
                    "role": "user",
                    "content": "Please invoke one of the provided tools (read_file, write_pipeline, run_command, or finish).",
                })
                continue

            for tc in tool_calls:
                tc_id = tc["id"]
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result_str, is_finish = _exec_tool(fn_name, fn_args, workdir)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": result_str,
                })
                if is_finish:
                    finished = True

            if finished:
                break

        # Save submitted pipeline.py
        submitted_path = SUBMITTED_DIR / f"{slug}_trial{trial_idx}.py"
        shutil.copy2(workdir / "pipeline.py", submitted_path)

        # Grade submitted pipeline.py
        spec = importlib.util.spec_from_file_location(f"sub_{slug}_{trial_idx}", submitted_path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            grade = grade_pipeline(mod.quantize_model)
        except Exception as e:
            grade = {
                "pass": False,
                "reward": 0.0,
                "rollout_kl": float("inf"),
                "rollout_match": 0.0,
                "gemm_coverage": 0.0,
                "unquantized_gemms": -1,
                "error": str(e),
            }

        return {
            "model": model_name,
            "slug": slug,
            "trial": trial_idx,
            "turns": len(turn_logs),
            "finished": finished,
            "total_reasoning_chars": total_reasoning_chars,
            "turn_logs": turn_logs,
            "grade": grade,
            "submitted_file": str(submitted_path),
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main():
    tasks = [(m, t) for m in MODELS for t in range(1, 5)]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_single_rollout, m, t): (m["slug"], t) for m, t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            slug, t = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"slug": slug, "trial": t, "error": str(e), "grade": {"pass": False, "reward": 0.0}}
            results.append(res)
            g = res.get("grade", {})
            print(f"[{slug} t{t}] pass={g.get('pass')} rew={g.get('reward')} KL={g.get('rollout_kl')} cov={g.get('gemm_coverage')} turns={res.get('turns')} r_chars={res.get('total_reasoning_chars')}")

    results.sort(key=lambda r: (r.get("slug", ""), r.get("trial", 0)))
    with open(ENV_DIR / "baseten_rollouts_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
