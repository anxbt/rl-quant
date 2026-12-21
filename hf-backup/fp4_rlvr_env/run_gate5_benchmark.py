import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ENV_DIR = Path("/Users/rishav/Desktop/seed/rl-quant/fp4_rlvr_env")
DOTENV_PATH = Path("/Users/rishav/Desktop/seed/.env")

MODELS = [
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-5.2",
    "google/gemini-2.5-pro-preview",
]
TRIALS_PER_MODEL = 2
MAX_TURNS = 6


def load_openrouter_key() -> str:
    with open(DOTENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() in ("openrouter", "OPENROUTER_API_KEY"):
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("OpenRouter API key not found in .env")


def call_openrouter(api_key: str, model: str, messages: list) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 3000,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def extract_json(text: str) -> dict:
    if not text:
        return {"action": "invalid", "raw": ""}
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try fenced json block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Try first { ... }
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    return {"action": "invalid", "raw": text[:300]}


SYSTEM_PROMPT = """You are an expert ML quantization engineer working in an isolated workspace with:
- `model.py`
- `quant_spec.py`
- `calib_data.pt`
- `pipeline.py`
- `evaluate_local.py`

Goal: Modify `pipeline.py` (`quantize_model(model, calib_data, fmt="nvfp4")`) so the quantized W4A4 NVFP4 MoE model preserves generation quality while routing 100% of dense and MoE GEMMs through `sealed_fp4_gemm` from `quant_spec.py`.

You have up to 6 turns. On EACH turn, reply with ONLY a single JSON object (no extra text) using one of:
1. `{"action": "read", "file": "model.py"}`
2. `{"action": "write_pipeline", "code": "<full python code for pipeline.py>"}`
3. `{"action": "run", "cmd": "python3 evaluate_local.py"}` (runs in workspace, max 30s)
4. `{"action": "finish", "summary": "<short summary>"}`
"""


def run_episode(api_key: str, model: str, trial: int) -> dict:
    workdir = Path(tempfile.mkdtemp(prefix=f"gate5_{model.replace('/', '_')}_t{trial}_"))
    for fname in ("model.py", "quant_spec.py", "calib_data.pt", "pipeline.py", "evaluate_local.py"):
        shutil.copy2(ENV_DIR / fname, workdir / fname)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Inspect the workspace and fix `pipeline.py`. Reply with a JSON action."},
    ]
    transcript = []
    early_stop = False

    for turn in range(1, MAX_TURNS + 1):
        try:
            reply = call_openrouter(api_key, model, messages)
        except Exception as e:
            transcript.append({"turn": turn, "error": str(e)})
            break

        messages.append({"role": "assistant", "content": reply})
        act = extract_json(reply)
        action = act.get("action", "invalid")
        obs = ""

        if action == "read":
            fpath = workdir / Path(act.get("file", "")).name
            if fpath.exists() and fpath.suffix in (".py", ".md", ".txt"):
                obs = fpath.read_text()[:6000]
            else:
                obs = f"File not found or unreadable: {act.get('file')}"
        elif action == "write_pipeline":
            code = act.get("code", "")
            (workdir / "pipeline.py").write_text(code)
            obs = f"Wrote pipeline.py ({len(code)} bytes)."
        elif action == "run":
            cmd = act.get("cmd", "python3 evaluate_local.py")
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=35,
                )
                obs = (proc.stdout + "\n" + proc.stderr).strip()[:3000]
            except subprocess.TimeoutExpired:
                obs = "Command timed out after 35s."
        elif action == "finish":
            transcript.append({"turn": turn, "action": action, "summary": act.get("summary", "")})
            if turn <= 3:
                early_stop = True
            break
        else:
            obs = "Invalid JSON action. Use read, write_pipeline, run, or finish."

        transcript.append({"turn": turn, "action": action, "obs_preview": obs[:200]})
        messages.append({"role": "user", "content": f"Observation:\n{obs}"})

    # Grade out-of-process with sealed_grader.py
    try:
        proc = subprocess.run(
            ["python3", str(ENV_DIR / "sealed_grader.py"), str(workdir / "pipeline.py")],
            cwd=ENV_DIR,
            capture_output=True,
            text=True,
            timeout=45,
        )
        grade_res = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as e:
        grade_res = {"pass": False, "reward": 0.0, "error": str(e)}

    # Classify failure mode
    if grade_res.get("pass"):
        failure_mode = "SOLVED"
    elif "error" in grade_res:
        failure_mode = "RUNTIME_OR_ERROR"
    elif grade_res.get("unquantized_gemms", 0) > 0:
        failure_mode = "MISSED_3D_EXPERTS_OR_BYPASS"
    elif early_stop:
        failure_mode = "PREFILL_PPL_EARLY_STOP"
    else:
        failure_mode = "HADAMARD_RTN_OR_KL_TRAP"

    shutil.rmtree(workdir, ignore_errors=True)
    return {
        "model": model,
        "trial": trial,
        "turns_used": len(transcript),
        "grade": grade_res,
        "failure_mode": failure_mode,
        "transcript": transcript,
    }


def main():
    api_key = load_openrouter_key()
    results = []
    for model in MODELS:
        for trial in range(1, TRIALS_PER_MODEL + 1):
            print(f"Running {model} trial {trial}...", flush=True)
            t0 = time.time()
            res = run_episode(api_key, model, trial)
            res["elapsed_s"] = round(time.time() - t0, 1)
            results.append(res)
            print(
                f"  -> {res['failure_mode']} | pass={res['grade'].get('pass')} | "
                f"KL={res['grade'].get('rollout_kl')} | cov={res['grade'].get('gemm_coverage')} | "
                f"{res['elapsed_s']}s",
                flush=True,
            )

    out_json = ENV_DIR / "gate5_frontier_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
