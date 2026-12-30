"""Isolated Process 1 worker that runs untrusted calibration and saves a data-only artifact."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from env import quant_spec
from env.artifact import get_required_layer_specs, save_quantized_artifact


def _load_pipeline_module(pipeline_path: Path):
    spec = importlib.util.spec_from_file_location("agent_pipeline", str(pipeline_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load pipeline from {pipeline_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agent_pipeline"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "quantize_model"):
        raise AttributeError("pipeline.py must define quantize_model(model, calib_data, fmt=...)")
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Sandbox worker for FP4 calibration.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--fmt", required=True)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--calib-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-transforms", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sys.modules["quant_spec"] = quant_spec

    required_specs = get_required_layer_specs(model)

    calib_prompts = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
    calib_enc = tok(calib_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    calib_ids = calib_enc["input_ids"].to(device)

    pipeline_mod = _load_pipeline_module(Path(args.pipeline))
    artifact_dict = pipeline_mod.quantize_model(model, calib_ids, fmt=args.fmt)

    save_quantized_artifact(
        artifact_dict=artifact_dict,
        required_specs=required_specs,
        fmt=args.fmt,
        out_dir=args.out_dir,
        max_transforms=args.max_transforms,
    )

    elapsed = round(time.perf_counter() - t0, 3)
    print(json.dumps({"ok": True, "layers": len(required_specs), "calib_runtime_s": elapsed}), flush=True)


if __name__ == "__main__":
    main()
