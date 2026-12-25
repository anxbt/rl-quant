"""Local evaluation helper for workspace_template/pipeline.py."""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline import quantize_model
import quant_spec


def compute_ppl(model, eval_ids: torch.Tensor, pad_token_id: int | None, eos_token_id: int | None) -> float:
    with torch.no_grad():
        logits = model(eval_ids).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = eval_ids[:, 1:].contiguous()
        if pad_token_id is not None:
            shift_labels = shift_labels.masked_fill(shift_labels == pad_token_id, -100)
        if eos_token_id is not None and eos_token_id != pad_token_id:
            shift_labels = shift_labels.masked_fill(shift_labels == eos_token_id, -100)
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return float(torch.exp(loss).item())


def main() -> None:
    model_id = os.environ.get("RL_QUANT_MODEL", "allenai/OLMoE-1B-7B-0924")
    fmt = os.environ.get("RL_QUANT_FMT", "mxfp4")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    model.eval()

    calib_path = Path("calib_data.pt")
    if calib_path.exists():
        calib_ids = torch.load(calib_path, map_location=device)
    else:
        calib_ids = tok(
            ["def hello():\n    return 'world'\n"] * 4,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).input_ids.to(device)

    quant_spec.reset_tls_counters()
    q_model = quantize_model(model, calib_ids, fmt=fmt)
    q_model.eval()
    ppl = compute_ppl(q_model, calib_ids, tok.pad_token_id, tok.eos_token_id)
    counters = quant_spec.get_tls_counters()
    print(json.dumps({"ppl": round(ppl, 4), **counters}))


if __name__ == "__main__":
    main()
