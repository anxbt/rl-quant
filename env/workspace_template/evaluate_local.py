"""Local validation and masked calibration PPL helper for workspace_template."""

from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn.functional as F

from env import artifact as artifact_mod
from env import quant_spec


@torch.no_grad()
def evaluate_local(
    model: torch.nn.Module,
    calib_data: list[dict[str, torch.Tensor]],
    quantize_fn: Any,
    fmt: str = "mxfp4",
) -> dict[str, Any]:
    """Validate artifact dict and compute masked calibration PPL on calib_data[:4]."""
    art = quantize_fn(model, calib_data, fmt=fmt)
    if hasattr(artifact_mod, "validate_artifact"):
        artifact_mod.validate_artifact(art, model, fmt=fmt)

    if hasattr(artifact_mod, "apply_artifact_to_model"):
        eval_model = artifact_mod.apply_artifact_to_model(model, art)
    else:
        eval_model = model

    eval_model.eval()
    device = next(eval_model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    for batch in calib_data[:4]:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
            outputs = eval_model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = eval_model(input_ids=input_ids)

        logits = outputs.logits[:, :-1, :].contiguous()
        labels = input_ids[:, 1:].contiguous()
        if attention_mask is not None:
            mask = attention_mask[:, 1:].contiguous()
            labels = labels.masked_fill(mask == 0, -100)

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid = int((labels != -100).sum().item())
        total_nll += float(loss.item())
        total_tokens += valid

    ppl = float(torch.exp(torch.tensor(total_nll / max(total_tokens, 1))).item())
    return {
        "format": fmt,
        "num_layers": len(art.get("layers", {})),
        "calib_ppl": ppl,
        "tokens": total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local artifact validation & calibration PPL")
    parser.add_argument("--fmt", default="mxfp4")
    args = parser.parse_args()
    print(f"Loaded evaluate_local helper for fmt={args.fmt} (quant_spec={quant_spec.__name__})")


if __name__ == "__main__":
    main()
