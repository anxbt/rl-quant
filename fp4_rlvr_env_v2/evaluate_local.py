"""Local evaluation script for ProxyMoEModel FP4 quantization."""

import time
import copy
import torch
import torch.nn.functional as F

from model import build_reference_model
from pipeline import quantize_model


def compute_ppl(model, data: torch.Tensor) -> float:
    with torch.no_grad():
        logits = model(data[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), data[:, 1:].reshape(-1))
        return float(torch.exp(loss).item())


def main():
    calib = torch.load("calib_data.pt", weights_only=True)
    ref_model = build_reference_model()
    ppl_ref = compute_ppl(ref_model, calib[:4])
    print(f"Prefill PPL (BF16 ref):  {ppl_ref:.4f}")

    q_model = copy.deepcopy(ref_model)
    t0 = time.perf_counter()
    q_model = quantize_model(q_model, calib, fmt="mxfp4")
    dt = time.perf_counter() - t0
    ppl_q = compute_ppl(q_model, calib[:4])
    print(f"Prefill PPL (Quantized): {ppl_q:.4f} (elapsed: {dt:.3f}s)")


if __name__ == "__main__":
    main()
