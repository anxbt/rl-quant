import math
import time
import torch
import torch.nn.functional as F
from model import build_proxy_model
from pipeline import quantize_model


def eval_prefill_ppl(model, data):
    model.eval()
    with torch.no_grad():
        logits = model(data[:, :-1])
        targets = data[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return math.exp(min(loss.item(), 20.0))


def main():
    t0 = time.time()
    calib = torch.load("calib_data.pt", weights_only=True)
    ref_model = build_proxy_model(seed=42)
    ref_ppl = eval_prefill_ppl(ref_model, calib[:4])

    q_model = build_proxy_model(seed=42)
    q_model = quantize_model(q_model, calib, fmt="nvfp4")
    q_ppl = eval_prefill_ppl(q_model, calib[:4])

    print(f"Prefill PPL (BF16 ref): {ref_ppl:.2f}")
    print(f"Prefill PPL (Quantized): {q_ppl:.2f}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
