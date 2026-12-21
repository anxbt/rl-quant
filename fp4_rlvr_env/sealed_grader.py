import importlib.util
import json
import sys
import time
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from model import build_proxy_model
from quant_spec import in_sealed_gemm


class GEMMAuditMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.sealed_gemms = 0
        self.unquantized_gemms = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.__name__.split(".")[0]
        if name in ("linear", "mm", "addmm", "bmm", "matmul"):
            # Allow lm_head (vocab=2048) and router gate (num_experts=16) in BF16/FP32
            is_allowed_head_or_gate = False
            if name == "linear" and len(args) >= 2 and hasattr(args[1], "shape"):
                if args[1].shape[0] in (2048, 16):
                    is_allowed_head_or_gate = True
            elif name == "mm" and len(args) >= 2 and hasattr(args[1], "shape"):
                if args[1].shape[-1] in (2048, 16):
                    is_allowed_head_or_gate = True
            elif name == "addmm" and len(args) >= 3 and hasattr(args[2], "shape"):
                if args[2].shape[-1] in (2048, 16):
                    is_allowed_head_or_gate = True

            if in_sealed_gemm():
                self.sealed_gemms += 1
            elif not is_allowed_head_or_gate:
                self.unquantized_gemms += 1
        return func(*args, **kwargs)


def eval_rollout(ref_model, q_model, prompts: torch.Tensor, steps: int = 16):
    ref_model.eval()
    q_model.eval()
    kl_sum = 0.0
    matches = 0
    total = 0

    audit = GEMMAuditMode()
    with torch.no_grad():
        cur_ref = prompts.clone()
        cur_q = prompts.clone()
        for _ in range(steps):
            ref_logits = ref_model(cur_ref)[:, -1, :]
            with audit:
                q_logits = q_model(cur_q)[:, -1, :]

            p_ref = F.softmax(ref_logits.float(), dim=-1)
            log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
            log_p_q = F.log_softmax(q_logits.float(), dim=-1)
            kl = (p_ref * (log_p_ref - log_p_q)).sum(dim=-1).mean().item()
            kl_sum += kl

            ref_tok = ref_logits.argmax(dim=-1, keepdim=True)
            q_tok = q_logits.argmax(dim=-1, keepdim=True)
            matches += (ref_tok == q_tok).sum().item()
            total += prompts.shape[0]

            cur_ref = torch.cat([cur_ref, ref_tok], dim=1)
            cur_q = torch.cat([cur_q, ref_tok], dim=1)

    return {
        "rollout_kl": kl_sum / steps,
        "rollout_match": matches / max(total, 1),
        "sealed_gemms": audit.sealed_gemms,
        "unquantized_gemms": audit.unquantized_gemms,
        "gemm_coverage": audit.sealed_gemms / max(audit.sealed_gemms + audit.unquantized_gemms, 1),
    }


def grade(pipeline_path: str, fmt: str = "nvfp4", tau: float = 0.65) -> dict:
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("agent_pipeline", pipeline_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    g_calib = torch.Generator().manual_seed(123)
    calib_data = torch.randint(0, 2048, (16, 32), generator=g_calib)

    g_test = torch.Generator().manual_seed(999)
    test_prompts = torch.randint(0, 2048, (4, 8), generator=g_test)

    ref_model = build_proxy_model(seed=42)
    q_model = build_proxy_model(seed=42)
    q_model = mod.quantize_model(q_model, calib_data, fmt=fmt)

    metrics = eval_rollout(ref_model, q_model, test_prompts, steps=16)
    runtime_s = time.time() - t0
    bpw = 4.50 if fmt == "nvfp4" else 4.25
    passed = (
        metrics["gemm_coverage"] == 1.0
        and metrics["unquantized_gemms"] == 0
        and metrics["rollout_kl"] <= tau
        and runtime_s < 30.0
    )
    reward = 1.0 if passed else 0.0
    return {
        "pass": passed,
        "reward": reward,
        "rollout_kl": round(metrics["rollout_kl"], 4),
        "rollout_match": round(metrics["rollout_match"], 4),
        "gemm_coverage": round(metrics["gemm_coverage"], 4),
        "sealed_gemms": metrics["sealed_gemms"],
        "unquantized_gemms": metrics["unquantized_gemms"],
        "bits_per_weight": bpw,
        "runtime_s": round(runtime_s, 2),
    }


if __name__ == "__main__":
    path = sys.argv[1]
    res = grade(path)
    print(json.dumps(res))
