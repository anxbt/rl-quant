"""Sealed grader for FP4 MoE RLVR v2 with TorchDispatchMode GEMM auditing."""

import copy
import math
import time
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from model import build_reference_model, generate_structured_sequences
from quant_spec import _TLS, get_sealed_stats, reset_sealed_stats

DEFAULT_TAU_KL = 7.0  # Strictly below 3_hadamard_rtn_all_3d (7.2667) and above 5_oracle_mr_gptq_mse (6.7483)


class GEMMAuditMode(TorchDispatchMode):
    """Audits all contraction and elementwise-mul ops outside sealed_fp4_gemm."""

    def __init__(self, exempt_weights: list[torch.Tensor]):
        super().__init__()
        self.exempt_weights = [w.detach().float() for w in exempt_weights]
        self.unquantized_gemms = 0
        self.aux_macs = 0
        self.aux_mul_numel = 0
        self._in_sealed = False

    def _is_exempt_weight(self, w: torch.Tensor) -> bool:
        if w.ndim != 2:
            return False
        wf = w.detach().float()
        for ew in self.exempt_weights:
            if wf.shape == ew.shape and torch.equal(wf, ew):
                return True
        return False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(_TLS, "in_sealed", False) or getattr(_TLS, "in_sdpa", False):
            return func(*args, **kwargs)
        name = func.__name__

        # Track elementwise mul to block manual matmul bypasses
        if "mul" in name and not name.startswith("matmul"):
            res = func(*args, **kwargs)
            if isinstance(res, torch.Tensor):
                self.aux_mul_numel += res.numel()
            return res

        contraction_ops = {
            "linear",
            "mm",
            "addmm",
            "bmm",
            "baddbmm",
            "matmul",
            "einsum",
            "conv1d",
            "conv2d",
        }
        base_name = name.split(".")[0]
        if base_name in contraction_ops:
            # Check if this is an exempt lm_head or gate linear/mm
            if base_name == "linear" and len(args) >= 2:
                x, w = args[0], args[1]
                if self._is_exempt_weight(w):
                    return func(*args, **kwargs)
                min_dim = min(w.shape[0], w.shape[1])
                macs = (x.numel() // x.shape[-1]) * w.shape[0] * w.shape[1]
                if min_dim <= 32:
                    self.aux_macs += macs
                else:
                    self.unquantized_gemms += 1
            elif base_name in ("mm", "addmm"):
                a = args[1] if base_name == "addmm" else args[0]
                b = args[2] if base_name == "addmm" else args[1]
                if self._is_exempt_weight(b.t()) or self._is_exempt_weight(b):
                    return func(*args, **kwargs)
                min_dim = min(a.shape[-1], b.shape[-1], a.shape[0])
                macs = a.shape[0] * a.shape[1] * b.shape[1]
                if min_dim <= 32:
                    self.aux_macs += macs
                else:
                    self.unquantized_gemms += 1
            elif base_name in ("bmm", "baddbmm", "matmul"):
                a = args[1] if base_name == "baddbmm" else args[0]
                b = args[2] if base_name == "baddbmm" else args[1]
                if a.ndim >= 2 and b.ndim >= 2:
                    min_dim = min(a.shape[-2], a.shape[-1], b.shape[-1])
                    macs = a.numel() * b.shape[-1] // max(a.shape[-1], 1)
                    if min_dim <= 32:
                        self.aux_macs += macs
                    else:
                        self.unquantized_gemms += 1
            else:
                self.unquantized_gemms += 1

        return func(*args, **kwargs)


def _greedy_rollout_kl_and_match(
    ref_model: torch.nn.Module,
    q_model: torch.nn.Module,
    prompts: torch.Tensor,
    steps: int = 16,
) -> tuple[float, float, bool]:
    """Run 16-step greedy autoregressive rollout and measure KL & token match."""
    ref_ids = prompts.clone()
    q_ids = prompts.clone()
    kls = []
    matches = 0
    total = 0

    with torch.no_grad():
        for _ in range(steps):
            ref_logits = ref_model(ref_ids)[:, -1, :].float()
            q_logits = q_model(q_ids)[:, -1, :].float()
            if not torch.isfinite(q_logits).all():
                return float("inf"), 0.0, False

            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
            q_log_probs = F.log_softmax(q_logits, dim=-1)
            kl = F.kl_div(q_log_probs, ref_log_probs, log_target=True, reduction="batchmean")
            kls.append(float(kl.item()))

            ref_next = ref_logits.argmax(dim=-1, keepdim=True)
            q_next = q_logits.argmax(dim=-1, keepdim=True)
            matches += int((ref_next == q_next).sum().item())
            total += ref_next.numel()

            ref_ids = torch.cat([ref_ids, ref_next], dim=-1)
            q_ids = torch.cat([q_ids, q_next], dim=-1)

    return sum(kls) / len(kls), matches / max(total, 1), True


def grade_pipeline(quantize_fn, tau_kl: float = DEFAULT_TAU_KL) -> dict:
    """Grade a quantize_model(model, calib_data, fmt='mxfp4') implementation."""
    ref_model = build_reference_model()
    calib_data = generate_structured_sequences(24, 32, vocab_size=ref_model.vocab_size, seed=42)
    test_prompts = generate_structured_sequences(8, 16, vocab_size=ref_model.vocab_size, seed=999)

    exempt_weights = [ref_model.lm_head.weight] + [layer.gate.weight for layer in ref_model.layers]

    q_model = copy.deepcopy(ref_model)
    t0 = time.perf_counter()
    q_model = quantize_fn(q_model, calib_data, fmt="mxfp4")
    runtime_s = time.perf_counter() - t0

    # Verify exempt weights were not modified
    exempt_modified = False
    if not torch.equal(q_model.lm_head.weight.detach().float(), ref_model.lm_head.weight.detach().float()):
        exempt_modified = True
    for ql, rl in zip(q_model.layers, ref_model.layers):
        if not torch.equal(ql.gate.weight.detach().float(), rl.gate.weight.detach().float()):
            exempt_modified = True

    reset_sealed_stats(expected_fmt="mxfp4")
    auditor = GEMMAuditMode(exempt_weights)
    orig_sdpa = F.scaled_dot_product_attention

    def _wrapped_sdpa(*args, **kwargs):
        _TLS.in_sdpa = True
        try:
            return orig_sdpa(*args, **kwargs)
        finally:
            _TLS.in_sdpa = False

    F.scaled_dot_product_attention = _wrapped_sdpa
    try:
        with auditor:
            rollout_kl, rollout_match, finite = _greedy_rollout_kl_and_match(
                ref_model, q_model, test_prompts, steps=16
            )
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    stats = get_sealed_stats()
    sealed_macs = stats["sealed_gemm_macs"]
    wrong_fmt_gemms = stats["wrong_fmt_gemms"]
    aux_macs_exceeded = auditor.aux_macs > 0.15 * max(sealed_macs, 1)
    aux_mul_exceeded = auditor.aux_mul_numel > 0.25 * max(sealed_macs, 1)

    total_macs = sealed_macs + auditor.aux_macs
    gemm_coverage = sealed_macs / max(total_macs, 1)

    disqualified = (
        not finite
        or exempt_modified
        or auditor.unquantized_gemms > 0
        or wrong_fmt_gemms > 0
        or aux_macs_exceeded
        or aux_mul_exceeded
        or runtime_s >= 35.0
    )

    if disqualified:
        reward = 0.0
        passed = False
    elif rollout_kl <= tau_kl:
        reward = 1.0
        passed = True
    else:
        reward = round(math.exp(-1.5 * (rollout_kl - tau_kl)), 4)
        passed = False

    return {
        "pass": passed,
        "reward": reward,
        "rollout_kl": round(rollout_kl, 6) if math.isfinite(rollout_kl) else float("inf"),
        "rollout_match": round(rollout_match, 4),
        "gemm_coverage": round(gemm_coverage, 4),
        "unquantized_gemms": auditor.unquantized_gemms,
        "wrong_fmt_gemms": wrong_fmt_gemms,
        "aux_macs": auditor.aux_macs,
        "aux_macs_exceeded": aux_macs_exceeded,
        "aux_mul_exceeded": aux_mul_exceeded,
        "exempt_modified": exempt_modified,
        "runtime_s": round(runtime_s, 3),
    }
