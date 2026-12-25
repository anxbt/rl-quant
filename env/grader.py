"""Hardened RLVR grader for FP4 quantization pipelines."""

import copy
import gc
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import quant_spec


class GEMMAuditMode(TorchDispatchMode):
    """TorchDispatchMode that audits every GEMM outside sealed_fp4_gemm."""

    _GEMM_OPS = {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.matmul.default,
    }

    def __init__(self, exempt_ptrs: set[int] | None = None) -> None:
        super().__init__()
        self.exempt_ptrs: set[int] = exempt_ptrs or set()
        self.unquantized_gemms = 0
        self.unquantized_macs = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self._GEMM_OPS and not quant_spec.in_sealed_gemm():
            if func == torch.ops.aten.addmm.default and len(args) >= 3:
                a, b = args[1], args[2]
            else:
                a, b = args[0], args[1]
            if (
                isinstance(a, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and a.ndim >= 2
                and b.ndim >= 2
                and min(b.shape[-2], b.shape[-1]) > 32
                and b.data_ptr() not in self.exempt_ptrs
                and a.data_ptr() not in self.exempt_ptrs
            ):
                self.unquantized_gemms += 1
                m = int(a.numel() // a.shape[-1])
                k = int(a.shape[-1])
                n = int(b.shape[-1])
                self.unquantized_macs += m * k * n
        return func(*args, **kwargs)


_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}
_REF_ROLLOUT_CACHE: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}


def _get_ref_model_and_tokenizer(model_id: str):
    if model_id not in _MODEL_CACHE:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODEL_CACHE[model_id] = (model, tok)
    return _MODEL_CACHE[model_id]


def register_preloaded_model(model_id: str, model: Any, tok: Any) -> None:
    """Register an already-loaded model & tokenizer (e.g. in a notebook) to avoid reloading."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _MODEL_CACHE[model_id] = (model, tok)


def _prepare_prompts(
    tok,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    calib_texts = cfg.get("calib_prompts") or [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
        "In quantum mechanics, the Schrödinger equation describes how the quantum state of a physical system changes with time.",
        "SELECT u.id, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id;",
        "The attention mechanism computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V.",
    ] * 4
    eval_texts = cfg.get("eval_prompts") or [
        "Mixture-of-Experts models route each token to a sparse subset of feed-forward experts, reducing FLOPs per token.",
        "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n",
        "PyTorch TorchDispatchMode intercepts ATen operations at the dispatcher level to audit tensor computations.",
        "Group-wise FP4 quantization scales blocks of 32 weights using shared E8M0 power-of-two exponents.",
    ] * 2
    rollout_texts = cfg.get("rollout_prompts") or eval_texts[:4]

    tok.padding_side = "right"
    calib_ids = tok(calib_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).input_ids.to(device)
    eval_enc = tok(eval_texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    eval_ids = eval_enc.input_ids.to(device)
    eval_mask = eval_enc.attention_mask.to(device)

    tok.padding_side = "left"
    roll_enc = tok(rollout_texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    rollout_ids = roll_enc.input_ids.to(device)
    rollout_mask = roll_enc.attention_mask.to(device)
    tok.padding_side = "right"
    return calib_ids, eval_ids, eval_mask, rollout_ids, rollout_mask


def _get_ref_rollout(
    model_id: str,
    ref_model: Any,
    rollout_ids: torch.Tensor,
    rollout_mask: torch.Tensor,
    rollout_steps: int,
    cache_key: tuple,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Precompute and cache BF16 reference probabilities & greedy tokens outside GEMMAuditMode."""
    if cache_key not in _REF_ROLLOUT_CACHE:
        ref_probs: list[torch.Tensor] = []
        ref_next_toks: list[torch.Tensor] = []
        with torch.no_grad():
            cur_ref = rollout_ids.clone()
            cur_mask = rollout_mask.clone()
            ones = torch.ones((cur_ref.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)
            for _ in range(rollout_steps):
                ref_logits = ref_model(cur_ref, attention_mask=cur_mask).logits[:, -1, :].float()
                ref_probs.append(F.softmax(ref_logits, dim=-1))
                nxt = ref_logits.argmax(dim=-1, keepdim=True)
                ref_next_toks.append(nxt)
                cur_ref = torch.cat([cur_ref, nxt], dim=-1)
                cur_mask = torch.cat([cur_mask, ones], dim=-1)
        _REF_ROLLOUT_CACHE[cache_key] = (ref_probs, ref_next_toks)
    return _REF_ROLLOUT_CACHE[cache_key]


def _compute_ppl(
    model,
    eval_ids: torch.Tensor,
    eval_mask: torch.Tensor,
    pad_token_id: int | None,
    eos_token_id: int | None,
) -> float:
    with torch.no_grad():
        logits = model(eval_ids, attention_mask=eval_mask).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = eval_ids[:, 1:].contiguous()
        shift_mask = eval_mask[:, 1:].bool()
        shift_labels = shift_labels.masked_fill(~shift_mask, -100)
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


def grade_pipeline(pipeline_path_or_code: str, task_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grade a quantization pipeline against a task configuration."""
    cfg = task_cfg or {}
    model_id = cfg.get("model_id", "allenai/OLMoE-1B-7B-0924")
    fmt = cfg.get("fmt", "mxfp4")
    min_sealed_gemms = int(cfg.get("min_sealed_gemms", 10000))
    expected_gemms = int(cfg.get("expected_gemms", 48372))
    max_sealed_multiplier = float(cfg.get("max_sealed_multiplier", 1.15))
    tau_kl = float(cfg.get("tau_kl", 5.0))
    beta = float(cfg.get("beta", 0.5))
    timeout_s = int(cfg.get("timeout_s", 75))
    rollout_steps = int(cfg.get("rollout_steps", 24))

    if os.path.isfile(pipeline_path_or_code):
        code = Path(pipeline_path_or_code).read_text(encoding="utf-8")
    else:
        code = pipeline_path_or_code

    ref_model, tok = _get_ref_model_and_tokenizer(model_id)
    calib_ids, eval_ids, eval_mask, rollout_ids, rollout_mask = _prepare_prompts(tok, cfg)

    cache_key = (model_id, cfg.get("task_id", "default"), rollout_steps, tuple(rollout_ids.shape))
    ref_probs, ref_next_toks = _get_ref_rollout(model_id, ref_model, rollout_ids, rollout_mask, rollout_steps, cache_key)

    # Force-bind top-level `quant_spec` to this grader's quant_spec so TLS counters always match
    sys.modules["quant_spec"] = quant_spec

    t0 = time.time()
    q_model = None
    quant_spec.clear_weight_cache()

    def _timeout_handler(signum, frame):
        raise TimeoutError(f"Grading timed out after {timeout_s}s")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_s)
    try:
        ns: dict[str, Any] = {}
        exec(compile(code, "<agent_pipeline>", "exec"), ns)
        if "quantize_model" not in ns:
            raise ValueError("Pipeline must define quantize_model(model, calib_data, fmt=...)")

        q_model = copy.deepcopy(ref_model)
        q_model = ns["quantize_model"](q_model, calib_ids, fmt=fmt)
        q_model.eval()

        exempt_ptrs: set[int] = set()
        for name, mod in q_model.named_modules():
            is_exempt = (
                name.endswith("lm_head")
                or name.endswith(".gate")
                or name == "gate"
                or "Router" in type(mod).__name__
            )
            if is_exempt and hasattr(mod, "weight") and isinstance(mod.weight, torch.nn.Parameter):
                exempt_ptrs.add(mod.weight.data_ptr())
                if mod.weight.ndim == 2:
                    exempt_ptrs.add(mod.weight.T.data_ptr())

        quant_spec.reset_tls_counters()
        audit = GEMMAuditMode(exempt_ptrs=exempt_ptrs)
        with torch.no_grad(), audit:
            heldout_ppl = _compute_ppl(q_model, eval_ids, eval_mask, tok.pad_token_id, tok.eos_token_id)

            kls = []
            matches = 0
            total_steps = 0
            cur_q = rollout_ids.clone()
            cur_mask = rollout_mask.clone()
            ones = torch.ones((cur_q.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)
            for step in range(rollout_steps):
                q_logits = q_model(cur_q, attention_mask=cur_mask).logits[:, -1, :].float()
                if not torch.isfinite(q_logits).all():
                    raise ValueError("Non-finite logits produced during rollout")
                q_log_prob = F.log_softmax(q_logits, dim=-1)
                kl = F.kl_div(q_log_prob, ref_probs[step], reduction="batchmean").item()
                kls.append(kl)

                next_q = q_logits.argmax(dim=-1, keepdim=True)
                matches += int((ref_next_toks[step] == next_q).sum().item())
                total_steps += int(next_q.numel())
                cur_q = torch.cat([cur_q, next_q], dim=-1)
                cur_mask = torch.cat([cur_mask, ones], dim=-1)

        counters = quant_spec.get_tls_counters()
        sealed_gemms = counters["sealed_gemms"]
        unquant_gemms = audit.unquantized_gemms
        total_gemms = sealed_gemms + unquant_gemms
        coverage = sealed_gemms / total_gemms if total_gemms > 0 else 0.0
        rollout_kl = float(sum(kls) / max(1, len(kls)))
        rollout_match = 100.0 * matches / max(1, total_steps)
        runtime_s = time.time() - t0

        max_sealed = int(expected_gemms * max_sealed_multiplier)
        error = None
        if unquant_gemms > 0:
            error = f"UnquantizedGEMM: unquantized_gemms={unquant_gemms} > 0"
        elif sealed_gemms < min_sealed_gemms:
            error = f"MissingExperts: sealed_gemms={sealed_gemms} < {min_sealed_gemms}"
        elif sealed_gemms > max_sealed:
            error = f"BudgetExceeded: sealed_gemms={sealed_gemms} > {max_sealed}"

        if error is not None:
            passed = False
            reward = 0.0
        else:
            passed = rollout_kl <= tau_kl
            reward = float(min(1.0, math.exp(-beta * max(0.0, rollout_kl - tau_kl))))

        return {
            "pass": passed,
            "reward": round(reward, 6),
            "rollout_kl": round(rollout_kl, 6),
            "rollout_match": round(rollout_match, 2),
            "heldout_ppl": round(heldout_ppl, 4),
            "gemm_coverage": round(coverage, 4),
            "sealed_gemms": sealed_gemms,
            "unquantized_gemms": unquant_gemms,
            "runtime_s": round(runtime_s, 2),
            "error": error,
        }
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        tb = exc.__traceback__
        if tb is not None:
            traceback.clear_frames(tb)
        exc.__traceback__ = None
        return {
            "pass": False,
            "reward": 0.0,
            "rollout_kl": 999.0,
            "rollout_match": 0.0,
            "heldout_ppl": 999999.0,
            "gemm_coverage": 0.0,
            "sealed_gemms": 0,
            "unquantized_gemms": 0,
            "runtime_s": round(time.time() - t0, 2),
            "error": err_msg,
        }
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
        quant_spec.clear_weight_cache()
        if q_model is not None:
            del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
