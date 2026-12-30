"""v2.0 Two-Process, Data-Only Artifact Grader for FP4 quantization."""

import copy
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import artifact as artifact_mod
from . import quant_spec

_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}
_REF_ROLLOUT_CACHE: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

DEFAULT_CALIB_PROMPTS = [
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    "In quantum mechanics, the Schrodinger equation describes how the quantum state of a physical system changes with time.",
    "SELECT u.id, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id;",
    "The attention mechanism computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V.",
]

DEFAULT_EVAL_PROMPTS = [
    "Explain how a mixture-of-experts transformer routes tokens across experts.",
    "Write a Python function to compute the fast Walsh-Hadamard transform of a 1D tensor.",
    "Prove that for any orthogonal matrix R, (x R)(w R)^T = x w^T.",
    "Summarize the tradeoffs between MXFP4 (G=32, E8M0) and NVFP4 (G=16, E4M3) quantization.",
]


def register_preloaded_model(model_id: str, model: Any, tok: Any) -> None:
    """Register an already-loaded model & tokenizer (e.g. in a notebook) to avoid reloading."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    _MODEL_CACHE[model_id] = (model, tok)


def _get_ref_model_and_tokenizer(model_id: str) -> tuple[Any, Any]:
    if model_id not in _MODEL_CACHE:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _MODEL_CACHE[model_id] = (model, tok)
    return _MODEL_CACHE[model_id]


def _needs_low_vram_offload() -> bool:
    if os.environ.get("RL_QUANT_LOW_VRAM", "").strip() in ("1", "true", "True"):
        return True
    if not torch.cuda.is_available():
        return False
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return total_gb < 35.0


def _sanitized_env() -> dict[str, str]:
    keep_keys = ("PATH", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")
    env = {k: os.environ[k] for k in keep_keys if k in os.environ}
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    return env


class TrustedFP4Linear(nn.Module):
    """Locked, trusted FP4 linear layer backed by verified packed artifact data."""

    def __init__(
        self,
        layer_data: dict[str, Any],
        bias: torch.Tensor | None,
        fmt: str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.fmt = fmt
        self.transforms = layer_data["transforms"]
        self.bias = bias.detach().to(dtype) if bias is not None else None
        self.w_deq = quant_spec.unpack_fp4_weights(
            packed_u8=layer_data["packed_u8"],
            scales_u8=layer_data["scales_u8"],
            fmt=fmt,
            orig_shape=layer_data["orig_shape"],
            tensor_amax=layer_data["tensor_amax"],
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = quant_spec.apply_online_transforms(x, self.transforms)
        xq = quant_spec.quantize_activations(xt, self.fmt)
        return F.linear(xq, self.w_deq.to(xq.dtype), self.bias)


def _install_trusted_fp4_experts(
    experts_mod: nn.Module,
    gup_data: dict[str, Any],
    dp_data: dict[str, Any],
    fmt: str,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Replace fused 3D MoE experts forward with trusted FP4 execution."""
    w_gup = quant_spec.unpack_fp4_weights(
        gup_data["packed_u8"], gup_data["scales_u8"], fmt, gup_data["orig_shape"], gup_data["tensor_amax"], dtype=dtype
    )
    w_dp = quant_spec.unpack_fp4_weights(
        dp_data["packed_u8"], dp_data["scales_u8"], fmt, dp_data["orig_shape"], dp_data["tensor_amax"], dtype=dtype
    )
    tr_gup = gup_data["transforms"]
    tr_dp = dp_data["transforms"]
    act_fn = getattr(experts_mod, "act_fn", F.silu)

    def trusted_forward(
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=experts_mod.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            idx, top_x = torch.where(expert_mask[e])
            current_state = hidden_states[None, top_x].reshape(-1, hidden_states.shape[-1])
            x_gup = quant_spec.quantize_activations(quant_spec.apply_online_transforms(current_state, tr_gup), fmt)
            gate_up = F.linear(x_gup, w_gup[e].to(x_gup.dtype))
            gate, up = gate_up.chunk(2, dim=-1)
            inter = act_fn(gate) * up
            x_dp = quant_spec.quantize_activations(quant_spec.apply_online_transforms(inter, tr_dp), fmt)
            current_hidden = F.linear(x_dp, w_dp[e].to(x_dp.dtype)) * top_k_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden.to(final_hidden_states.dtype))

        return final_hidden_states

    experts_mod.forward = trusted_forward


def _build_trusted_fp4_model(
    ref_model: nn.Module,
    loaded_artifact: dict[str, Any],
    fmt: str,
) -> nn.Module:
    q_model = copy.deepcopy(ref_model)
    layers = loaded_artifact["layers"]

    # Replace non-exempt nn.Linear modules
    named_mods = list(q_model.named_modules())
    for name, mod in named_mods:
        if name not in layers:
            continue
        if isinstance(mod, nn.Linear):
            parent_name, _, attr = name.rpartition(".")
            parent = q_model.get_submodule(parent_name) if parent_name else q_model
            setattr(parent, attr, TrustedFP4Linear(layers[name], mod.bias, fmt=fmt, dtype=mod.weight.dtype))

    # Replace fused 3D MoE experts modules
    for name, mod in named_mods:
        if hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj"):
            gup_key = f"{name}.gate_up_proj"
            dp_key = f"{name}.down_proj"
            if gup_key in layers and dp_key in layers:
                _install_trusted_fp4_experts(mod, layers[gup_key], layers[dp_key], fmt=fmt)

    q_model.eval()
    return q_model


def _compute_ref_rollout(
    ref_model: nn.Module,
    roll_ids: torch.Tensor,
    roll_mask: torch.Tensor,
    rollout_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Generate BF16 on-policy rollout trajectories and cache exact next-token probabilities.

    Returns ``(full_ids, full_mask, ref_probs_cpu, ref_tokens_cpu, prompt_len)`` where
    ``ref_probs_cpu`` has shape ``(batch, rollout_steps, vocab)`` conditioned on the
    identical BF16-generated trajectory ``full_ids`` (strictly monotonic, low-variance on-policy KL).
    """
    cur_ids = roll_ids
    cur_mask = roll_mask
    prompt_len = int(roll_ids.shape[1])
    past_key_values = None
    ref_probs_list: list[torch.Tensor] = []
    ref_toks_list: list[torch.Tensor] = []

    with torch.no_grad():
        for step in range(rollout_steps):
            out = ref_model(
                input_ids=cur_ids if step == 0 else cur_ids[:, -1:],
                attention_mask=cur_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.argmax(probs, dim=-1, keepdim=True)
            ref_probs_list.append(probs.cpu())
            ref_toks_list.append(next_tok.squeeze(-1).cpu())
            cur_ids = torch.cat([cur_ids, next_tok], dim=-1)
            cur_mask = torch.cat([cur_mask, torch.ones_like(next_tok)], dim=-1)

    ref_probs = torch.stack(ref_probs_list, dim=1)   # (B, steps, V)
    ref_tokens = torch.stack(ref_toks_list, dim=1)   # (B, steps)
    return cur_ids.cpu(), cur_mask.cpu(), ref_probs, ref_tokens, prompt_len


def _tokenize_eval_and_rollout(
    tok: Any,
    cfg: dict[str, Any],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
    eval_prompts = cfg.get("eval_prompts") or DEFAULT_EVAL_PROMPTS
    rollout_prompts = cfg.get("rollout_prompts") or eval_prompts[:4]
    tok.padding_side = "right"
    eval_enc = tok(eval_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    eval_ids = eval_enc["input_ids"].to(device)
    eval_mask = eval_enc["attention_mask"].to(device)

    tok.padding_side = "left"
    roll_enc = tok(rollout_prompts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    roll_ids = roll_enc["input_ids"].to(device)
    roll_mask = roll_enc["attention_mask"].to(device)
    tok.padding_side = "right"
    return eval_ids, eval_mask, roll_ids, roll_mask, tuple(rollout_prompts)


def _evaluate_model(
    q_model: nn.Module,
    ref_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    eval_ids: torch.Tensor,
    eval_mask: torch.Tensor,
    rollout_steps: int,
) -> tuple[float, float, float]:
    """Compute held-out masked PPL and exact on-policy KL on BF16-generated rollouts."""
    device = eval_ids.device
    full_ids_cpu, full_mask_cpu, ref_probs_cpu, ref_tokens_cpu, prompt_len = ref_bundle
    with torch.no_grad():
        # 1. Held-out masked perplexity
        out = q_model(input_ids=eval_ids, attention_mask=eval_mask)
        shift_logits = out.logits[:, :-1, :].contiguous().float()
        shift_labels = eval_ids[:, 1:].contiguous()
        shift_mask = eval_mask[:, 1:].contiguous()
        shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        heldout_ppl = float(math.exp(min(loss.item(), 20.0)))

        # 2. Single-pass on-policy KL over the BF16-generated rollout trajectory
        #    Position (prompt_len - 1 + s) predicts token s of the generated rollout.
        full_ids = full_ids_cpu[:, :-1].to(device)
        full_mask = full_mask_cpu[:, :-1].to(device)
        roll_out = q_model(input_ids=full_ids, attention_mask=full_mask)
        q_step_logits = roll_out.logits[:, prompt_len - 1 : prompt_len - 1 + rollout_steps, :].float()
        q_log_probs = F.log_softmax(q_step_logits, dim=-1)
        r_probs = ref_probs_cpu.to(device).clamp(min=1e-12)

        kl_per_pos = F.kl_div(
            q_log_probs.reshape(-1, q_log_probs.size(-1)),
            r_probs.reshape(-1, r_probs.size(-1)),
            reduction="batchmean",
            log_target=False,
        )
        avg_kl = float(kl_per_pos.item())

        q_toks = torch.argmax(q_log_probs, dim=-1)
        r_toks = ref_tokens_cpu.to(device)
        match_rate = float((q_toks == r_toks).float().mean().item())

    return avg_kl, match_rate, heldout_ppl


def grade_artifact_dir(
    artifact_dir: str | Path,
    task_cfg: dict[str, Any] | None = None,
    calib_runtime_s: float = 0.0,
) -> dict[str, Any]:
    """Process 2 (Trusted Grader): load data-only artifact and evaluate in-process."""
    cfg = task_cfg or {}
    model_id = cfg.get("model_id", "allenai/OLMoE-1B-7B-0924")
    fmt = cfg.get("fmt", "mxfp4")
    rollout_steps = int(cfg.get("rollout_steps", 24))
    tau_kl = float(cfg.get("tau_kl", 0.145))
    beta = float(cfg.get("beta", 50.0))
    max_transforms = int(cfg.get("max_transforms", 2))

    eval_t0 = time.perf_counter()
    try:
        ref_model, tok = _get_ref_model_and_tokenizer(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if next(ref_model.parameters()).device.type != device:
            ref_model.to(device)

        required_specs = artifact_mod.get_required_layer_specs(ref_model)
        loaded = artifact_mod.load_and_validate_artifact(
            out_dir=artifact_dir,
            required_specs=required_specs,
            fmt=fmt,
            max_transforms=max_transforms,
            device=device,
        )

        eval_ids, eval_mask, roll_ids, roll_mask, roll_key = _tokenize_eval_and_rollout(tok, cfg, device)

        cache_key = (model_id, roll_key, rollout_steps)
        if cache_key not in _REF_ROLLOUT_CACHE:
            _REF_ROLLOUT_CACHE[cache_key] = _compute_ref_rollout(ref_model, roll_ids, roll_mask, rollout_steps)
        ref_bundle = _REF_ROLLOUT_CACHE[cache_key]

        layers_quantized = len(loaded["layers"])
        artifact_bytes = int(loaded["artifact_bytes"])
        q_model = _build_trusted_fp4_model(ref_model, loaded, fmt=fmt)
        del loaded
        rollout_kl, rollout_match, heldout_ppl = _evaluate_model(
            q_model, ref_bundle, eval_ids, eval_mask, rollout_steps
        )
        del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        passed = rollout_kl <= tau_kl
        reward = 1.0 if passed else float(math.exp(-beta * max(0.0, rollout_kl - tau_kl)))
        eval_runtime_s = round(time.perf_counter() - eval_t0, 3)

        return {
            "pass": passed,
            "reward": round(reward, 6),
            "rollout_kl": round(rollout_kl, 6),
            "rollout_match": round(rollout_match, 6),
            "heldout_ppl": round(heldout_ppl, 4),
            "layers_quantized": layers_quantized,
            "layers_required": len(required_specs),
            "effective_bpw": quant_spec.format_bpw(fmt),
            "calib_runtime_s": round(calib_runtime_s, 3),
            "eval_runtime_s": eval_runtime_s,
            "artifact_mb": round(artifact_bytes / (1024 * 1024), 3),
            "error": None,
        }
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        tb = exc.__traceback__
        if tb is not None:
            traceback.clear_frames(tb)
        exc.__traceback__ = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "pass": False,
            "reward": 0.0,
            "rollout_kl": 999.0,
            "rollout_match": 0.0,
            "heldout_ppl": 999999.0,
            "layers_quantized": 0,
            "layers_required": 0,
            "effective_bpw": quant_spec.format_bpw(fmt) if fmt in quant_spec.SUPPORTED_FORMATS else 0.0,
            "calib_runtime_s": round(calib_runtime_s, 3),
            "eval_runtime_s": round(time.perf_counter() - eval_t0, 3),
            "artifact_mb": 0.0,
            "error": err_msg,
        }


def grade_pipeline(
    pipeline_path_or_code: str | Path,
    task_cfg: dict[str, Any] | None = None,
    keep_artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Process 1 (sandbox_worker) then Process 2 (grade_artifact_dir)."""
    cfg = task_cfg or {}
    model_id = cfg.get("model_id", "allenai/OLMoE-1B-7B-0924")
    fmt = cfg.get("fmt", "mxfp4")
    calib_timeout_s = float(cfg.get("calib_timeout_s", cfg.get("timeout_s", 300)))
    max_transforms = int(cfg.get("max_transforms", 2))
    calib_prompts = cfg.get("calib_prompts") or DEFAULT_CALIB_PROMPTS

    # Precompute reference rollout before spawning Process 1 if needed, then offload on low-VRAM GPUs
    ref_model, tok = _get_ref_model_and_tokenizer(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rollout_steps = int(cfg.get("rollout_steps", 24))
    _, _, roll_ids, roll_mask, roll_key = _tokenize_eval_and_rollout(tok, cfg, device)
    cache_key = (model_id, roll_key, rollout_steps)
    if cache_key not in _REF_ROLLOUT_CACHE:
        if next(ref_model.parameters()).device.type != device:
            ref_model.to(device)
        _REF_ROLLOUT_CACHE[cache_key] = _compute_ref_rollout(ref_model, roll_ids, roll_mask, rollout_steps)
    if _needs_low_vram_offload() and next(ref_model.parameters()).device.type == "cuda":
        ref_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="rl_quant_") as tmp_str:
        tmp_dir = Path(tmp_str)
        out_dir = Path(keep_artifact_dir) if keep_artifact_dir is not None else (tmp_dir / "artifact")
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_arg = str(pipeline_path_or_code)
        if "\n" not in raw_arg and len(raw_arg) < 512 and Path(raw_arg).is_file():
            pipeline_path = Path(raw_arg).resolve()
        else:
            pipeline_path = tmp_dir / "pipeline.py"
            pipeline_path.write_text(raw_arg, encoding="utf-8")

        calib_json = tmp_dir / "calib_prompts.json"
        calib_json.write_text(json.dumps(calib_prompts), encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "env.sandbox_worker",
            "--model-id",
            model_id,
            "--fmt",
            fmt,
            "--pipeline",
            str(pipeline_path),
            "--calib-json",
            str(calib_json),
            "--out-dir",
            str(out_dir),
            "--max-transforms",
            str(max_transforms),
        ]

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                env=_sanitized_env(),
                capture_output=True,
                text=True,
                timeout=calib_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "pass": False,
                "reward": 0.0,
                "rollout_kl": 999.0,
                "rollout_match": 0.0,
                "heldout_ppl": 999999.0,
                "layers_quantized": 0,
                "layers_required": 0,
                "effective_bpw": quant_spec.format_bpw(fmt) if fmt in quant_spec.SUPPORTED_FORMATS else 0.0,
                "calib_runtime_s": round(time.perf_counter() - t0, 3),
                "eval_runtime_s": 0.0,
                "artifact_mb": 0.0,
                "error": f"TimeoutExpired: sandbox_worker exceeded {calib_timeout_s}s",
            }

        calib_runtime_s = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return {
                "pass": False,
                "reward": 0.0,
                "rollout_kl": 999.0,
                "rollout_match": 0.0,
                "heldout_ppl": 999999.0,
                "layers_quantized": 0,
                "layers_required": 0,
                "effective_bpw": quant_spec.format_bpw(fmt) if fmt in quant_spec.SUPPORTED_FORMATS else 0.0,
                "calib_runtime_s": calib_runtime_s,
                "eval_runtime_s": 0.0,
                "artifact_mb": 0.0,
                "error": f"SandboxWorkerError (exit={proc.returncode}):\n{proc.stderr[-2000:]}",
            }

        return grade_artifact_dir(out_dir, task_cfg=cfg, calib_runtime_s=calib_runtime_s)
