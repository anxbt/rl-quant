# RL-Quant v2.0 Workspace

Implement `quantize_model(model, calib_data, fmt="mxfp4") -> dict` in `pipeline.py`.

## Two-Process Pure-Data Artifact Contract

Evaluation runs in two isolated processes:
1. **Process 1 (Untrusted Calibration):** Runs your `quantize_model(model, calib_data, fmt)` and packs your returned weights and scales strictly into `uint8` 4-bit E2M1 + `uint8` E8M0/E4M3 `safetensors` (plus declarative transform metadata).
2. **Process 2 (Locked Trusted 4-Bit Engine):** Loads the packed `safetensors` and evaluates them inside a locked 4-bit engine. **Zero custom `forward()` code runs in Process 2.**

### Return Format

```python
{
    "format": fmt,  # "mxfp4" | "mxfp4_g64" | "nvfp4" | "w4a8_mxfp4"
    "layers": {
        "<linear_name>": {
            "weight": Tensor,          # (out_features, in_features), ALREADY transformed on input axis
            "w_scale": Tensor | None,  # optional (out_features, in_features // G, 1) or (out_features, in_features // G)
            "transforms": [            # list of 0..max_transforms dicts
                # ...
            ],
        },
        "<experts_name>.gate_up_proj": {"weight": Tensor, "w_scale": Tensor | None, "transforms": [...]},
        "<experts_name>.down_proj":    {"weight": Tensor, "w_scale": Tensor | None, "transforms": [...]},
    },
}
```

### Required Layers
- Every `nn.Linear` **except** `lm_head`, `.gate`, `gate`, or modules with `"Router"` in their class name.
- `<name>.gate_up_proj` and `<name>.down_proj` for every module with `hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj")` (such as `OlmoeExperts`).
- Note: `lm_head` and the 16 `OlmoeTopKRouter` routers are left untouched in BF16 by the grader.

### Allowed Declarative Online Transforms (up to `max_transforms` per layer)
1. `{"type": "hadamard", "group_size": 16 | 32 | 64}`
2. `{"type": "signed_hadamard", "group_size": 16 | 32 | 64, "signs": Tensor(K,)}`
3. `{"type": "permute", "perm": Tensor(K,) int64}`
4. `{"type": "smooth_scale", "inv_scale": Tensor(K,) float32}`

## Local Iteration & Scoring
- Use `evaluate_local.py` to validate your artifact dict and measure masked calibration PPL on `calib_data[:4]` without touching hidden evaluation prompts.
- Calibration has a generous `300s` default timeout.
- Grading uses a smooth KL divergence reward against the BF16 reference model.
