# Molab (`molab.marimo.io`) AI Agent Guide

Verified against `marimo==0.26.1` (`uvx marimo@latest pair`).

---

## 1. Golden Rules & Fair-Usage Policy

Comply with [`https://molab.marimo.io/pages/molab/restrictions`](https://molab.marimo.io/pages/molab/restrictions) at all times:

| Rule | Requirement |
| :--- | :--- |
| **Sanctioned connection** | Connect ONLY via `uvx marimo@latest pair` with `export MARIMO_TOKEN="<YOUR_MARIMO_TOKEN>"`. |
| **Sole write path** | Use `marimo._code_mode` (`async with cm.get_context() as ctx:`). **NEVER** edit `.py` files on disk. |
| **Package installs** | Use `ctx.packages.add("pkg>=1.0")`. **NEVER** run raw `pip` or `uv` shell installs. |
| **No probing / daemons** | **NEVER** probe host internals, open SSH/reverse proxies, run background daemons, or bypass the marimo UI (risks instant termination or account ban). |
| **1 GB sync cap** | Store large downloads/weights in `/tmp` (e.g., `os.environ["HF_HOME"] = "/tmp/hf_cache"`) so teardown sync stays under 1 GB/file. |
| **~150s execute timeout** | `pair execute` times out after ~2.5 min (~150s). Keep each cell run `< 90s` by splitting model download/load cells from evaluation loops. |
| **No secrets in files** | **NEVER** commit or write `MARIMO_TOKEN` into code, rules, or repo files. |

---

## 2. CLI Quickstart

```bash
export MARIMO_TOKEN="<YOUR_MARIMO_TOKEN>"

# Discover running notebooks and get <NOTEBOOK_ID>
uvx marimo@latest pair list --url "<MOLAB_URL>"

# Read built-in CLI help & topic docs (gotchas, notebook-improvements, rich-representations)
uvx marimo@latest pair --help
uvx marimo@latest pair docs

# Run inline Python in the temporary scratchpad
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -c 'print("ok")'

# Run multiline Python from stdin (add --stream for live stdout/stderr)
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -f - << 'EOF'
import marimo._code_mode as cm
async with cm.get_context() as ctx:
    print(len(ctx.cells))
EOF
```

---

## 3. `marimo._code_mode` Patterns

`pair execute` runs in a **temporary scratchpad**—variables and outputs there vanish when the command exits. Only operations inside `async with cm.get_context() as ctx:` persist to the live notebook UI. Do **not** `await` `ctx.*` methods.

### Snippet 1: Inspect all cells
```bash
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -f - << 'EOF'
import marimo._code_mode as cm

async with cm.get_context() as ctx:
    for cid, cell in ctx.cells.items():
        print(f"=== {cid} [{cell.status}] ===")
        print(cell.code)
        if cell.errors:
            print("ERRORS:", cell.errors)
        if cell.console_outputs:
            print("CONSOLE:", cell.console_outputs)
EOF
```

### Snippet 2: Edit an existing empty cell + run it
If an empty cell already exists, prefer `ctx.edit_cell` over `ctx.create_cell`.
```bash
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -f - << 'EOF'
import marimo._code_mode as cm

async with cm.get_context() as ctx:
    cid = "<CELL_ID>"
    ctx.edit_cell(cid, """import os
os.environ["HF_HOME"] = "/tmp/hf_cache"
""")
    ctx.run_cell(cid)
    cell = ctx.cells[cid]
    print("status:", cell.status, "errors:", cell.errors)
EOF
```

### Snippet 3: Create a new cell + run it + check errors
```bash
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -f - << 'EOF'
import marimo._code_mode as cm

async with cm.get_context() as ctx:
    cid = ctx.create_cell("""_result = 2 + 2
print("result:", _result)""")
    ctx.run_cell(cid)
    cell = ctx.cells[cid]
    print("cid:", cid, "status:", cell.status)
    if cell.errors:
        print("ERRORS:", cell.errors)
    if cell.console_outputs:
        print("CONSOLE:", cell.console_outputs)
EOF
```

### Snippet 4: Queue package installs
Packages are queued and installed when the `async with` block exits. Confirm with the user before adding unrequested packages.
```bash
uvx marimo@latest pair execute --url "<MOLAB_URL>" --notebook "<NOTEBOOK_ID>" -f - << 'EOF'
import marimo._code_mode as cm

async with cm.get_context() as ctx:
    ctx.packages.add("transformers>=4.40")
EOF
```

---

## 4. Marimo Reactive Graph Gotchas

- **Single-definition rule (`Multiply-defined names`)**: Two cells cannot define the same global name (e.g., `import torch` in two cells, or `x = 1` in two cells). Put shared imports in a single setup cell, and prefix cell-local variables with `_` (e.g., `_df`, `_out`, `_i`).
- **No auto-run on create/edit**: `ctx.create_cell(...)` and `ctx.edit_cell(...)` only write code. You **must** call `ctx.run_cell(cid)` to execute the cell and its downstream dependents.
- **Ask before deleting**: `ctx.delete_cell(cid)` permanently removes the cell and drops its variables from the reactive graph. Ask the user before calling it.
