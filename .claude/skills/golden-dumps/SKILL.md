---
name: golden-dumps
description: Regenerate the PyTorch golden reference dumps that BlackwellLLM's CTest integration suite compares against. Use when integration tests report missing/stale dumps, when engine or model geometry changes (SSM state shape, KV layout, new checkpoint family), or when adding a new integration parity test.
---

# Golden Dumps — PyTorch ↔ Engine Parity Protocol

The `integration` CTest suite compares engine outputs against Hugging Face and
PyTorch reference tensors using per-test tolerances. Check each test's scope.

- `tests/integration/golden_dumps/**` — small per-layer probe tensors, **tracked in git
  via Git LFS** (`.gitattributes`: `tests/integration/golden_dumps/**/*.bin`). A clone
  needs `git lfs install` once, or the tests read 127-byte pointer files and fail loudly.
- `dumps/` — Llama full-pass and MoE slice dumps, **gitignored**, regenerated locally.

## Script → checkpoint → test mapping

| Generator | Checkpoint folder (under `BLACKWELL_MODELS_DIR`) | Consumed by |
|---|---|---|
| `scripts/generate_golden_dumps.py` | `llama3-8b-fp8` (Llama-3 8B **FP8** — intercepts `torch._scaled_mm` to capture the *true* FP8 activation bytes + dynamic scales) | Llama integration tests, via `dumps/` |
| `scripts/generate_qwen_dumps.py` | `Qwen2.5-Coder-7B-Instruct-AWQ` (**AWQ 4-bit**) | `tests/integration/test_qwen_engine.cpp` |
| `scripts/generate_qwen35_dumps.py` | `Qwen3.5-9B-AWQ-4bit` (**hybrid**: 24 GatedDeltaNet linear + 8 gated full-attention layers) — single-token decode, zero recurrent state | `tests/integration/test_qwen3_5_hybrid_integration.cpp` |
| `scripts/generate_qwen35_multistep.py` | same — multi-step decode (recurrent state evolution) | multistep hybrid parity test |
| `scripts/generate_qwen35_dumps.py --moe-layers 4` or `8` | `Qwen3.6-35B-A3B` local BF16 slices | `Hybrid/QwenMoePrefix` in the same hybrid test file |
| `tests/integration/generate_tokenizer_goldens.py` | llama3 + qwen25 | `tests/integration/test_tokenizer_golden.cpp` |

Run from anywhere — output paths are anchored to the repo root, not the CWD. Requires
`torch` + `transformers` (CUDA build).

## Path conventions (both sides must agree)

- **Python side** uses `BLACKWELL_MODELS_DIR` with defaults specific to each script.
  The Qwen3.5 generator defaults to `F:/AI/models` plus the checkpoint folder (the Llama
  scripts default to the CWD for the legacy `./llama3-8b-fp8` layout). Everything stays
  overridable per-run via `--model-dir` / `--out-dir`.
- **C++ side:** the integration tests use per-test env overrides with the same defaults —
  `BLACKWELL_LLAMA_INDEX`, `BLACKWELL_LLAMA_DIR`, `BLACKWELL_QWEN_DIR` (see `env_or()` in
  `tests/integration/`). When adding a test, follow that `env_or()` pattern; never bake in
  an absolute path without an env escape hatch.

## The geometry contract (why regeneration is ever needed)

Each generator documents, in its module docstring, the exact geometry the C++ side reads —
e.g. `scripts/generate_qwen35_dumps.py` must match `SsmGeometry::from_config` in
`src/core/ssm/ssm_state_pool.h` (recurrent state `[H][Dk][Dv]`, conv ring buffer `[conv_dim][K-1]`
— note HF keeps the full `K` window, the engine keeps `K-1`; the script synthesizes init
buffers from the *engine* geometry deliberately).

**Protocol when geometry changes on either side:**
1. Identify which side moved (engine struct vs HF modeling code — the docstrings cite the
   exact `transformers` source they verified against).
2. Update the generator's geometry block AND its docstring to re-verify against the
   installed `transformers` version.
3. Regenerate; then rebuild + run `ctest -L integration` and confirm the affected test
   *ran* (it skips silently when dumps are absent — a skip is not a pass).
4. If tensor names/shapes changed, update the reader side in `tests/integration/` in the
   same change. Regenerated dumps under `tests/integration/golden_dumps/` are committed
   (LFS handles the binaries transparently — just `git add`).

## Local decoder slices

Use a local index and a required-key set derived from the validated topology.
Resolve only the shards owning those keys. Check file identity, header shape,
dtype, byte bounds and membership before reading. Exclude partial downloads.
Keep the full loader strict. Never let a fixture builder fetch missing weights
or overwrite the source checkpoint. Store generated output under ignored dumps.

For Qwen3.6 BF16, use embeddings and a prefix of 4 layers (Stage D, shards
1–3) or 8 (Stage E, shards 1–5). Use the same parameterized path for both.
Read per-expert slices on demand. Keep a separate CPU reference with fixed
tokens and recorded precision, geometry, source revision and tolerances.
Compare router IDs away from ties, normalized scores, shared and routed
contributions, hidden rows, recurrent state and KV across prefill and forced
next-token decode. Check cold, warm and eviction cases against the same oracle.
A prefix ends in hidden states. Never substitute logits or claim text generation.

Run the router and decoder checks from the repository root in PowerShell. Use 8 in
place of 4 for the longer prefix. Supply the checkpoint parent through
`BLACKWELL_MODELS_DIR` if it differs from `F:/AI/models`. Generate only from
verified local shards. Keep `meta.json` as the completion marker.

```powershell
python scripts/generate_qwen35_dumps.py --moe-layers 4
$env:BLACKWELL_MOE_DUMPS_4 = (Resolve-Path dumps/qwen36_moe_4).Path
& out/build/x64-Release/tests/Release/integration_tests.exe '--gtest_filter=*QwenMoePrefix*Layers4'
```

Confirm the selected case ran. Setting both `BLACKWELL_MOE_DUMPS_4` and
`BLACKWELL_MOE_DUMPS_8` allows the filter `*QwenMoePrefix*` to exercise both.
Require both `RealGateAndTopK` and `OffloadedDecoder` per selected depth.
The first isolates the router on reference inputs. The second runs the engine
from embeddings with 16 slots and one slot, resetting between sequential and
chunked runs. Compare every layer and final state. A router pass alone can
hide BF16 rounding in RMSNorm or attention that changes the expert IDs later.
For the CPU FP32 oracle, keep activations in FP32 even with BF16 weights.
When parity fails, trace the first mismatching row before changing thresholds.

For a new family, establish its schema, layouts and reference semantics from
actual artifacts before enabling it. Share slice selection and comparison code.

## Sharp edges

- The FP8 generator's `torch._scaled_mm` spy is version-sensitive: a `torch` upgrade that
  changes the private API breaks capture silently — sanity-check captured byte counts.
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing torch on this
  machine (the scripts that need it already do; copy the pattern into new ones).
- `meta.json` inside each golden_dumps folder records the `model_dir` it was generated
  from — check it when parity failures look like a checkpoint mismatch.

<migration_context>
Roadmap #5 (root cleanup) landed 2026-07: scripts moved from the repo root to `scripts/`,
default paths re-anchored to the repo root, `BLACKWELL_MODELS_DIR` introduced, and the
previously plain-tracked 126 MB of golden dumps migrated to Git LFS (no history rewrite —
pre-migration commits still carry the raw blobs; a fresh partial clone with LFS skips
them). If old notes/scripts reference `generate_*.py` at the repo root, the `scripts/`
copies are the live ones.
</migration_context>
