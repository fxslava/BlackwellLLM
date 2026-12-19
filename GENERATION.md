# Qwen4 short-context reproduction

## Precision rerun

Use the [precision checkpoint pair](PRECISION_RESULTS.md) on codex/qwen-moe.
All earlier capture directories, generation reports and connected controls
must be regenerated for this arithmetic. The existing commands below still
apply. Use `D:\Projects\BlackwellLLM-MoE\src\core` for the adapter build.
After the synchronous capture also run
`python -u scripts/q4_hybrid_reference.py --gate-crossing` with one BLAS thread.
For held-out parity use the connected section of HYBRID.md with the primary
executable, 1024 slots, protection one, async and replay-only. Run GPU first
to write the current control, then first and dynamic. Archived decoder
profiles require the explicit q4_cpm.py option `--legacy-fp32`.

### Additional cached BF16 comparison

Use the same Golden directory, prepared plan, complete independent first
chat and all three successful decoder fixture logs. Keep each nonzero
evaluation exit visible. The aggregate NumPy evaluation and this diagnostic
are separate gates. Requires a torch build exposing functional.scaled_mm,
BF16 output, packed E2M1 and the NVFP4 scale recipes on SM120. Measured
with Python 3.11 and torch 2.13.0.dev20260516+cu130.

~~~powershell
# Isolated optional dependencies in ignored Golden output.
python -m pip --isolated install --only-binary=:all: --target out/hf527 --no-deps transformers==5.27.0 huggingface-hub==2.4.0 tokenizers==0.23.1 safetensors==0.8.0
uv pip install --target out/hf527 --only-binary :all: httpx2==2.18.1
# Retain model, offline and bytecode settings from the base run below.
$env:PYTHONPATH="$pwd\out\hf527"
$env:HF_HOME="$pwd\out\hf-home"
$env:USE_TF='0'
$env:OPENBLAS_NUM_THREADS='1'
python -u scripts/q4_native.py run
if ($LASTEXITCODE) { throw 'Incomplete native capture' }
python scripts/q4_native.py compare
if ($LASTEXITCODE) { throw 'Native parity blocked' }
~~~

The layout check uses known nibbles, distinct 16-value block scales and
tensor scales. The check precedes shard validation and model construction.
The harness imports the installed Transformers text model with eager
attention and its own DynamicCache. It loads dense BF16 parameters by
name, fetches only requested PLE rows and reads routed records on demand.
The selected experts use Golden's activation packer with the checkpoint
scales, native CUDA scaled matrix multiplies and BF16 SiLU, product and
weighted joins. No checkpoint Python is run. The two adapters and reference
PyTorch recurrent kernels distinguish this probe from a production serving
stack. See the [export description](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4)
and [upstream text model](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).

For each fixed task, prefill once and feed the reference answer one token
at a time through the cache, recording the next prediction through EOS.
The counting trials are Engine-only. Require finite states, 40 complete
layers, eight distinct routes each and ten causal indexers. Check cache
length after every call. Capture all 21 target rows and the first task's
complete trace in out/q4-native.npz. Compare every teacher row with
`q4_generation.row_error`, require exact ordered top-eight and check the
full first-chat trace with `read_trace`. Inspect out/native-summary.json
even if all target IDs agree. Rebuild captures after any code, config or
input change. Timestamps alone cannot attest binary provenance.

Use the paired refs in README.md, one process at a time on the tested host.
The model is read-only. This is diagnostic, outside default builds.
The earlier HYBRID.md figures and ordered captures used a different
linear-attention output gate. Recreate both reference directories before
using them. Keep old data in a separate location if needed.

Use the disconnected Release draft build from the Engine build skill,
point BLACKWELL_GOLDEN_DIR at this checkout and use the existing
Q4Stage.Decoder. Build the rounding DLL as in scripts/q4_rounding.py
and the CPU adapter as in HYBRID_REFERENCE.md with the primary Engine
source path. Install no checkpoint code. The evaluator uses Python 3.11,
NumPy, ml_dtypes, tiktoken, tokenizers and nvidia-smi on PATH.

Run the following in a fresh PowerShell at the Golden root. Inspect
each exit and require exactly one executed test for each decoder run.
A failure blocks acceptance. Independent diagnostic stages can still
be run to localize it. Do not leave numerical, profile, route or replay
options in the environment. The two capture runs replace ignored files.

~~~powershell
$env:BLACKWELL_Q4_MODEL='F:/AI/models/Qwen4-35B-A3B-NVFP4'
$env:Q4_EXE='D:/Projects/BlackwellLLM-MoE/out/build/q4-verify/tests/Release/golden_tests.exe'
$env:OPENBLAS_NUM_THREADS='4'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
python scripts/check_q4_stage.py --stage Integrity
& $env:Q4_EXE '--gtest_filter=Q4Stage.Decoder'
python -u scripts/q4_decoder.py --compare out/q4-decoder --ordered
$env:BLACKWELL_Q4_NUMPY='1'
& $env:Q4_EXE '--gtest_filter=Q4Stage.Decoder'
python -u scripts/q4_decoder.py --compare out/q4-portable
Remove-Item Env:BLACKWELL_Q4_NUMPY
$env:OPENBLAS_NUM_THREADS='1'
python -u scripts/q4_hybrid_reference.py
$env:OPENBLAS_NUM_THREADS='4'
python scripts/q4_generation.py prepare
python -u scripts/q4_generation.py independent
python -u scripts/q4_generation.py run
python scripts/q4_generation.py evaluate
~~~

The explicit plan uses the root tokenizer regex read as a literal, dense
rank file, separate controls, no BOS, effort off and termination by either
248046 or 248044. Compare the private C++ formatter against every chat
case and the Unicode/system/literal-delimiter probe. No downloaded Python
is executed. The independent stage uses the existing promoted NumPy
decoder on the first chat plus the expected BLUE token. It separately
predicts BLUE and the EOS after teacher forcing. This is a semantic
diagnostic, not native BF16 serving. The ordered path checks a specified
FP32 arithmetic order. Compare both without altering tolerances.

Run uses the same fixed configuration for each policy, 1024 slots, depth
one, four one-thread teams when enabled, 64 MiB PLE, context 384. One
fresh process per policy. The first request includes cold runtime effects.
Preload time excludes tokenizer construction. Later requests reuse the
loaded model and PLE, with sequence and expert slots reset. The last p64
repeats the earlier p64 after other trials. No OS page-cache flush.
The fixture synchronizes the last prefill logits, times callbacks including
token selection and stops decode timing at the final visible token.
It also records total time, including final state advancement. Assignment,
bytes and worker times cover the entire request, not just output tokens.
Activation wait and return submission are host wall durations, not DMA
durations. GPU samples are device-wide every 100 ms including initialization,
capture and other clients. Zero utilization samples do not prove engine idle
duration. CUDA free bytes and process peaks are sampled at request boundaries.

Free greedy runs have no forced answer. Score exact trimmed answers with
EOS, maximum 12 selections for the seven tasks in scripts/q4_generation.py.
Separately compare identical teacher-forced target sequences including
248046. The first prompt has a complete layer trace. Other prompts supply
full target logit rows. See out/generation-{first,gpu,dynamic}.json for
IDs, raw bytes and timing. Invalid UTF-8 stays visible to evaluation.
The evaluator writes out/generation-summary.json before returning a
nonzero status on any gate failure. Never treat a completed test executable
as an evaluation pass. Large captures stay ignored.

## Focused failure diagnosis

Run `python scripts/q4_hybrid_reference.py --gate-crossing` with the
fresh ordered capture and rounding DLL. This independently compares
the CPU implementation with the ordered GPU arithmetic for position
2, layer 6. The unflagged FP64 diagnostic remains separate. Current
failures are intentional gate outcomes. See the measured results.

For the isolated recovery test, set BLACKWELL_Q4_ASYNC, REPLAY_ONLY,
PROTECTION, GENERATE and LIFECYCLE_ONLY to 1 (same BLACKWELL_Q4_ prefix
on each), SLOTS to 1024 and HYBRID to first. Invoke the decoder filter
directly. The same-policy control must pass before examining cross-policy
differences. The latter remains a strict assertion. Run mode clears
inherited Q4 switches and executes all three policies in sequence even
if one executable fails. Its aggregate status and the evaluator both
retain the failure. Inspect logs before reusing outputs.
