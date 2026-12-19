# Qwen4 short-context reproduction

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
