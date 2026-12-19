# Precision continuation after the third wave

**Keep the draft guarded.** Begin with the sibling Golden PRECISION_INVESTIGATION.md and PRECISION_REPRO.md. Use the paired integration commits, leaving the ten paired worktrees intact. All paths below are under D:/Projects/q4p. Branches in each repository are codex/q4-precision- followed by the directory name. E and G are separate Git repositories. The original develop pair was 084fd39 and 682d59f. Do not reuse the development or QSA output directories.

## Source and artifacts

| Directory | Engine | Golden | Purpose |
|---|---|---|---|
| integration | d72e5c6 and 6092bc1 | 6c52a2f, 93568bd, ebdda70, ac1c398 plus final reports | Draft projection test, architecture review, expanded Golden diagnostics and gate record |
| architect | f504fbf | 682d59f | Independent review before integration |
| reference | 084fd39 | 6679c96 | Checkpoint, upstream adapter, template and cache audit |
| suite | 084fd39 | 57ccda3 | Trace reader and W4A16 review, archived compatibility |
| hyperconnection | 084fd39 | dbf5eef | First-router causal substitutions, also integrated |
| bf16 | 084fd39 | 6ab0c3d, 5fd8e2a | Gate and cast probes, paired activation capture |
| nvfp4 | 084fd39 | c321f16 | NVFP4_INVESTIGATION.md, actual Engine CUDA vs scaled_mm, witness interventions |
| routing | 084fd39 | 15fb081 | CUDA ordering and diagnostic-only route substitutions |
| attention | 084fd39 | e6ec3dd | ATTENTION_PRECISION.md and Step adapter for GDN and QSA |
| w4a16 | 185b3a4 | 63636a0 | W4A16_RESULTS.md, paired CPU adapter and separate Golden GPU reference |

The production tree is unchanged. The new synthetic test in tests/validation/test_bf16_linear.cpp verifies exact powers-of-two operands, positive and negative midpoints, an additional small term, and final-only rounding on a nonblocking stream at 1, 8 and 28 rows. These are operator shapes. No extended session context was admitted. Build logs and validation live in integration/E/out. The Golden binary was built before the test-only addition and reader changes. Neither altered code compiled into golden_tests. SHA-256 golden_tests.exe 18bf4af11b0b74575952fe4505827a1471d5b4fe71fc06db84a5b6ad3c56b121 and validation_tests.exe 4743b8c5815c8a41d1a5d9e096b4e94df86b5f0c459b77eaf3b77e40a3358ea4.

In integration/G/out retain Integrity.log, native.log, q4-native.npz, rel-independent.npz, generation.json, bf16/, free.log, free-native.json, uninterrupted.npz, additional/, q4-decoder/, q4-portable/, ordered-retry.log, portable-retry.log, crossing.log, fp64.log, hc.log, batch.log and conn-*.log. The first comparison attempts used a missing sibling path. The retry logs use Q4_ENGINE_ROOT resolved to ../E. Do not count the original comparison exceptions as numeric failures. Never regenerate over these as a way to pass a new gate. Use new ignored output with paired commits.

Use a clean shell at each G. The local env.ps1 sets the model, Q4_EXE, Q4_ENGINE_ROOT, offline flags, BLAS count and frozen Python dependencies relative to the current working directory. Check the resolved paths. The local gpu.ps1 wrapper takes a script block and serializes GPU experiments with a named mutex and gpu.log. It cannot police unrelated applications. Check that the GPU is available before each timed run. Run checks with explicit process exits and fixture markers. Retain all failing gate exits. Avoid setup on the model disk. No public admission, default switch or branch publication is required.

## Remaining work in priority order

1. Reproduce the sole GDN residual at t4/944 in the eleven-row attention probe. Hold every projection operand fixed. Export four-tap convolution input/output, pre/post SiLU, normalized Q/K, beta, decay, decayed state, predicted value, update, query read, normalized value and sigmoid output. Substitute one boundary at a time in Golden. Compare sequential vs upstream chunk math, compiler contraction and FP32 reciprocal behavior before changing any cast. Assert state as well as output. Preserve the CPU and CUDA historical gate witnesses.
2. Keep the 28-row upstream default and current warp-order Engine as distinct controls. Trial an explicit hardware projection policy only if it can match the original shapes at all relevant linear boundaries and retain current scheduling invariants. Test prompt groups 1 through 8, 28+1 and 29. Padding a token to a particular observed prompt length is diagnostic only. Check behavior under tied top-k without silently changing the existing stable policy.
3. Isolate JSON causality on its original 30-token prompt. Collect every layer in a separate Golden run. Substitute reference HC, attention, route sets, normalized weights and expert joins independently on matched inputs. Record whether each intervention restores the 4754 vs 71093 ordering and the full logit row. Do not turn overrides into production policies. Keep the dialogue lowercase miss scored even though the adapted model also generates uppercase.
4. Sample real down-projection codes and scales before and after the first changed gate and up outputs. Extend identical-input native GEMM checks to other shapes and contrast against the actual serving packer and tie policy on suitable hardware. Preserve both threshold witnesses. Distinguish shared-expert contributions, weighted addition and index order. Full GB300 serving provenance remains unavailable on this host.
5. The W4A16 worktree is a diagnostic pair. It has a CPU expert path and a full Golden reference. Its adapter depends on that Engine branch. Do not transplant it alone. A full scheduler study needs CUDA weight-only execution and CPU/GPU equivalence, then a paired 256+128 benchmark with matching residency, memory reporting, warmups, multiple samples and isolated host load. Apply the same benchmark to any proposed numerical correction.
6. Re-run default and draft Release suites, sanitizer matrix, all frozen numerical rows, free and held-out tasks, replay, retry and cross-policy verification on any new candidate. The present verification covered draft Release. Do not extend context beyond 4,096 or interfere with QSA optimization. Keep existing session admission limits.
