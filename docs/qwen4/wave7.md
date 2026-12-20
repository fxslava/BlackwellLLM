# Wave 7 · Single-session GPU prefill

**GO for local strict evaluation.** The integrated draft reached **417.96 tokens/s**, up 53.7% from the interleaved control. The 500 tokens/s goal requires 24.576 seconds or less. This run still needs 4.824 seconds of improvement. The next experiment should target submission and staging of expert banks. Keep the candidate local pending review. The previous upstream parity and quality limitations still apply.

[Architecture](README.md) · [Baseline](critical-path.md) · [Gap attribution](scheduling.md) · [MoE matrix and roofline](moe-tiles.md) · [GDN matrix](gdn.md) · [Joint replay and ablations](joint-replay.md)

## Measured end to end

RTX 5070, Windows WDDM, CUDA 13.2, Release SM120, one inference session. Each new process received the same 12,288-token natural code prompt. Prefill used physical width 1,024, ordered reference attention, 64 MiB of clean KV replicas, asynchronous RAM restoration, fixed residency, 768 expert slots and late streaming. TTFT uses the CLI turn clock. Process time includes startup, generation and teardown.

| Order | Process s | Prefill s | Tokens/s | TTFT s | First decode ms | Bank wait s |
|---|---:|---:|---:|---:|---:|---:|
| Candidate p1 | 46.00 | 29.356 | 418.59 | 29.356 | 115.38 | 5.969 |
| Control ref | 61.84 | 45.176 | 272.00 | 45.176 | 121.54 | 0.366 |
| Candidate p2 | 46.01 | 29.443 | 417.34 | 29.444 | 115.05 | 6.010 |

Throughput above uses the median candidate prefill time. This is a short interleaved check on one board. Archived control rates were 274.15 and 277.20 tokens/s. During CPU builds the same control fell to 218.15. Compare only quiet trials. A separate fast-decode check produced 16.05, 16.29 and 16.48 visible tokens/s. Median 16.29 compares with 16.22 for the frozen Wave 5 run and 16.42 for Wave 6.1. All three signatures matched. Small timing differences are inconclusive.

Control runtime sources at f082cd0ce7d6 match bffeff72d759. Candidate fc157392ef5c with Golden 7dbaf9ccd4d5 has research OFF. The final research capture used the same runtime at eae83c01a457 with NVTX. All four runs matched the input digest, output IDs 3793 and 13, EOS, position 12,291, 107,672 routed experts, 3,824,488 saved dispatches and 190,526,034,688 useful expert bytes. Whole-turn KV totals were 639,984 requests, 11,381 uncovered faults and 1,713,995,776 payload bytes. Trace totals below cover prefill only.

## What changed

~~~text
InferenceSession → wide tile → ordered GDN slice or strict QSA → router and shared expert
                                                                  │
worker  → await alternate bank → pack pinned half → upload → join  │
                                                            ↓     ↓
owner   → validate routes → stable permutation → lease up to eight records
                                                    ↓
compute → decode scales → gather and quantize gate/up → paired projection grid
        → SwiGLU and down quantization → down projection → ordered scatter
        → last-use fence per batch → one sticky status read per layer → residual
~~~

* [Streamed projections](../../src/kernels/q4_bank.inl) reuse each weight for eight rows and each activation for two columns. Every row still uses its own projection scale, FP32 lane order and BF16 boundary. No activation quantization was added. Gate and up share a launch. The down quantizer consumes SwiGLU directly. A group can have fewer than eight experts if its total assignment count would exceed the tile workspace.
* [Ownership](../../src/core/q4_wide_moe.inl) allows deferred consumption only for a streamed layer. Each record stays live through the last callback and all work precedes the bank reuse event. Each expert scatters in ascending ID order on one stream. All provisional rows are overwritten, including failed conversions. An atomic flag survives every batch until the layer check. Cancellation drains the stream. Demand slots can be reused between callbacks, so that path retains per-batch checks and only clears live rows. CPU singleton experiments stay separate.
* [Ordered recurrence](gdn.md) keeps each state column across a slice and preserves both rounding boundaries. The 64-row launch replaces 64 scalar launches. Eligible aligned projections use 8 × 8 panels. Small tails and single-token decode retain existing paths. No pool grows and no public setting changes.

## Measured critical path

Times in seconds. Device work sums durations. Chain columns partition one longest path through the captured dependencies. A fast kernel can have low chain time when its consumer waits longer for an upload. Each column has a different interpretation. The final trace spans 12 transactions and 480 bank joins. NVTX and replay gave 30,051.896 ms versus 30,052.148 ms on the independent CLI clock. The initial capture under CPU load took 34,598.738 ms. See [the separate ablations](joint-replay.md).

| Component | Baseline device | Final device | Baseline chain | Final chain |
|---|---:|---:|---:|---:|
| MoE and routing | 14.620 | 7.264 | 14.617 | 1.174 |
| GDN | 9.274 | 4.727 | 9.274 | 0.154 |
| Hyper-connections | 2.711 | 2.807 | 2.711 | 0.572 |
| Device clears | 1.385 | 0.010 | 1.384 | 0.005 |
| Attention and QKV/output projections | 2.594 | 2.249 | 2.594 | 1.764 |
| Non-transfer release gaps | — | — | 13.928 | 2.014 |
| Bank packing | — | — | 0 | 6.544 |
| Transfer release gaps | — | — | 0.300 | 12.500 |
| Expert DMA | 7.822 | 7.853 | 0 | 3.748 |
| KV DMA | 0.110 | 0.117 | 0.101 | 0.077 |
| Remaining host, index, PLE and other work | — | — | 1.486 | 1.501 |
| **Elapsed** | | | **46.395** | **30.052** |

Useful kernel coverage fell from 64.94% to 59.83% because kernels finished sooner. Fully idle time fell from 9.616 to 6.974 seconds while its share rose from 20.73% to 23.21%. These are interval unions, distinct from SM occupancy. Baseline release delays concentrated around expert dispatch and resets. The final transfer residual includes 12.227 seconds preceding expert copies. Of all 12.500 seconds, 5.621 elapsed inside the issuing API and 6.878 after return. Submission was the last prerequisite for 12.298 seconds. The driver and WDDM contributions cannot be isolated without packet history. Replay preserves timing for 388 copy order inversions without inferring backwards dependencies.

| Measured family | Bytes | Active GB/s | Kernel intersection s | Overlap before → after | Uncovered s | Exposed s by replay |
|---|---:|---:|---:|---:|---:|---:|
| Expert | 217,436,651,520 | 27.69 | 2.883 | 25.95% → 36.72% | 4.969 | 3.264 |
| KV including metadata | 2,566,778,880 | 21.96 | 0.00593 | 7.88% → 5.07% | 0.111 | 0.074 |

The baseline joint forecast of 26.492 seconds was 11.85% below the quiet profile. It held host work and releases fixed while changing kernel service. Removing baseline gaps alone exposed 0.209 seconds of expert DMA. The measured schedule changed the graph and shifted the critical branch to the worker. On the final trace, independent sensitivities rank perfect transfer issue at 3.343 seconds saved, zero expert DMA at 3.264, zero bank packing at 2.700, zero non-transfer release gaps at 1.771 and doubled PCIe service above setup at 1.753. Repeating the joint 25/25/55/40 percentages saves 1.708. These projections overlap. None establishes a route to 500 by itself.

## Decisions and reproduction

**NO-GO for arithmetic substitution.** At M37 gate, Nsight Compute measured 0% elapsed tensor pipe activity for both ordered kernels, 30.18% for BF16 and 4.95% for native FP4. The latter two changed six and seven elements. The BF16 GDN projections and chunk solver also failed strict comparison. Keep these candidates isolated. Fused W4A16 MMA and asynchronous shared-memory staging remain hypotheses. Fixed CUDA Graphs lowered synthetic scheduling cost but the experiment excluded variable routes and graph updates. Persistent dispatch still needs a cancellation and bank publication design.

**Next controlled test.** The [bank probe](../../scripts/q4_bank_probe.cu) streams 32 bursts of eight records through two pinned halves and verifies all copied bytes. Eleven shuffled trials after warmup measured median layer times of 35.70 ms for memcpy, 35.85 for streaming stores, 32.18 for memcpy plus a stream query and 33.13 for both changes. This synthetic run overlapped CPU compilation. A query is a hint experiment only. Retest against real bank fences under quiet conditions before any adoption. Preserve last-use events and error checks. Hyper-connection panels also merit independent study because their device cost stayed near 2.8 seconds.

Follow the [build and input recipe](verification.md) with the paired Golden checkout. Use separate clean build directories for Draft and Research. Set $control to the baseline CLI and $candidate to the ordinary draft CLI. The Python drivers take the GPU lease. Use the [direct-test lease](../workspace/GPU_LEASE_PROTOCOL.md) for all standalone executables and sanitizers.

~~~powershell
$driver="$golden/scripts/q4_wave61.py"
python -B $driver $src $candidate $model "$logs/p1"
python -B $driver $src $control $model "$logs/ref"
python -B $driver $src $candidate $model "$logs/p2"
python -B $driver $src $research $model "$logs/quietTrace" --nsys $nsys
$trace="$logs/quietTrace"
python -B "$src/scripts/q4_replay.py" "$trace/turn.sqlite" --trial "$trace/turn.json" --joint 25 25 55 40 > "$trace/replay.json"
python -B "$src/scripts/q4_gaps.py" "$trace/turn.sqlite" --replay "$trace/replay.json" --dma
python -B "$golden/scripts/q4_wave7_check.py" "$logs/ref" $trace "$logs/p1" "$logs/p2"
python -B "$golden/scripts/q4_wave55_connected.py" $candidate $model "$logs/fast" --fast-only
nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=/utf-8,/MD,/Zc:preprocessor "$src/scripts/q4_bank_probe.cu" -o probe.exe
~~~

For 4K traces add --length 4096 and use separate log directories. Keep the same frozen corpus. Use the hardware and tool versions above for numerical reproduction. The release FMA order is architecture-sensitive.

## Numerical and lifecycle gates

Use the paired Golden tests and model environment from [verification](verification.md). The research Q4Stage.Decoder case now compares raw router logits, ordered IDs, rounded scores, routed and shared tensors, selected ranks, attention and every final logit byte against a width-eight demand control. Check all 30 recurrent states with convolution history at positions 3, 70, 71 and 82. The fixture injects cancellation after layer 7 and failure after layer 39, verifies rollback and retries. It decodes at 71 before continuation and reset. The candidate must account for the exact streamed bytes of each committed call. This is a stronger arithmetic check than comparing the two visible 12K tokens, with shorter context coverage.

Build golden_tests in the research configuration with the paired Golden directory set. In a fresh private working directory create the plan and configure the test process as follows.

~~~powershell
New-Item -ItemType Directory out/wave3
Set-Content -Encoding ascii out/wave3/plan.json '{"capacity":384,"jobs":[{"wide_life":true,"width":64,"group":true}]}'
$env:BLACKWELL_Q4_MODEL=$model
foreach ($key in 'ASYNC','GENERATE','BF16','REPLAY_ONLY','PROTECTION') {
    Set-Item "env:BLACKWELL_Q4_$key" '1'
}
$env:BLACKWELL_Q4_SLOTS='768'
$env:BLACKWELL_Q4_HYBRID='gpu'
$env:BLACKWELL_W4_STREAM='1'
$env:BLACKWELL_W4_REPLICA='1'
$env:QSA_KV='gpu'
$env:QSA_EXPERIMENT='wave3'
~~~

Under the GPU lease run the research golden_tests.exe with --gtest_filter=Q4Stage.Decoder. In a fresh shell run the ordinary draft Golden suites Q4Integrated.* and Synthetic/Q4Projection.* with the frozen files described in the build recipe. For focused memory checks use Compute Sanitizer on validation_tests.exe with --error-exitcode 91 and --gtest_filter=Q4BankCuda.*:Q4WideCuda.OrderedRecurrentColumns:Q4WideCuda.NativePanels*. These cover ragged tails, invalid scales, a persistent error flag, aligned panels, single-row projections and recurrent ordering. They do not cover the whole decoder.

One research indexer check initially expected negative infinity even in the never-written 1,025th entry after two causal runs of 512 groups. The corrected test requires the original poison bits there, exact equality for every produced score and the same ordered IDs. The 4,100-position case checks every score. No indexer runtime code changed.


| Local gate | Measured result |
|---|---|
| Draft, research OFF | 352 selected validation and 13 integration passed |
| Research | 353 selected validation and 13 integration passed |
| Golden | Eight public Q4Integrated cases, three synthetic projection checks and the private bytewise lifecycle passed |
| Compute Sanitizer | Four targeted draft cases each under memcheck, initcheck and synccheck, zero errors |
| Offline replay | Four unit tests passed. All six full trace replays agreed with CLI timing to within 0.1% |

Golden evidence/wave7 contains the sanitized comparisons, hashes, replay JSON and test counts. The private evidence root is Evidence/S01/e7fd084d2e314889be04a5f26cb4b402. Use quietTrace for the primary profile. Use ref, p1 and p2 for timing, life/test.log for state comparisons and fast/fast-summary.json for the separate decode screen. The first intended research-OFF build accidentally enabled instrumentation through a PowerShell quoting error. All reported ordinary results use the fresh Plain build with the cache explicitly checked. The draft-OFF configuration was outside this local Q4 experiment.
