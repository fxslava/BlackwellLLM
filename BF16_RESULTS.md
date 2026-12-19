# Q4 BF16 execution and release gates

Local implementation on codex/qwen-moe, starting at Engine
335b0fed489228e029ea72445b6525f741416897 and Golden
2e563646b18c6449f296f67f61bb6ebfce881535.
Measured Engine **43ccf9bd35efc4e60d0f3615d239c0c799aa1a75** and Golden
**588c90889fad3fcfdfbe37e6aef08ebc26b1b910**. The following documentation
checkpoint also supplies the optional layer-zero diagnostic.
Model **00b1f612ea8c24739c2fc38d010d92ce54349e22**, four SHA256-verified
shards, 124267 tensors, 122880 expert fields. Windows Release on
RTX 5070 and Ryzen 5 7500F, same hardware as the [previous session](PRECISION_RESULTS.md).

## Reproduce

Use the [base environment and cached reference setup](GENERATION.md).
Regenerate the plan and independent NumPy first chat once. Run the
cached reference with its isolated Python dependencies and offline
settings. Never run two GPU models simultaneously. The model stays
read-only and all captures stay in ignored output. The original
ordered commands omit --bf16. The new session arithmetic is explicit.

~~~powershell
python scripts/q4_generation.py prepare
python -u scripts/q4_generation.py independent
# Apply the isolated Transformers environment from GENERATION.md.
python -u scripts/q4_native.py run
python -u scripts/q4_generation.py run --bf16
python scripts/q4_generation.py evaluate --bf16
$generation = $LASTEXITCODE
python scripts/q4_native.py compare --bf16
$parity = $LASTEXITCODE
# Optional diagnosis after both summaries. Requires q4_rounding.dll.
python scripts/q4_rounding.py --localize-bf16
if ($LASTEXITCODE -or $generation -or $parity) { throw 'Q4 verification blocked' }
~~~

Check each preparation and capture command before proceeding. Inspect
both evaluators even if the first fails. The generation report records
fixture, stream, cross-policy, exact-answer and independent NumPy
checks separately. It exits nonzero for any failure. The cached BF16
test uses its own full numerical and discrete checks. An arithmetic
tag prevents mixing modes. The optional projection diagnostic has no
role in choosing reference values.

For connected replay, use the primary executable and the [hybrid
procedure](HYBRID.md) with BLACKWELL_Q4_ASYNC, BLACKWELL_Q4_REPLAY_ONLY,
BLACKWELL_Q4_PROTECTION, BLACKWELL_Q4_CONNECTED and BLACKWELL_Q4_BF16 set
to 1, BLACKWELL_Q4_SLOTS set to 1024, generation off and four teams.
Run GPU first, then first and dynamic. Check every fixture and run
`python scripts/q4_connected.py --bf16`. Unsupported flag combinations
fail before model creation. Native profiling with the historical
q4_cpm decoder parser is unsupported.

## Numerical contract and findings

The opt-in Engine rounds to BF16 at model-specific boundaries with
FP32 storage. The production draft uses warp-order GEMV, local-scale
FP32 NVFP4 dot products and rounded projection outputs. The independent
backend uses upstream Transformers 5.27.0, torch 2.13.0.dev20260516+cu130,
cached BF16 inference and SM120 scaled_mm with selected PLE reads and
Golden activation packing. It is an adapted reference and makes no
vLLM parity claim. The independent NumPy reference is unchanged.

| Check | Result |
|---|---|
| Ordered and portable controls | 1812 files per mode regenerated, exact aggregate hashes vs pre-change captures |
| BF16 GPU vs each hybrid | 24380/24380 exact on 115 positions, no route changes |
| Free generation vs GPU | 12/12 runs, 436/436 visible IDs, exact EOS and repeat for each mode |
| Teacher forcing across policies | All 21 complete logit rows identical, KL and maximum delta zero |
| Cached BF16 vs each policy | Top-1 20/21, ordered top-eight 0/21, all 21 rows outside frozen numeric bounds |
| Native distribution | KL(native ∥ Engine) 0.0850481, maximum logit delta 8.34375 |
| Expected teacher tokens | Native 20/21, Engine 19/21 |
| Target NLL | Native 0.145594, Engine 0.232370, previous ordered 0.199115 |
| Promoted NumPy vs BF16 Engine | BLUE and EOS top-1 agree. Neither ordered top-eight agrees. First failure t0/L0 router, max 0.02162552 |

First chat trace SHA256
`1466a3f7ae7eb942520d098d049c238ec9cffac42aa792658420a7c7a72ec965`.
All three decoder fixtures passed, including the CPU-first lifecycle
exercise with mixed prefill, retry, cancellation, allocation exception,
stop suppression, seeded sampling and reset. Both independent evaluations
exited nonzero. See out/bf16/generation-summary.json and native-summary.json.

### First divergent boundary

The initial BF16 hyper-connection normalization matched at every element
in the upstream single-token and 28-token prefill probes. At the first
down projection the single-token and batched upstream paths differed in
31 of 256 values for the same first input. The ordered warp replay
differed in 24. At the first router, the 28-token path differed from
Engine in 38 entries (max 0.03125), upstream single-token in four, and
the single-token probe with warp reductions in zero. The first different
expert was 202 vs 86 at t0/L0. Native logits for 56, 86 and 202 tie at
−4.8125. Engine gives 202 a higher score. The first index order change
is t10/L31. This diagnosis stops before routed execution. It does not
explain the separate JSON miss by itself.

### Behavioral quality

All policies generated BLUE, Cobalt, 3, 42, a fenced JSON object, 中国
and Mira. All returned valid UTF-8 and EOS 248046. The earlier JSON
prose and length-limit failure disappeared. The exact requirement is
still bare `{"ok":true}`. The opening fence token 71093 differs from the
reference's 4754. None of the policies passed the required 7/7. Each
scored **5/7**. Keep the prompts, case, punctuation, EOS and limits frozen.

There is a direct conflict on the dialogue task. On the identical prefix,
the cached reference assigns 21.0 to token 34 (uppercase C) and 18.5 to
82601, the required first lowercase token. Exact native ranking and
unmodified greedy selection cannot also begin the required answer.
No output repair, constrained decoding, tie override or prompt change was
used. The native run was teacher-forced, so this is not a native free-run
score. The contradiction does not excuse the other numerical failures.

## Performance

All modes completed 16 + 32, 64 + 64, 128 + 128, 256 + 128 and the warm
64 + 64 repeat. One process per policy. The following timings refer to
the 256 + 128 trial, including formatting in the prompt. TTFT excludes
initialization. Decode rate uses the 127 observed inter-token intervals.

| Mode | Init s | Prefill tok/s | TTFT ms | Decode tok/s | Previous tok/s | P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| GPU | 14.40 | 16.65 | 15379 | 13.96 | 13.07 | 70.82 / 81.50 |
| CPU-first | 14.44 | 21.03 | 12173 | 20.54 | 12.10 | 48.31 / 52.10 |
| Dynamic | 14.45 | 20.24 | 12649 | 19.99 | 14.79 | 49.76 / 53.13 |

Separate teacher-forced replay gave 14.21, 18.71 and 18.06 tokens/s
over 135 intervals. The independent CPU reference was being prepared
during the connected run, so use the isolated free runs for performance.
A focused synthetic CPU probe measured 55.73–56.54 microseconds per
512-value BF16 SiLU row vs 0.53–0.59 with the 128 KiB lookup table.
It checked all finite BF16 gate encodings with synthetic up values.
Both activation and accumulation changed, so the end-to-end speedup
cannot be attributed solely to the lookup.

CPU completions / GPU hits / misses at 384 positions were
0 / 86932 / 35948, 122880 / 0 / 0 and 92092 / 29876 / 912.
Maximum observed process peak working set 18484969472 B, maximum
observed commit 26351214592 B, minimum post-trial free device
3925868544 B. Tracked pinned bytes 28443360 GPU and 28517088 hybrid.
No increases to the admission limit or changes to cache architecture.

## Decision

**Private experiments only. Public NO-GO.** The default CLI failed at
CreateBlackwellTokenizer because the public root tokenizer files were
absent. Direct COM creation with the real index and 384 positions
refused qwen4_moe_text with 0x80004005 and returned a null engine.
Bridge and GUI generation remain unverified. Long context is deferred.
No public registration, push or release.
