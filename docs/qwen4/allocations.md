# Q4 allocation audit

Two independent scopes. The Wave 7 quietTrace capture covers the complete 12,288-token process with three decode transactions through EOS. The MSVC heap probe uses a separate 4,096-token connected pressure run with two decode transactions. Both use width 1,024 and late streaming. These are isolated diagnostics of the Wave 7 parent and a child candidate. They do not measure subsequent integration changes.

## CUDA

The runtime trace had no CUDA allocation, free, host registration, stream creation or event creation during either active interval, including async variants. The CUB block sorts and scans use shared temporary arrays. No recurring CUDA allocator synchronization appeared. Fixed slots exclude intentional elastic resizing.

| Startup operation | Calls | API ms |
|---|---:|---:|
| cudaMalloc | 918 | 41.988 |
| cudaHostAlloc | 10 | 6.457 |
| cudaFreeHost | 1 | 0.698 |
| Stream / event creation | 5 / 282 | 0.058 / 0.249 |

Teardown released all 918 device allocations, nine remaining pinned regions, five streams and 282 events. Nsight runtime activity lacks allocation sizes. The ordinary trace excludes driver-private heaps.

| cudaMemsetAsync | Calls | Bytes | API ms | GPU ms |
|---|---:|---:|---:|---:|
| Prefill | 13,740 | 8,053,220,400 | 49.070 | 10.227 |
| Decode | 7,086 | 99,233,304 | 14.083 | 2.054 |

Prefill averages 1,145 clears per tile. The two H-wide clears per layer account for 960 calls and 8,053,063,680 bytes. The remaining 480 batch flag and 12,300 four-byte clears protect provisional work. Preserve status semantics. Decode averages 2,362 clears per token.

## Host

The research CLI intercepts executable static CRT malloc, calloc, realloc, free, scalar new and sized and unsized delete with a fixed return-site table. It counts requested bytes and elapsed allocator time including timer overhead. Unsized frees report no bytes. Shared-library internals, custom arenas and OS page faults are outside coverage. Asynchronous workers inherit the current owner interval. Aggregates are inclusive across threads. Layer buckets omit between-layer work.

| Interval | Baseline allocations / bytes | Reuse allocations / bytes | Allocation plus release ms before / after |
|---|---:|---:|---:|
| Startup through first prefill | 4,870,034 / 18,590,630,785 | 4,870,035 / 18,590,761,952 | 517.8 / 503.9 |
| Prefill | 76,764 / 105,350,572 | 1,306 / 99,783,169 | 10.351 / 2.629 |
| Decode including selection | 3,159 / 204,724 | 11 / 1,780 | 0.344 / 0.020 |

Mean prefill allocation counts per token, tile and layer visit fell from 18.74, 19,191 and 479.8 to 0.319, 326.5 and 8.16. Decode fell from 1,579.5 to 5.5 per token. No direct C allocation calls occurred during prefill or decode. The durable 83,886,080 bytes in two SpillStore::begin calls are lazy KV capacity growth. Baseline temporary routing vectors used 15,747,360 bytes across 480 calls. Wide migration closures used 686,736 bytes across 4,518 calls. Each wide hash vector cost 131,111 bytes including STL alignment. Weight paths accounted for most small objects.

The child borrows the synchronous migration callback, reuses one session-local lookup key and keeps one bounded hash vector until session teardown. The producer joins on success and failure. The child leaves routing and async tasks unchanged. Both runs passed identical token, EOS, position and stream geometry checks. Peak RSS was 18,558,566,400 and 18,557,583,360 bytes. Whole-board peaks were 9,880,862,720 and 9,882,083,328 bytes. Instrumented prefill times 9.546 and 10.260 s under variable CPU load establish no speedup. Avoid inferring E2E benefit from allocation count.

## Reproduce

Use the preserved experiment/wave8-alloc-e7fd084d Engine branch at 776e525 for baseline or 2f02800 for reuse. Build only blackwell_llm Release /MT with drafts and QSA research enabled and -DBLACKWELL_Q4_ALLOC_PROFILE=ON. Keep its PDB alongside the executable. Set BW_ALLOC_CSV to a fresh absolute filename, then run Golden scripts/q4_wave61.py with --length 4096 under its own GPU lease. Use the analysis script from the child tip.

~~~powershell
python -B scripts/q4_alloc.py --heap $env:BW_ALLOC_CSV --trace "$old/quietTrace/turn.sqlite"
~~~

The private evidence under Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/w8/alloc includes baseline.csv and reuse.csv with zero dropped heap entries. audit.json and reuse.json break down calls, requested bytes and microseconds by phase, chunk, layer and site. This diagnostic CLI remains experimental.
