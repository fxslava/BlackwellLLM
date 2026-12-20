# Wave 8 expert bank layouts

[Wave 7 reference](wave7.md) · [Synthetic layout probe](../../scripts/q4_bank_layout.cu) · [Record format](../../src/core/q4_record.h) · [Storage owner](../../src/core/moe_storage.cpp)

**Keep staging bounded.** Registering an entire layer yielded the best isolated upload time. A single pinned layer already exceeds the connected plan's 96 MiB cap. Contiguous pageable storage with direct cudaMemcpyAsync consumed nearly its entire wall interval inside CUDA calls. The [pipeline probe](async-pipeline.md) tested both 8 × 3 and 16 × 2. A [connected trial](wave8.md#controlled-alternatives) retained 8 × 2 after the extra slot lost at 12K.

## Measured transfer matrix

RTX 5070, Windows WDDM, Ryzen 5 7500F, CUDA 13.2, MSVC 14.43, SM120. Each cell gives median **milliseconds per complete 256-expert layer** across five shuffled trials following one warmup per shape. Each column represents the number of records in one H2D call. Wall time starts before the first reuse wait and ends after the transfer stream drains. It includes CPU staging where needed. Setup, deallocation, destination poison and verification are outside the timed interval. All 180 measured samples and 36 warmups passed full byte comparisons. This isolated comparison shares the desktop and CPU with other work. It excludes inference, KV DMA and model loading. Close timings may reflect run variance.

| Source and staging | 4 | 8 | 16 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Scattered records, two slots | 39.63 | 38.15 | 37.65 | 38.22 | 38.66 | 40.51 |
| Scattered records, three slots | 36.57 | 37.10 | 35.80 | 36.68 | 38.92 | 41.94 |
| Contiguous RAM, two slots | 37.03 | 37.48 | 37.61 | 38.37 | 39.44 | 40.09 |
| Contiguous RAM, three slots | 36.03 | 37.43 | 35.06 | 36.76 | 37.60 | 43.74 |
| Contiguous RAM, direct pageable | 41.26 | 42.91 | 42.07 | 41.90 | 43.99 | 43.96 |
| Contiguous RAM, direct registered | 26.42 | 29.50 | 27.89 | 25.77 | 27.02 | 25.78 |

Ring depth is capped by the number of bursts in a layer. Both 256-record ring cases therefore use one slot and their differences show variability. The dynamic baseline models the engine's immutable per-record preload using shuffled allocation addresses. Prepacked RAM uses a single page-aligned slab in expert order. A ring copy from this layout replaces N separate memcpy calls with one sequential memcpy per burst. Each slot has a completion event and the producer waits on its own event before overwrite. Registered transfers use cudaHostRegister on the whole layer once per sample and keep it valid through the final synchronization. Effective GB/s divides the payload by total timed wall, including host and driver delays.

| Selected case | CPU pack ms | Copy and event API ms | Fence and drain ms | Setup / teardown ms | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| Dynamic 8 × 2 | 28.92 | 0.30 | 8.90 | 2.14 / 2.71 | 11.87 |
| Dynamic 8 × 3 | 30.41 | 0.29 | 6.28 | 3.27 / 3.89 | 12.21 |
| Dynamic 16 × 2 | 28.09 | 0.21 | 9.21 | 4.62 / 5.38 | 12.03 |
| Contiguous 8 × 2 | 28.27 | 0.28 | 8.96 | 2.47 / 2.57 | 12.09 |
| Direct pageable 8 | 0 | 42.83 | 0.08 | 0 / 0 | 10.56 |
| Direct registered 32 | 0 | 0.02 | 25.74 | 2.11 / 10.20 | 17.58 |

Medians are independent. Ring setup allocates pinned host storage and direct registration pins existing memory. Converting previously scattered records into the slab took 50.03 ms once, including first writes. An integrated immutable replica loader could populate the slab directly and expose stable subviews. The latter is a design option. This experiment measured no cache counters. Sequential access reduced packing by only 0.65 ms at 8 × 2 and left the full CPU copy in place. A single 453 MB traversal has little temporal reuse. The pageable API time is consistent with internal staging or throttling. Its breakdown is opaque.

## Capacity and traffic

Every case submits 452,993,024 H2D bytes per layer, including eight padding bytes in each 1,769,504-byte record. Changing burst size adds no H2D bytes. A 12K run over 480 streamed layers would transfer 217,436,651,520 bytes. The [measured reference](wave7.md) used 190,526,034,688 bytes of it. Skipping 26,910,616,832 unused bytes would require route information before the corresponding upload. The probe's D2H verification is extra lab traffic only.

One authoritative layout for all 40 layers costs 18,119,720,960 host payload bytes before allocator metadata. Keeping a second full prepacked copy would double this. The synthetic probe holds two one-layer layouts and one verification layer plus up to one pinned layer, under 1.82 GB of host payload. Device storage is one layer. Direct registration locks existing pages. Runtime registration and unregistration on every visit would reintroduce the setup and teardown costs. A persistent all-layer registration would pin over 18 GB.

| Records per call | 4 | 8 | 16 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| Calls per layer | 64 | 32 | 16 | 8 | 4 | 1 |
| Two-slot pinned MB | 14.16 | 28.31 | 56.62 | 113.25 | 226.50 | 452.99 |
| Three-slot pinned MB | 21.23 | 42.47 | 84.94 | 169.87 | 339.74 | 452.99 |

The Wave 7 fixed plan reserves 60,640,772 pinned bytes, of which 28,312,064 belong to the expert ring. Holding all other reservations fixed leaves 68,334,588 bytes for a replacement ring, up to 38 records. This assumes demand staging can reuse the same storage after a drain. If a distinct ring is added alongside the existing one, its allowance is only 40,022,524 bytes. Do not treat 16 × 3 or larger rings as eligible under this plan. A production slab also needs the same outstanding host lease, cancellation, rollback and decode guarantees as the existing record owners.

## Reproduction

Build in an external directory using the VS 2022 x64 developer prompt. Set ENGINE to the Engine checkout.

~~~cmd
nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=/utf-8,/MD,/Zc:preprocessor "%ENGINE%\scripts\q4_bank_layout.cu" -o banks.exe
~~~

Run banks.exe once under the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md#direct-tests), redirect stdout to a fresh CSV and require exit zero. Group by mode and experts. Take the median of each reported metric across the five rows. Raw data and executable hash are in the private evidence directory Evidence/S01/e7fd084d2e314889be04a5f26cb4b402/w8/banks as layout.csv and layout.csv.json. This GPU job lasted 28.68 seconds.
