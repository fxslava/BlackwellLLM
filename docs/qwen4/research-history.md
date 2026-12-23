# Qwen4 research history

## Wave 18 · GPU scheduling and DMA interference

**[Download the interactive Gantt](wave18-gantt.html?raw=true)** and open the 81 MiB HTML file locally. It works offline. Compare 25 configurations at 128 tokens and four at each of 4K, 8K and 16K. Select a layer to inspect graph dependencies, individual DMA fragments and the fitted delays on both sides of scatter.

The timelines show 372 profiled steps. The plain throughput table uses separate Release runs. With Perfect Oracle +2, advance submission and 256 KiB copies averaged 56.38 tok/s at 128 tokens over four rounds on the RTX 5070. The variants labeled beyond +2 allow earlier DMA and are diagnostic only.

## Wave 16.1 · Expert delivery and the critical path

**[Download the interactive Gantt](wave161-gantt.html?raw=true)** · [Results and controls](wave161.md) · [CPU arithmetic](wave161-integer.md) · [GPU delivery](wave161-delivery.md)

Save the [standalone HTML file](wave161-gantt.html) and open it in a browser. The 21 MiB file contains all trace data and works offline. GitHub may show a download button instead of a preview.

The viewer covers 11 configurations, each with 12 interior decode steps and 40 layers. The timelines come from profiled runs. Use the [plain decode table](wave161.md#plain-decode) for throughput.

| What to inspect | How to find it |
|---|---|
| Why compute paused before attention | Choose **GPU**, select layer **11**, then compare **KV descriptor**. Click the first selection kernel to inspect its predecessors. The original event number #1940 belongs to the Wave 16 capture. These are new traces. |
| Where cold expert weights travel | Compare **GPU**, **SM copy** and **Mapped**. Follow the H2D Copy Engine, SM staging and mapped expert bank lanes. |
| Whether CPU work finishes in time | Switch between **INT8 CPU**, **Spin join** and **Blocking join**. Follow the CPU workers and Host Node through to GPU continuation. |
| What determines step duration | Enable **Isolate path**, follow the Max-Plus lane and click an interval. Use **Fit** to restore the full view. |

Moving KV descriptor staging into the graph cut the median short-context boundary from 73.345 to 4.064 µs. At 128 tokens the plain rate rose from 45.05 to 46.41 tokens/s. The longer contexts showed inconsistent gains. Copy Engine delivery remained faster for one or two cold experts. The experimental paths remain opt-in.

## Earlier measurements

| Wave | Investigation |
|---|---|
| [16](wave16.md) | Exact CPU routing and hybrid expert execution |
| [15](wave15.md) | Predictive expert prefetching |
| [14](wave14.md) | Asynchronous GPU routing and expert residency |
| [13](wave13.md) | CUDA Graph decode fusion |
| [12](wave12.md) | Native CUDA graphs for single-session decode |
| [11](wave11.md) | GPU idle time and asynchronous decode |
| [10](wave10.md) | Expert memory and delivery |
| [9](wave9.md) | Single-session decode performance |
| [8](wave8.md) | Connected prefill and runtime overhead |
| [7](wave7.md) | Single-session GPU prefill |
| [6.1](critical-path.md) | Critical-path baseline and replay |

Return to the [Qwen4 execution guide](README.md) or the [architecture index](../README.md).
