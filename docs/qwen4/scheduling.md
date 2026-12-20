# Wide expert scheduling

Run the offline attribution against the complete [12K baseline](critical-path.md).
The script follows measured event generations, stream and thread order, DMA lanes and host joins backwards. The independent replay JSON must agree to the nanosecond.

~~~powershell
python -B scripts/q4_gaps.py turn.sqlite --replay replay.json
~~~

Of 13,928.316 ms between dependency release and device start, the winning predecessor was stream work for 11,574.707 ms, host issue for 2,283.552 ms and an event wait for 70.057 ms. The API had already returned at release for 11,226.631 ms. Only 506.043 ms intersected the job's own API. The remaining 2,195.642 ms came after return for jobs still being submitted at release. A returned API can still be buffered by the driver. This trace has no WDDM packet history to separate driver batching, OS dispatch and hardware arbitration.

Other views of the same gaps overlap. Do not sum across rows.

| Classification | Gap ms |
|---|---|
| Expert GPU / surrounding group | 7,115.123 / 3,887.725 |
| Next operation clears 4 B / 224 B / larger span | 4,161.634 / 1,915.866 / 594.488 |
| Owner in stream sync / blocking copy / event sync | 6,014.131 / 1,778.871 / 453.322 |
| Owner in kernel launch / memset API / between runtime calls | 3,159.106 / 1,115.363 / 1,279.944 |
| Concurrent expert transfer | 5,093.061 |

No CUDA allocation API appeared during prefill. Between-call intervals include unmarked CPU work and possible preemption. Descriptor preparation is not separately instrumented. The [baseline](critical-path.md) reports lookup and packing ranges. Removing all observed gap time before a clear would overstate the benefit if the next kernel inherited that delay.

The expert stream alone executed 861,376 resets totalling 1,048,799,215,776 bytes. Each of 107,672 experts reset seven statuses already cleared by its batch and cleared a full 1,024-row down reserve through the temporary span. Unique IDs per token bound group size by tile rows. Place the live rows against scratch, retain the provisional clear, and use the batch clear before the input event. Every rank keeps independent failure flags and the original host check. On identical routing the expected stream total is 177,790,255,104 bytes.

## Fixed scheduling control

Build [the probe](../../scripts/q4_reset_probe.cu) under the assigned build directory with nvcc -O3 -arch=sm_120 -std=c++20. Run under the [GPU lease](../workspace/GPU_LEASE_PROTOCOL.md). Each trial averages 100 batches with eight 37-row experts and seven single-thread sentinel kernels per expert. The clock includes one stream sync per batch. Fifteen shuffled trials follow two warmups.

| Mode | Median µs per batch | Middle 50% |
|---|---:|---:|
| 0 original clears | 337.349 | 311.863–348.872 |
| 1 live span only | 285.307 | 269.981–298.624 |
| 2 batch flags only | 301.832 | 288.676–315.964 |
| 3 both | 268.794 | 256.955–283.966 |
| 4 both in a static CUDA Graph | 87.231 | 82.608–91.885 |

This measures scheduling with fixed addresses, excluding math, route construction and graph updates. [Connected ablation](joint-replay.md) includes the bounded clears and then combines ordered computation across the streamed records. Defer graph integration until changing records, row counts and lifetime fences can be represented cheaply. Batched dispatch or fusion can reduce launches without caching a graph per route. A persistent scheduler needs explicit device publication and cancellation across bank leases. The streamed path now retains one status join at the end of each layer.
