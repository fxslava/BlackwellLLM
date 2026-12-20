# Wave 10 · Single-row expert status initialization

The opt-in precleared path uses the existing StatusInit contract in the GPU branch of [Step::ffn](../../src/core/q4_forward.h). It changes only single-row GPU batches with a nonblocking expert stream. The synchronous per-operation checks, hybrid scheduling, grouped calls and wide prefill kernels retain their previous initialization paths.

## Ownership and ordering

Scratch takes the rank permutation, one down row, 56 status words and then the expert workspace, in that order. Each allocation advances one contiguous span. The existing clear_expert call zeroes the continuous region from down through the end of the workspace. Its first 2,048 words cover down and its next 56 words cover the status array. In both normal and early demand modes, [fence_inputs](../../src/core/q4_offload.h) records an event on the legacy stream after that clear. Compute waits on this event before its first consumer. Early DMA writes only weight slots.

Rank j exclusively owns status words 7j through 7j+6. Only passing a non-null status array enables reuse of the initial clear. The PLE block decoder and the three pairs of activation and projection calls advance the status pointer once per operation. The host checks all 56 words after the final ordered scatter and before merging the residual. On cancellation the usual stream drain precedes scratch reuse. No operation can reset a preceding error.

| Clear target per rank | Relative status index | Decision and reason |
|---|---|---|
| [E4M3 block decode](../../src/kernels/q4_ple.cu) | 0 | Skip one redundant reset. Invalid encodings set the flag atomically and write a zero scale. |
| [NVFP4 quantize](../../src/kernels/q4_gemm.cu) | 1, 3, 5 | Skip three redundant resets. Invalid inputs set their own flag and can suppress output stores. |
| [E2M1 scale check and projection](../../src/kernels/q4_gemm.cu) | 2, 4, 6 | Skip three redundant resets. The scale checker sets the flag on nonpositive or nonfinite values. The following projection checks that word before writing. |
| Routed accumulator | Separate allocation | Retain. Ordered scatter adds to the prior value. |
| Down, status array and provisional workspace | One contiguous clear per layer | Retain. Some failure paths skip writes. This clear initializes all status words. |
| Final merged row | Separate allocation | Retain for this experiment. Removing it would be a separate intervention. |

The expected difference is 40 layers × 8 experts × 7 resets = 2,240 fewer cudaMemsetAsync calls per full GPU forward, covering just 8,960 bytes. On the [Wave 9](wave9.md) 2,362-call schedule, this predicts 122 remaining calls if other work stays fixed. The kernel launch count and arithmetic should remain unchanged. The 4.64 ms inclusive API time in that profile overlaps other work. It cannot be subtracted from the token clock.

## Test and measurement

Run the validation_tests filter Q4WideCuda.SingleRowPreclearedStatusMatchesResetAndRetainsFailures under the workspace GPU lease. The fixture poisons scratch with 0xff before every call, compares repeated one-row FFN outputs bytewise between reset and precleared modes, and exercises both dispatch orders. A bad first expert tests error retention across subsequent successful ranks. A zero down scale in the last expert tests status word 55. Each failure must reach the batch error check, cancel and retry. A clean fixture exercises both cold misses and resident hits.

Compare identical connected prompts with the opt-in flag toggled alone. Check output IDs, actual API counts, GPU idle time, path movement and interleaved ordinary decode clocks before drawing conclusions about speed.
