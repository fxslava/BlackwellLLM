# Wave 17 Oracle DMA design

These experiments require the pinned max14 plan, graph mask 31, fusion 7095, fixed slots and Perfect Oracle +2 with eight candidates. Leave BW17_DMA unset for the original path. This replaces speculative expert copies only. Demand misses in the first two layers, KV and PLE transfers keep their existing paths.

## Bindings and measurements

Run the exact workload first with `BW17_DMA=record` and `BW17_PLAN` pointing to a fresh private file. The recorder writes one 76-byte row per nonempty speculative group. Each row has 19 little-endian uint32 fields covering Oracle row, recurrent plane, count, eight expert IDs and eight slot indices. Only the first count entries in each array are valid. Generate separate files for different prompts, turn orders and decode lengths.

Reuse that file with A, B and C. Before each request the owner instantiates and uploads graphs for up to 128 tokens. Each launch verifies the actual row, plane, count, ordered expert IDs and slots. A missing or mismatched entry costs a fresh on-demand instantiation. The plan never changes an eviction, authorizes a read or supplies a route to the decoder. No static launch edits an executable. A plan-free run uses on-demand instantiation throughout.

The `[wave17-prep]` log measures creation and upload before prefill. The free-memory delta can include allocator and desktop activity. Preparation contributes to first-token latency. The final `[wave17-dma]` log counts launches, combined launches, copies, hot builds and memcpy updates. Hot build and update times are host wall time within decode and exclude graph launch. A zero-update run can still have hot builds.

## Execution

* **B** launches a serial chain of H2D nodes on the transfer stream. The slot reader waits precede the batch. All ready records follow the entire batch, so individual copies no longer become visible one at a time.
* **A** gives the DMA chain and the next front graph independent roots on a nonblocking launch stream per next layer. With prediction at L, the compute child contains the L residual and the L+1 front through the GDN router or the attention prologue. A transfer input event orders the copies after all overwrite waits. A separate producer input event orders the compute branch after the current expert join. The transfer FIFO waits only for the last copy, and the producer FIFO waits only for the front exit.
* **C** extends A across the layer boundary through the L+1 shared and resident graph on GDN layers. An intermediate event releases route visibility after the front. The producer waits for the shared exit after recording visibility. The owner can validate the previous group while independent resident work runs. Full-attention layers retain their KV decisions and use A. Both A and C use B for prediction at layer 0 because the PLE join intervenes. Empty predictions retain ordinary compute graphs. No variant speculates across a second unresolved router decision.
* **update** lazily instantiates a B executable per nonzero copy count and calls `cudaGraphExecMemcpyNodeSetParams1D` on every reused node before launch. The same transfer stream serializes uses.

A research trace wraps each graph submission in `wave17.dma.MODE.TARGET.ID...`. The target is L+2. The admitted IDs follow the serial copy order. In A and C, the host scope belongs to L but the front and optional shared child belong to L+1. The input event records appear in transfer then producer order. The external waits follow in DMA then front order. Model the internal event edges explicitly from this topology when a trace omits graph event activity. Do not equate launch completion with either branch's release.

## Transaction boundaries

The same owner reserves hits, outstanding predictions and all current readers before choosing victims. Previous route visibility retires the projected table reader. A and C project L+1 once after choosing the L+2 victims and before launching the front. The L+1 snapshot queries only earlier prediction records. The GPU writes its own resident mask. Newly leased slots stay private through ordinary readiness checks and terminal use. No speculative plan bypasses route, probability, scale or deferred status validation.

On a failed cross-stream join the launch stream is drained before returning the error. A cancellation between the front and shared waits drains the combined streams in the session error handler before ordinary expert teardown. Re-entry selects the current recurrent plane and clears the ahead marker, including replay from the committed prefix. A changed binding takes the checked on-demand path. The decoder still commits only after the end-of-tile fence.
