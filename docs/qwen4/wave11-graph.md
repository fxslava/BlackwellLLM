# Wave 11 grouped decode graph experiment

Enable `MigrationConfig::graph_decode` with grouped, unsplit GPU decode. The
default stays off. Each expert owner instantiates and uploads one six-node
linear CUDA graph on its nonblocking compute stream during setup. Inert
construction arguments are never launched. Multirow prefill and migration stay
outside the graph. A one-row prefill tail uses the single-row path.

Each call validates the group and rank permutation, then refreshes all six
kernel nodes. This copies the current slot pointers, scale factors, scratch,
status, probabilities, output addresses and rank order into kernel arguments.
The original scale expansion, quantization, projection and ordered scatter
kernels run with unchanged dimensions. The graph launch uses the same stream
between the existing dependency and last-use events. A patch error prevents
launch. A retry patches all nodes. The joined sticky status still gates transaction output.
Immediate groups can install replica tags after the stream join and before
status verification. Failure discards them. Deferred groups check first. The owner drains the stream before destruction.

For 40 full groups per token the expected submission change is 240 direct
kernel launches replaced by 240 parameter updates and 40 graph launches.
The GPU still executes 240 kernels in this region. Parameter updates and
driver work can outweigh submission savings. Compare matched plain runs and
collect node-level traces with `nsys profile --cuda-graph-trace=node` for
kernel timing. One graph launch may correlate with multiple kernels.

`Q4BankCuda.DecodeGraphRebindsSlotsScratchAndPermutation` compares intermediate
and final bytes against direct execution after changing addresses and rank
order. It also checks rejected permutations and sticky invalid scales.
Connected output parity, cancellation, recovery and throughput require
separate session-level validation.
