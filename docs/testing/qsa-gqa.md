# GQA compatibility under the private QSA contract

## Admission and ownership

* Existing PagedKVManager in src/core/kv_cache/paged_kv_manager.cpp owns
  sequence management and reserves the mapped pages before scatter. Existing
  paged flash launchers borrow separate BF16 K and V pools per layer, each
  [physical page, KV head, 16, D], and a device block table with valid page
  IDs for ceil(sequence length / 16) entries. Positive Q and KV head counts
  require an integral ratio. D must be a positive multiple of 16 through 128.
  These are caller preconditions. The kernel does not diagnose violations.
  Decode uses the final position. A prefill of T rows occupies the last T
  positions, with 1 <= T <= sequence length. Order scatter and attention on
  the same stream and retain pools and tables until the consumer completes.
* Existing Qwen3.5 gated full attention in src/core/engine.cpp has its own
  D=256 launchers in full_attention.cu. Its ordinary path uses continuous
  FP32 K and V with per-branch slices. The optional compressed path retains
  its existing restrictions. Preserve the query/gate split and partial RoPE.
* No current GQA caller accepts a QSA token-major descriptor. Even with
  16-token pages, a direct cast would misaddress K and V. Converting pools
  would add copies and lifetimes without serving a caller. Keep the existing
  dispatch and managers unchanged. This check covers compatibility only.
  It grants no support for running GQA through the new PageStore, QSA
  selection, RAM staging or the draft INT8 reader.

## Weight-free verification

Engine 2918e36 with Wave 2 local changes, unchanged GQA sources, RTX 5070,
CUDA 13.2, MSVC 14.43, sm_120. From the isolated Engine directory in a
VS 2022 x64 Native Tools prompt with toolset 14.43, after building Release
validation_tests in out/qsa, run each command and require exit zero.

~~~bat
out\qsa\tests\Release\validation_tests.exe --gtest_filter=FullAttentionChunkValidation.*:GatedDeltaChunkValidation.*
if not exist out\gqa mkdir out\gqa
cd out\gqa
nvcc -std=c++17 -arch=sm_120 -c ../../src/kernels/paged_flash_attention.cu -o flash.obj
nvcc -std=c++17 -arch=sm_120 ../../tests/standalone/test_paged_attention.cpp flash.obj -o paged.exe
nvcc -std=c++17 -arch=sm_120 ../../tests/standalone/test_parity_paged_vs_fp32.cpp flash.obj -o parity.exe
paged.exe
parity.exe
~~~

All 14 full-attention and recurrent chunk tests passed. All four standalone
paged cases passed with worst absolute error 0.003884 against 0.05. Both
dual-oracle cases passed with worst error 0.0009766 against the BF16 CPU
bound of 0.004 and 0.001214 against the FP32 bound of 0.05. Both stale-page
negative controls were detected. These are synthetic numerical checks.
Qwen3.5 real-weight parity and performance remain separate gates.
