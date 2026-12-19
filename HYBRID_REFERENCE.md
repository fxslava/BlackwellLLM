# Golden ordered CPU replay

Use the synchronous Q4Stage.Decoder capture from the pinned export at revision
`00b1f612ea8c24739c2fc38d010d92ce54349e22` in Golden `out/q4-decoder`.
The adapter compiles the Engine draft SIMD sources with their normal arithmetic
flags. It uses CUDA headers only. No GPU runtime is invoked by this comparison.

Run in an x64 Visual Studio 2022 developer PowerShell with toolset 14.43,
CUDA 13.2 headers, Python, NumPy and ml_dtypes, from Golden.

~~~powershell
$core = 'D:\Projects\BlackwellLLM-Hybrid\src\core'
Push-Location out
try {
    cl /nologo /std:c++20 /EHsc /O2 /MD /fp:precise /DBLACKWELL_Q4_DRAFTS /I"$env:CUDA_PATH\include" /I"$core" /LD ..\scripts\q4_hybrid_reference.cpp "$core\q4_cpu.cpp" "$core\q4_gemv.cpp" /Fe:q4_hybrid_reference.dll
    if ($LASTEXITCODE) { throw 'CPU adapter failed' }
} finally { Pop-Location }
$env:OPENBLAS_NUM_THREADS = '1'
python -B -u scripts/q4_hybrid_reference.py > out/hybrid-reference.log
if ($LASTEXITCODE) { throw 'Projection comparison failed' }
~~~

The existing Golden `complete` verifies all four shards. `read_expert` and
`expert_chain` decode the export independently and compute FP64 dots rounded
to FP32. Every gate, up, product, down, weighted contribution and routed sum
must pass both row tests in Engine `docs/hybrid_verification.md`. Zero
references require exact numerical zero. For identical input vectors,
the packed codes, block scales and restored FP32 bytes must all match
`ml_dtypes`, including zero signs. Product quantization is tested on both
CPU and reference inputs to expose threshold crossings.

This checks the CPU component with captured GPU MLP activations and original
route weights. The end-to-end scheduler, routing, state and transfer gates
depend separately on uninterrupted decoder runs. Exclude both the CPU replay
and its shard verification from performance measurement.

## Observed component results

MSVC 19.43, AVX-512 ordered mode. All 196 projections per stage passed,
covering the eight selected experts at layers 0, 1, 7, 20, 33 and 39 for
positions 0 through 3. Four additional cases exercised the actual split-shard
expert (33, 48) with zero, signed sparse, dense and captured input. All 784
quantizer checks were byte-exact. No product rounding crossed a quantization
boundary. Source log is `out/hybrid-reference.log`.

| Component | Rows | Maximum relative L2 | Maximum absolute error |
|---|---:|---:|---:|
| Gate | 196 | 1.7367e-7 | 2.3842e-6 |
| Up | 196 | 1.7422e-7 | 1.5497e-6 |
| Product | 196 | 2.9021e-7 | 5.7220e-6 |
| Down | 196 | 1.0481e-7 | 9.5367e-7 |
| Weighted | 192 | 1.0688e-7 | 1.1921e-7 |
| CPU join | 24 | 1.2529e-7 | 2.3842e-7 |
| GPU routed capture | 24 | 1.2529e-7 | 2.3842e-7 |
