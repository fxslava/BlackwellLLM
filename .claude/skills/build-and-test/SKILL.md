---
name: build-and-test
description: Build BlackwellLLM targets and run the labeled CTest suites. Use whenever compiling any target (poc_overlay, blackwell_core, blackwell_llm, tests), verifying a change builds, running validation/benchmark/integration/agent tests, or diagnosing MSVC/CUDA environment build failures on this repo.
---

# Build & Test — BlackwellLLM

Windows-only tree: MSVC (VS 2022 Community) + CUDA v13.2, Ninja. The canonical entry
points are the committed **`CMakePresets.json`** presets; `out/build/x64-Debug` and
`out/build/x64-Release` are the preset binary dirs.

## Building

From a VS Developer prompt (or any vcvars64 shell):

```bat
cmake --preset x64-debug                                  :: configure (once, or after CMakeLists edits)
cmake --build --preset x64-debug --target <target>
```

From any other shell, the transitional wrapper does the environment setup
(vcvars64 + the CUDA v13.2 INCLUDE injection nvcc needs) and forwards to the preset:

```bat
.\build_target.bat <target>
```

Presets pin `CMAKE_CUDA_ARCHITECTURES=120` and `USE_DIRECT_STORAGE=ON` (matching the
flagship overlay workflow). A bare `cmake --build` in a non-vcvars shell fails — cl.exe
is not on PATH; that is why the wrapper exists.

Useful target names:

| Target | Notes |
|---|---|
| `blackwell_kernels` | CUDA kernel static lib (`src/kernels/`) |
| `blackwell_core` | COM DLL built over the `blackwell_core_obj` engine objects |
| `blackwell_llm` / `blackwell_bench` | chat CLI / perplexity benchmark (`src/apps/`) |
| `poc_overlay` | overlay translator; ~1–2 min, POST_BUILD deploys `web/` + DS DLLs next to the exe |
| `agent_playground` | HTTP playground GUI (links core + orchestrator) |
| `agent_core`, `agent_env`, `agent_orchestrator` | CUDA-free agent stack |
| `awq_benchmark` | standalone experiment (`src/experiments/`) |
| `blackwell_cloud` | remote legs (Anthropic + OpenAI-compatible); `BUILD_CLOUD_CLIENT` (ON by default, needs libcurl + simdjson) |
| `validation_tests`, `benchmark_tests`, `integration_tests`, `cloud_tests`, `agent_tests`, `agent_env_tests`, `agent_orchestrator_tests` | test executables |

Build only the target you need — a full build is slow (CUDA), and test suites glob their
sources with `CONFIGURE_DEPENDS`, so a *new* test file is picked up on the next build
without a manual CMake re-run.

## Weight-free checks and external parity

For the Q4 draft wave use [q4-test-maintenance](../q4-test-maintenance/SKILL.md)
and [golden-dumps](../golden-dumps/SKILL.md#q4-orchestration-only).
Baseline pair `(a8be937, 658b5e5)`. Keep both opt-ins off after checking.

Use `cmake --preset core-release` then build `validation_tests integration_tests`
in `out/build/core-Release` with `--config Release`. Use `ctest --test-dir
out/build/core-Release -C Release -L '^integration$'` for synthetic cases.
See [the migration plan](../../../docs/testing/golden-migration-plan.md) for
the CPU selection and the distinction between this preset and the app builds.
No model weights, LFS dumps, Python references or Golden checkout are required.

Configure `BLACKWELL_GOLDEN_DIR` only for requested external `golden_tests`.
Legacy B/C consumers require `-DBLACKWELL_LEGACY_PARITY=ON` and a rebuild.
Keep both GLM-4 four-prompt cases on demand only. Avoid unfiltered legacy runs.

## MoE test audit

For offline builds, point FetchContent source overrides at local dependency
trees and set `FETCHCONTENT_FULLY_DISCONNECTED=ON`. In a clean worktree
without a verified local Silero model use `USE_SILERO_VAD=OFF` for the
engine tests. Its explicit CMake download bypasses FetchContent settings.

Before adding coverage, search existing suites for the same invariant. Reuse
`tests/common/engine_test_harness.h` and the external Golden prefix suite.
Parameterize checkpoint root, slice, layers, tokens and cases. Keep dense and
hybrid cases working. No new integration tests by default in core. New unit files in `tests/validation` are for distinct MoE
components such as router, tensor views, dispatch, shared expert or eviction.

1. Exercise deterministic CPU fixtures first. Cover malformed shapes, top-k
   boundaries and ties, duplicate routes across rows, empty experts and tails.
2. Compare CUDA with the independent oracle. Force a one-slot cache, eviction,
   short reads, cancellation and reset. Verify no slot is reused before completion.
3. Use the [slice protocol](../golden-dumps/SKILL.md) for real weights. A missing
   optional fixture can skip. A requested fixture with missing or invalid required
   tensors must fail. Report skips separately from passes. Full-model runs are
   outside the initial gate.
4. Verify dense regressions and the [consumer checks](../engine-extension/SKILL.md).
   Reuse existing test doubles for dry runs, OOM and offload errors.

## Running tests

Test presets run from the repo root and map 1:1 onto the ctest labels:

```bat
ctest --preset validation            :: fast kernel-correctness vs CPU references
ctest --preset benchmark             :: stress shapes + CUDA-event performance
ctest --preset integration           :: synthetic by default, legacy checks opt in
ctest --preset cloud                 :: remote-leg SSE/HTTP (needs BUILD_CLOUD_CLIENT=ON)
ctest --preset agent                 :: tree-sitter agent core
ctest --preset agent-env             :: sandbox OS layer
ctest --preset agent-orchestrator    :: ReAct loop (MockLLM)
```

(`ctest -L <label>` from `out/build/x64-Debug` still works; the presets add exact-label
anchoring — plain `-L agent` regex-matches all three agent suites.)

**Every label also has a `-release` preset** (`ctest --preset validation-release`,
`integration-release`, ...) running `out/build/x64-Release` / `Release`. Use those for
**anything timed**: the Debug CUDA build compiles kernels with `-G -Od`, so a
tokens-per-second or milliseconds figure taken from it measures the build flags, not the
engine (measured: the GLM-4 chat regression reports 1.45 tok/s in Debug against a
multiple of that in Release, same code, same offload split). Correctness metrics barely
move — Release's `--use_fast_math` costs ~1e-5 of logits cosine on the GLM-4 parity
suite — so Debug remains fine for pass/fail work. The bare presets stay pinned to
x64-Debug so existing workflows do not silently change build under anyone; there is no
Release counterpart of `build_target.bat`, so build with
`cmake --build --preset x64-release --target <t>` from a vcvars shell.

Sharp edges:
- **Build the test target first** — ctest does not build, and `gtest_discover_tests`
  registers tests at build time.
- **`cloud` needs libcurl + simdjson**, and `BUILD_CLOUD_CLIENT` now defaults **ON**, so
  a machine without them fails at CONFIGURE time (`find_package(CURL REQUIRED)`) rather
  than merely lacking `cloud_tests`. Either install them with vcpkg or configure with
  `-DBUILD_CLOUD_CLIENT=OFF` — see `cmake/CloudDeps.cmake` for the install line and why
  `-DCMAKE_PREFIX_PATH=<vcpkg>/installed/x64-windows` is preferred over the toolchain
  file on an existing build tree. No GPU and no network egress: the suite targets the
  loopback discard port and never contacts a billed endpoint.
- **Legacy integration tests can skip** when the local checkpoint / golden dumps are absent
  — a green integration run on a machine without models proves nothing. Check the output
  for skip messages. Regenerating dumps: skill `golden-dumps`.
- GPU suites (`validation`, `benchmark`, `integration`) need the Blackwell GPU free;
  close the overlay/playground first (the engine holds multi-GB VRAM unless hibernated).
- Test executables get the DirectStorage DLLs copied next to themselves via
  `blackwell_copy_dstorage_dlls()` — if a test exe fails to start with a missing-DLL
  error, rebuild the target rather than copying DLLs by hand.
- Run a single test directly for fast iteration:
  `out\build\x64-Debug\tests\validation_tests.exe --gtest_filter=Foo.*`

<migration_context>
Roadmap #7 landed 2026-07: `CMakePresets.json` (configure `x64-debug`/`x64-release`,
matching build presets, per-label test presets) replaced the IDE-generated-cache-only
workflow; the presets were verified to adopt the pre-existing `out/build/x64-Debug` tree
without a cache wipe. `build_target.bat` remains ONLY as the environment wrapper for
non-vcvars shells — the vcvars64/INCLUDE injection is still required because nvcc/cl
discovery is environmental, not cache-persisted. If a future CMake/toolchain change makes
the injection unnecessary (verify: bare `cmake --build --preset x64-debug` from a plain
shell), delete `build_target.bat` and the wrapper mentions here and in CLAUDE.md's
Quickstart.
</migration_context>

## Hybrid verification builds

Use separate core-release directories, out/build/core-Release with drafts OFF
and empty BLACKWELL_GOLDEN_DIR, and out/build/q4-verify with drafts ON and
the isolated Golden worktree. Only the latter builds golden_tests. Use
Release, VCToolsVersion 14.43.34808 and CUDA 13.2. The CPU SIMD files
use runtime dispatch and precise FP. Do not set global /arch:AVX512.
See [hybrid verification](../../../docs/hybrid_verification.md).

## Local chat on develop

Follow [the chat guide](../../../docs/CHAT.md) for the existing
`blackwell_llm` target. Use [the develop build procedure](../../../docs/handoffs/develop-verification.md)
with separate `out/default` and `out/draft` trees. Explicitly build
`blackwell_llm` in both configurations and run `--help`. Exercise the parser
and rejection paths with synthetic inputs in Engine. Keep the public
creation and dense `--serve` guards in both builds. Q4 chat uses the C++
objects in the draft build. Do not export it from the DLL. Select Golden
explicitly for real-checkpoint tests and capture the executable path,
revision, options, effective settings and actual generated tokens.
