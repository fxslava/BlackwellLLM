# Golden migration and cleanup plan

Inventory baseline `codex/qwen-moe` at `88f1291`. The external root is `D:\Projects\BlackwellLLM-Golden` (G below). Wave A is the Qwen3.6 pilot. Waves B and C are planned. Original ignored dumps, legacy generators and tracked LFS assets stay in place until their individual verification gates pass. No history rewrite.

## Running without model weights

The `core-release` preset disables Silero's explicit model download, optional speech and GUI dependencies, legacy parity and Golden. It still needs MSVC, CUDA and build dependencies. For offline use supply local `FETCHCONTENT_SOURCE_DIR_*` overrides for the dependency sources and enable `FETCHCONTENT_FULLY_DISCONNECTED`. Ordinary app presets can still enable Silero.

```powershell
$env:VCToolsVersion = '14.43.34808'
cmake --preset core-release
cmake --build out/build/core-Release --config Release --target validation_tests integration_tests --parallel 4
$v = 'out/build/core-Release/tests/Release/validation_tests.exe'
& $v '--gtest_filter=MoeStorageCpu.*:MoeFfnCpu.*:Base64Decode.*:TiktokenRankFile.*:TiktokenBpe.*'
ctest --test-dir out/build/core-Release -C Release -N -L '^integration$'
```

The CPU selection needs no GPU execution. With a free GPU run `$v` and `ctest --test-dir out/build/core-Release -C Release -L '^integration$' --output-on-failure` serially. The default integration target has 13 synthetic cases. No Python, LFS checkout, model directory or sibling checkout is needed to run them. Build the other enabled validation targets before a blanket `ctest -L validation`.

For the extracted cases set `-DBLACKWELL_GOLDEN_DIR=D:/Projects/BlackwellLLM-Golden` at configure time and build `golden_tests`. Use G's `README.md` and `scripts/check_prefix.py` to check provenance and require two passes per depth. Legacy cases require `-DBLACKWELL_LEGACY_PARITY=ON` and a rebuild. The two four-prompt GLM cases are excluded from CTest discovery. Only run a direct legacy executable with an explicit case filter. Some legacy readers default to other worktrees or model drives. Set all relevant paths explicitly before any requested run.

## Inventory by source and destination

Paths in the first table are relative to `tests/integration/` on both sides. A target filename means `G/tests/integration/<filename>`. The target column names the planned file for each family. Every case in the source is covered unless the row names a subset. Common dependencies are GTest, the core object library, CUDA and `tests/common/engine_test_harness.h` where used. Environment keys below omit the `BLACKWELL_` prefix. A tokenizer needs metadata even when it needs no tensor weights.

| Source | Category or cases | Dependencies | Golden target | Wave |
|---|---|---|---|---|
| `test_qwen3_5_hybrid_integration.cpp` | `QwenMoePrefix` router and offloaded decoder at 4/8 | BF16 local slice, `MOE_MODEL`, `MOE_DUMPS_{4,8}`, config and index hashes | `test_qwen36_moe.cpp` | Wave A |
| `test_qwen3_5_hybrid_integration.cpp` | Nine `Qwen35Hybrid` cases, logits, state, branching, prefill | `QWEN35_INDEX`, `QWEN35_DUMPS_DIR`, single and multistep | `test_qwen3_5_hybrid_integration.cpp` | Wave B |
| `test_qwen35_turboquant.cpp` | compressed KV vs plain | Qwen3.5 index, optional reference under `QWEN35_DUMPS_DIR` | `test_qwen35_turboquant.cpp` | Wave B |
| `test_qwen_engine.cpp` | Qwen2.5 AWQ parity | `QWEN_INDEX`, `QWEN_DUMPS_DIR` | `test_qwen_engine.cpp` | Wave B |
| `test_paged_engine.cpp` | batch, fork, rewind and mode contracts | Qwen2.5 `QWEN_INDEX` | `test_paged_engine.cpp` | Wave B |
| `live_tracker_engine_test.cpp` | `LiveTrackerParity` only, three cold vs update cases | `QWEN_INDEX`, paged prefix cache | `live_tracker_engine_test.cpp` | Wave B |
| `live_tracker_engine_test.cpp` | Seven `LiveTrackerTruncation` cases | synthetic page state | — | Keep in repo |
| `test_tokenizer_golden.cpp` | `TokenizerGolden`, Llama/Qwen specials, `QwenHybridChat` | `LLAMA_DIR`, `QWEN_DIR`, `MODELS_DIR`, tokenizer JSON, config, Jinja, HF vectors | `test_tokenizer_golden.cpp` | Wave B |
| `test_llama_engine.cpp` | FP8 full-pass tensors | `LLAMA_INDEX`, `DUMPS_DIR`, scaled-mm capture | `test_llama_engine.cpp` | Wave B |
| `test_llama8b_fp8_integration.cpp` | injected embeddings, prefill logits | `LLAMA_INDEX`, `DUMPS_DIR`, FP8 | `test_llama8b_fp8_integration.cpp` | Wave B |
| `test_llama8b_awq_load.cpp` | load and forward | Llama 3.1 8B `AWQ_INDEX` | `test_llama8b_awq_load.cpp` | Wave B |
| `test_kv_evict_logit_equivalence.cpp` | three eviction and context checks | `AWQ_INDEX`, tokenizer, `audio_test_wav.hpp` path helper | `test_kv_evict_logit_equivalence.cpp` | Wave B |
| `test_glm4_engine.cpp` | GLM-4 logits | `GLM4_INDEX`, `GLM4_DUMPS_DIR`, `GLM4_GPU_LAYERS` | `test_glm4_engine.cpp` | Wave B |
| `test_glm4_chat_regression.cpp` | tokenizer factory and four prompts (manual) | `GLM4_INDEX`, `GLM4_CHAT_DIR`/jobs.tsv, HF tokenizer, GPU split | `test_glm4_chat_regression.cpp` | Wave B |
| `test_glm4_native_chat.cpp` | native four prompts (manual) | `GLM4_INDEX`, tokenizer.model, `GLM4_GPU_LAYERS` | `test_glm4_native_chat.cpp` | Wave B |
| `test_session_isolation.cpp` | session state isolation | `AWQ_INDEX`, speech stack, bridge | `test_session_isolation.cpp` | Wave C |
| `test_streaming_ttft_profiler.cpp` | streaming timing | speech stack, `AUDIO_HEAD`, `AWQ_INDEX`, `ULTRAVOX_DUMPS`, WAV | `test_streaming_ttft_profiler.cpp` | Wave C |
| `test_audio_overlap_reconciliation.cpp` | divergence and cap | `AUDIO_HEAD`, Ultravox log-mel | `test_audio_overlap_reconciliation.cpp` | Wave C |
| `test_audio_pingpong_pipeline.cpp` | `RealPipelineParity` | `ULTRAVOX_CKPT`, `ULTRAVOX_DUMPS`, encoder and projector | `test_audio_pingpong_pipeline.cpp` | Wave C |
| `test_audio_pingpong_pipeline.cpp` | `PingPongOverlapNoRaces` | synthetic CUDA events | — | Keep in repo |
| `test_whisper_encoder_buckets.cpp` | bucket selection and sliding window | synthetic random weights | — | Keep in repo |
| `test_whisper_encoder_full_pass.cpp` | encoder hidden states | `ULTRAVOX_CKPT`, `ULTRAVOX_DUMPS` | `test_whisper_encoder_full_pass.cpp` | Wave C |
| `test_ultravox8b_full_pipeline.cpp` | injected audio to FP8 Llama | `LLAMA_INDEX`, `DUMPS_DIR`, audio kernels | `test_ultravox8b_full_pipeline.cpp` | Wave C |
| `test_ultravox_model_integration.cpp` | projector/injector and pending Llama seam | `ULTRAVOX_DUMPS`, `LLAMA32_1B_DIR`, seam still unconditionally skips | `test_ultravox_model_integration.cpp` | Wave C |

### Other suites, generators and manual probes

Below, `same path` means relative to G. Preserve standalone mains outside the integration glob. Keep the existing shared C++ utilities in core while both consumers depend on them.

| Source relative to core | Category and dependencies | Target relative to G | Wave |
|---|---|---|---|
| `scripts/generate_qwen35_dumps.py` sparse portion | independent PyTorch CPU oracle, Transformers, safetensors, NumPy | `scripts/generate_qwen36_moe.py` | Wave A |
| `dumps/qwen36_moe_{4,8}/` | 38 and 74 files, 7,145,293 and 14,289,921 bytes, including manifests | same path, byte-verified copies | Wave A |
| `tests/validation/test_tiktoken_tokenizer.cpp` | nine `Glm4Tokenizer` cases need `GLM4_DIR`, ranks, configs and HF vectors | `tests/integration/test_glm4_tokenizer.cpp` | Wave B |
| same source | Base64, rank-file and BPE fixtures | — | Keep in repo |
| `tests/integration/generate_tokenizer_goldens.py` | Llama and Qwen HF text vectors | `scripts/generate_tokenizer_goldens.py` | Wave B |
| `scripts/generate_qwen35_dumps.py` dense portion, `scripts/generate_qwen35_multistep.py`, `scripts/generate_qwen_dumps.py` | Qwen3.5 int4, recurrent windows and Qwen2.5 AWQ | same paths | Wave B |
| `scripts/generate_golden_dumps.py`, `scripts/dump_llama8b_fp8.py` | torch FP8 scaled-MM and injected embeddings | same paths, `dumps/llama/` | Wave B |
| `scripts/generate_glm4_dumps.py`, `scripts/glm4_chat_regression.py` | HF-native GLM reference and manual jobs | same paths, `dumps/glm4_chat/` | Wave B |
| `scripts/{cli_chat,run_bos_generation,inspect_module,decode_tokens}.py` | manual HF reference probes and tokenizer utilities | `scripts/probes/` with same filenames | Wave B |
| `tests/integration/golden_dumps/{glm4_9b,qwen2.5_awq,qwen3.5_hybrid}/` | 44 / 312 / 33 files, 1,387,328 / 7,805,252 / 123,464,553 bytes | `dumps/<family>/` | Wave B |
| `tests/kernel_unit_tests_main.cpp`, `tests/test_prompt_injector.cpp`, `tests/test_ultravox_projector.cpp` | standalone audio, `tests/audio_test_utils.h`, LFS tensors | same paths | Wave C |
| `tests/vad/silero_vad_test.cpp` | `SileroVad` except missing-model case, `SileroRealSpeech`, ORT, Silero ONNX, WAV | same path | Wave C |
| `tests/vad/aec_barge_in_test.cpp` | AEC, ORT, Silero and `audio_test_wav.hpp` WAV | same path | Wave C |
| `tests/vad/speech_segmenter_test.cpp`, `SileroVad.MissingModelThrows` | synthetic segmentation, intentional bad path, currently ORT target gated | — | Keep in repo |
| `scripts/generate_ultravox_audio_dumps.py`, `scripts/dump_ultravox8b_pipeline.py` | PyTorch audio stack, waveform, Llama backbone | same paths | Wave C |
| `tests/integration/golden_dumps/ultravox/` | 53 files, 481,509,291 bytes including WAV and tensors | `dumps/ultravox/` | Wave C |
| `audio_sandbox/src/parity_check.cpp`, `audio_sandbox/scripts/export_whisper_dsp.py` | standalone DSP comparison, WAV, mel filters, expected log-mel | `tests/audio/parity_check.cpp`, `scripts/export_whisper_dsp.py` | Wave C |
| `scripts/test_f5_tts_cuda.py`, `scripts/export_f5_tts_onnx.py` verification portion, `scripts/make_f5_reference.py` | F5 CUDA/ORT, checkpoint, vocoder, vocab, reference speech | `scripts/f5/` with same filenames | Wave C |
| `tests/{standalone,benchmarks,bridge,tts,agent*,cloud}/`, remaining `tests/validation/` | synthetic or mock data, in-memory CPU/CUDA references | — | Keep in repo |
| `audio_sandbox/translator/{main,offline_retranslate}.cpp`, `audio_sandbox/voice_assistant/{cli_options,full_stack_test}.cpp` | app modes, optional audio comparison, WAV replay and manual self-checks | —, redirect fixtures in C | Keep in repo |
| `src/apps/benchmark.cpp`, `benchmarks/run_longbench_harness.py`, `research/{capture_activations,eval_*,pack_e8w5,run_full_engine_eval}.py`, `scripts/e8w5_convert.py` | explicitly invoked model evaluation, calibration, conversion and verification outside CTest | — | Keep in repo |
| `research/e8_lattice_engine.py`, `scripts/turboquant_design_codebook.py` | synthetic checks and generated codebook verification | — | Keep in repo |

## Gates and safe cleanup checklist

- [x] Inventory tracked sources and ignored output separately. The four legacy directories have 442 tracked files. Counts and byte totals above describe this checkout, not LFS pointer sizes or Git history.
- [x] Copy only D/E local dumps. Compare every file byte-for-byte, inspect both manifests, compile the migrated cases and confirm discovery. Keep rollback copies under the ignored core `dumps/` directory.
- [ ] Before retiring any source fixture, rerun the selected external cases against an approved checkpoint, compare IDs, outputs, state and skip counts, and record versions and hashes. The stricter per-row and effective-slot checks need a fresh D/E run. Missing data or a skipped case cannot qualify a migration.
- [ ] In B, migrate one text family at a time with its generator, test, metadata and data path. In C, wire audio and speech targets separately and verify shared WAV, VAD and app consumers. Switch callers first. Keep native GLM chat on demand throughout.
- [ ] Keep `out/stage4-initial.log` as the rounding-failure trace, final `stage4.log`, `stage8.log`, `wave2-*.log`, `wave4-*.log` and the current build trees. Review superseded build, CPU and prebuild logs and `scripts/__pycache__/` for local removal only after retaining evidence. No scratch scripts or tracked temporary dumps identified outside the catalog.
- [ ] Preserve `benchmarks/results/{e8w5_baseline,tq_smoke_fp32,tq_smoke_k4v2}/engine.log` and adjacent predictions. They support published benchmark notes. Keep `ULTRAVOX_AUDIO_PLAN.md` while `src/audio/kernels/README.md` references it. Treat the 126 MB figure in `CLAUDE.md` as historical. The Wave 2 reproduction commands predate Wave A.
- [ ] Review narrow ignore rules for local logs, scratch, checkpoint spills and benchmark output. Do not blanket-ignore tracked evidence. Before any tracked deletion, show the proposed paths and their replacements, check Git/LFS status, confirm ownership and approval, and verify a clean model-free build plus the affected external case. No tracked cleanup deletions in this wave.
