# CPU routed expert acceptance matrix

Frozen before implementation from Engine 62ed0f7 / Golden 5c473a4,
model 00b1f612ea8c24739c2fc38d010d92ce54349e22.
Extends [Q4 validation](testing/qwen4-test-matrix.md). The suite owner maintains
both validation hosts and registration. The architect reviews interfaces, fixtures,
and production changes. Golden owns all checkpoint access, independent references,
timings, mixed-device captures and performance evidence. A requirement here is
a test plan until a run with the relevant revisions proves it.

## Numerical gates

* Require exact low-even/high-odd E2M1 and positive E4M3FN scale decoding.
  Compare quantizer scale bytes, packed codes and restored FP32 values (including
  signed zero) exactly on identical quantizer inputs. Weight reconstruction uses
  FP32(code * FP32(local * weight_scale_2)). The activation input scale occurs
  only in quantization and restoration.
* Compare every finite gate, up, SwiGLU product, down, weighted result and
  routed row independently. Compute errors in FP64. For every nonzero
  reference require **both** relative L2 < 1e-5 and maximum absolute error
  < 2e-5 times the reference absolute peak + 1e-6. Require numeric zeros for
  all-zero reference rows. Any nonfinite input or result invalidates a run.
  Preserve exact route IDs, original rank scores and ascending expert-ID joins.
  Repeat the same mode with perturbed worker completion order and require
  byte-identical output. Different reduction modes have the above numerical gates.
* Golden uses check_q4.py decode, check_q4_stage.py quantize and expert_chain
  (independent ml_dtypes, FP64 dots rounded to FP32), then the q4_decoder.py
  portable FP32 join. Report the first discrepancy and worst errors. If an
  accumulation or exp difference crosses a down quantization boundary, replay
  quantization with identical product inputs and compare codes to localize.
  Keep uninterrupted and captured-input results separate. A failed uninterrupted
  row still fails. Ordered GPU replay is a separate diagnostic.
* Use genuine split-shard layer 33 expert 48 and at least one other layer
  and expert. Include zero, signed sparse, dense and decoder-derived activations
  where available. Exercise a mixed CPU and GPU join with distinct scores.
  Report activation transfers outside expert execution and overlap windows.

## Synthetic regression ownership

Extend existing validation sources under BLACKWELL_Q4_DRAFTS. Keep shared
cache regressions active with drafts off. Use existing GTest discovery.
Use small in-memory inputs with no model, external dump or benchmark dependency.

| Host | Required observations |
|---|---|
| test_moe_ffn / Q4Cpu | Scalar, automatic and supported explicit SIMD against independent values. All 16 codes, multiple blocks, E4M3FN minimum, normal, maximum and invalid bytes. Odd output rows and valid K multiples of 16, reject partial groups and bad extents. Offset naturally aligned inputs, sentinel outputs. ISA probes must reject unsupported combinations without executing unsupported instructions. |
| test_moe_ffn / Q4Cpu | Reuse activation midpoint fixture, signs and negative zero, saturation, zero group, tiny quotient, invalid scales and nonfinite inputs. Verify distinct gate/up input scales, activation ordering, down requantization and projection, router score multiplication and deterministic joins. |
| test_moe_ffn / Q4Cpu | Worker initialization and drain, repeated concurrent jobs, bounded ownership, exception and cancellation visibility, successful retry. Avoid elapsed-time assertions or sleep-based synchronization. |
| test_moe_storage / Q4Cuda | Use existing one-slot synthetic bank. Refuse host access to a device record and conflicting migration during a host lease. Preserve independent access and exclusive counts. Check release, reset or cancellation and retry, including failure cleanup and unchanged backing bytes. |
| Golden | Verify individual projections and complete experts by the gates above. Include repeated concurrent outputs and heterogeneous ordered reduction. Keep unsupported, failed and unmeasured checks visible. |

Use separate isolated draft and default builds. Record case discovery, filters,
counts, skips, failures and toolchain. Follow the [regression selection](../.claude/skills/q4-test-maintenance/SKILL.md).
Run focused host memory and race sanitizers if supported by the toolchain.
Distinguish unavailable instrumentation from a clean run. Missing, skipped
or empty requested selections cannot qualify for GO.
