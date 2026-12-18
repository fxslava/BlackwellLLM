# Qwen4-35B-A3B-NVFP4 adapter review

## NVFP4 range gate

Verified pair `(132c249, c03c154)` in MoE and Golden. See the external Golden README for exact offline commands, hashes and negative controls. This update supersedes the earlier metadata-only finding for the decoder expert layout. Public generation and model loading stay disabled.

All four pinned safetensors headers (16,754,840 bytes including length words) match the index. The offline checker verified membership, shapes, byte counts, natural alignment and non-overlap over 124,267 tensors, including all 122,880 expert fields. It checked the full table of offsets against the HTTP object lengths. The payload sample covers one complete decoder expert from each expert-bearing shard. No full shard was fetched.

| Projection | Packed U8 [N,K/2] | E4M3FN [N,K/16] | Scalars |
|---|---|---|---|
| gate, up | [512,1024] | [512,128] | F32 input_scale and weight_scale_2, both rank zero |
| down | [2048,256] | [2048,32] | same |

The [ModelOpt implementation](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py) establishes E2M1 order and scale direction. Headers alone cannot specify those semantics. Even K uses the low nibble. Reconstruct weights in FP32 as E2M1 × (E4M3FN scale for the contiguous 16-column group × weight_scale_2). Keep input_scale on the activation side. Pass 1 for already dequantized FP32 input. The [exporter](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/export/unified_export_hf.py) is a format reference. The checkpoint reports producer version 0.0.0, so its exact exporter build is unknown.

- CPU ml_dtypes vs private CUDA GEMM passed 9/9 matrices across (layer, expert) = (0,0), (20,127), (39,255). All 9,437,184 values matched exactly. Reversed pairs, inverted global scales and input scale folded into weights all failed as expected. Tests cover a separate activation multiplier probe. They cannot establish original BF16 error or runtime FP4 activation quantization.
- Raw per-expert bytes are 1,572,864 packed + 196,608 block scales + 24 scalar bytes = 1,769,496. A 16-byte aligned record needs at least 1,769,504 bytes. Packed and scale file offsets are 8 modulo 16 on shards 2 and 4, zero on shard 3. Use byte-safe reads and aligned staging. Do not infer joint contiguity or aligned pointers from a tensor name. Expanded FP32 scale buffers require additional budget.
- The model loader, real activation quantizer, full-bank payload checks, PLE/indexer and hyper-connection parity remain open. No model fit or generation claim. The restored Release cache has drafts off and Golden empty. The default CPU selection passed 29/29.

## Original metadata review

**Status at initial review** Metadata only. Keep generation and prefix loading disabled for this family. Reviewed NVIDIA revision [00b1f612ea8c24739c2fc38d010d92ce54349e22](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) through public JSON metadata and the repository file listing. No tensors, shard headers, tokenizer binaries or remote Python were loaded. Findings apply to this export only.

## Decoder schema

The [configuration](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/config.json) declares `Qwen4MoeForConditionalGeneration`, root `qwen4_moe` and nested `qwen4_moe_text`. There are 40 layers, with three linear and one full attention per cycle. The hidden width is 2,048, the vocabulary has 248,320 entries, the router selects 8 of 256 experts, and shared and routed intermediate widths are both 512. Similar dimensions alone do not establish numerical equivalence.

| Evidence | Implication for the adapter |
|---|---|
| `output_gate_type=sigmoid`, 16 query heads, 2 KV heads, head width 256, partial RoPE 0.25, theta 10,000,000 | `src/core/config.cpp:84â€“96` requires Qwen3.5-family tags, BF16 without quantization and `attn_output_gate`. Keep this rejection. Parse a separate validated schema, including norm offset and gate ordering. |
| `hc_count=4`, low rank 256, attention and MLP hyper-connection injection and mix matrices | A single residual row is insufficient as an assumed state model. Establish mixing, ordering, temporary storage and final collapse from an independent reference. |
| Full-attention indexer budget 2,048, compression ratio 4, extra indexer projections and norms | Specify selection semantics, positions, cache storage, reset and replay. Do not equate the advertised 1,048,576 positions to a supported context. |
| `ple_layer_ids=[2]` but indexed keys start at `model.language_model.layers.1.ple` | Verify the layer numbering convention. Match n-gram order 3, 8 heads per n-gram, base vocabulary 10,000,000, 128 parts, offsets, vocabulary sizes, multipliers, projections and convolution width 4. Specify token history at sequence, prefill and rewind boundaries. |
| Nested `mtp` declares one hybrid full-attention layer. The index has `mtp.fc_embedding`, `mtp.fc_hidden` and fused `mtp.layers.0.mlp.experts` keys | Classify this namespace separately from the 40 decoder layers and vision. Verify whether omission is valid for a text-only reference. No speculative execution in this phase. |

## Storage and memory

The [tensor index](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/model.safetensors.index.json) lists 124,267 keys. The [ModelOpt groups](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/config.json) describe mixed precision. Group 0 covers the 40 decoder expert banks with four-bit floating weights and activations, group size 16. The decoder entries follow this pattern.

```text
model.language_model.layers.<L>.mlp.experts.<E>.<projection>.<field>
projection = gate_proj | up_proj | down_proj
field      = weight | input_scale | weight_scale | weight_scale_2
```

This accounts for 122,880 entries. The two fused MTP projections use a different naming scheme. Group 1 targets the n-gram embedding with eight-bit floating weights and activations. The index contains 128 `ngram_embedding.shard_<N>.weight` keys and a separate `ngram_embedding.weight_scale`. These are tensor names, not a count of physical files.

`src/core/moe_slice.cpp` selects two fused BF16 tensors per layer. `src/core/moe_storage.cpp` calculates fixed expert strides. Neither scheme covers this export. Before any kernel work, verify actual header dtypes, dimensions, packing order, group axis, scale direction, alignment, byte lengths and non-overlap across selected ranges. Derive stage and cache costs from those validated descriptors, including all scales, n-gram lookup traffic, hyper-connection workspace and indexer state. Retain the 9 GiB ceiling and 1,536 MiB free margin. No fit or throughput claim follows from JSON.

## Tokenizer and application boundary

The [root tokenizer](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/tokenizer_config.json) declares `Qwen4Tokenizer`, a custom pretokenization regex, no added BOS and an AutoTokenizer mapping. The [file list](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) shows `tiktoken.model` at root. `src/core/tokenizer/tokenizer_factory.cpp` probes `tokenizer.json` or `tokenizer.model`. The [compatibility directory](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22/tokenizer-compat) instead supplies a tokenizer JSON, BPE files, its own [configuration](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/tokenizer-compat/tokenizer_config.json) and standalone Jinja. Native discovery and text equivalence for that layout are unverified. Do not run remote code or rename files in a checkpoint.

The [generation config](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/blob/00b1f612ea8c24739c2fc38d010d92ce54349e22/generation_config.json) stops at 248046 and 248044. The tokenizer maps those to `<|im_end|>` and `<|endoftext|>`. The text config alone supplies only 248044 as EOS. Verify special-token identity, Unicode/byte splitting, newline handling, history, both thinking cues and both stops against independent text vectors before registering a template.

Next gate in Golden is a metadata fixture plus a trusted reference for the smallest slice crossing PLE and a full-attention indexer. Include split-prefill history and reset. Require independent expert dequantization checks before extending the BF16 path. Public creation must keep refusing unsupported generation before `READY`.
