"""The local Qwen3.6 BF16 slice mode writes CPU FP32 references to
``dumps/qwen36_moe_{4,8}``. It runs a causal prefill and forced next input.
Each layer emits [N,H] router input, gated shared output, weighted routed
output and hidden state, [N,E] logits, [N,K] scores and expert IDs, plus
post-decode [Hv,Dk,Dv] recurrent and [channels,width-1] convolution state or
[N,Hkv,Dh] K/V. Token and expert IDs are little-endian int32. The prefix
does not include a language-model head or produce vocabulary logits.

"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

def _to_f32_bin(t: torch.Tensor, path: str) -> tuple:
    """Save a tensor as raw little-endian FP32 (no header). Returns its shape."""
    arr = t.detach().to(torch.float32).cpu().contiguous().numpy()
    # numpy is native-endian; on x86/ARM that is little-endian, matching the
    # C++ std::ifstream reader. Be explicit anyway for portability.
    arr.astype("<f4", copy=False).tofile(path)
    return tuple(arr.shape)


class _SliceReader:
    """Resolve indexed tensors on first use. Never scan for or fetch missing files."""

    def __init__(self, root, index, stack):
        self.root = root
        self.index = index
        self.stack = stack
        self.shards = {}

    def view(self, name, shape):
        from safetensors import safe_open

        filename = self.index[name]
        path = (self.root / filename).resolve()
        if path.parent != self.root or path.name != filename or path.suffix != ".safetensors":
            raise ValueError(f"{name}: invalid local shard {filename!r}")
        if filename not in self.shards:
            # safe_open validates offsets against the file length before exposing slices.
            self.shards[filename] = self.stack.enter_context(
                safe_open(path, framework="pt", device="cpu"))
        view = self.shards[filename].get_slice(name)
        if view.get_dtype() != "BF16" or tuple(view.get_shape()) != tuple(shape):
            raise ValueError(f"{name}: expected BF16 {tuple(shape)}, "
                             f"got {view.get_dtype()} {view.get_shape()}")
        return view


class _SelectedExperts(torch.nn.Module):
    """Only materialize the BF16 matrix pair for the expert being evaluated."""

    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up = gate_up
        self.down = down

    def forward(self, x, ids, scores):
        from torch.nn import functional as F

        result = torch.zeros_like(x)
        for expert in ids.unique().tolist():
            rows, rank = torch.where(ids == expert)
            gate, up = F.linear(x[rows], self.gate_up[expert].float()).chunk(2, dim=-1)
            output = F.linear(F.silu(gate) * up, self.down[expert].float())
            result.index_add_(0, rows, output * scores[rows, rank, None])
        return result


def _slice_layer(reader, cfg, i):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

    # Construct only shape descriptors. Validate even the unselected expert
    # bank shapes without ever loading a complete bank into FP32.
    with torch.device("meta"):
        layer = Qwen3_5MoeDecoderLayer(cfg, i)
    prefix = f"model.language_model.layers.{i}."
    views = {k: reader.view(prefix + k, v.shape) for k, v in layer.state_dict().items()}
    layer.mlp.experts = _SelectedExperts(views.pop("mlp.experts.gate_up_proj"),
                                         views.pop("mlp.experts.down_proj"))
    layer.load_state_dict({k: v[:].float() for k, v in views.items()}, assign=True)
    return layer.eval()


def _run_slice_layer(layer, x, rotary, cache, i, prefill):
    """Run the installed HF decoder with telemetry at the actual routing boundaries."""
    data = {}

    def capture_gate(_module, inputs, outputs):
        data["input"] = inputs[0]
        data["logits"], data["scores"], data["ids"] = outputs

    layer.mlp.gate.register_forward_hook(capture_gate)
    layer.mlp.experts.register_forward_hook(
        lambda _m, _in, out: data.update(routed=out))
    # Capture both branches directly. Subtracting the routed result from
    # the summed FFN would lose bits when the shared contribution is small.
    layer.mlp.shared_expert.register_forward_hook(
        lambda _m, _in, out: data.update(shared=out))
    layer.mlp.shared_expert_gate.register_forward_hook(
        lambda _m, _in, out: data.update(shared_gate=out))

    rows = {}
    linear = layer.layer_type == "linear_attention"
    for start, end in ((0, prefill), (prefill, len(x))):
        data.clear()
        chunk = x[None, start:end]
        pos = torch.arange(start, end)[None, :]
        mask = None
        if not linear and start == 0:
            mask = torch.full((end, end), -torch.inf).triu(1)[None, None]
        data["hidden"] = layer(chunk, position_embeddings=rotary(chunk, pos),
                               attention_mask=mask, past_key_values=cache)[0]
        data["shared"] = data["shared"] * data.pop("shared_gate").sigmoid()
        for key, value in data.items():
            rows.setdefault(key, []).append(value)

    tensors = {key: torch.cat(parts) for key, parts in rows.items()}
    state = cache.layers[i]
    if linear:
        tensors["ssm"] = state.recurrent_states[0]
        # HF holds the full convolution window. Engine keeps only its history.
        tensors["conv"] = state.conv_states[0, :, 1:]
    else:
        tensors["k"] = state.keys[0].transpose(0, 1)
        tensors["v"] = state.values[0].transpose(0, 1)
    return tensors


@torch.inference_mode()
def generate_moe_slice(root, out, depth, tokens):
    import transformers
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

    root, out = Path(root).resolve(), Path(out).resolve()
    if out == root or root in out.parents:
        raise ValueError("Reference output must be outside the model directory")
    config = (root / "config.json").read_bytes()
    index = (root / "model.safetensors.index.json").read_bytes()
    tc = json.loads(config)["text_config"]
    if tc["model_type"] != "qwen3_5_moe_text" or tc["hidden_act"] != "silu":
        raise ValueError("Expected Qwen3.5-family sparse text decoder with SiLU experts")
    if not 1 <= depth <= len(tc["layer_types"]):
        raise ValueError("Requested prefix exceeds the model's layer schedule")
    cfg = hf.Qwen3_5MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    if not 2 <= len(tokens) <= 128 or not all(0 <= t < cfg.vocab_size for t in tokens):
        raise ValueError("Expected 2 to 128 valid token IDs including the forced last input")
    cache = transformers.DynamicCache(config=cfg)
    rotary = hf.Qwen3_5MoeTextRotaryEmbedding(cfg)
    provenance = root / ".cache/huggingface/download/model.safetensors.index.json.metadata"
    meta = {
        "model_dir": str(root), "layers": depth, "layer_types": cfg.layer_types[:depth],
        "token_ids": tokens, "prefill_tokens": len(tokens) - 1,
        "hidden": cfg.hidden_size, "top_k": cfg.num_experts_per_tok,
        "num_experts": cfg.num_experts, "weights": "BF16", "compute": "CPU FP32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "index_sha256": hashlib.sha256(index).hexdigest(),
        "revision": provenance.read_text().splitlines()[0] if provenance.is_file() else None,
    }

    out.mkdir(parents=True, exist_ok=True)
    # The harness treats meta.json as the completion marker. Leave an
    # interrupted regeneration visibly incomplete even if old files remain.
    manifest = out / "meta.json"
    manifest.unlink(missing_ok=True)
    with ExitStack() as stack:
        reader = _SliceReader(root, json.loads(index)["weight_map"], stack)
        embed = reader.view("model.language_model.embed_tokens.weight",
                            (cfg.vocab_size, cfg.hidden_size))
        x = torch.stack([embed[t].float() for t in tokens])
        np.asarray(tokens, dtype="<i4").tofile(out / "tokens.bin")
        for i in range(depth):
            tensors = _run_slice_layer(_slice_layer(reader, cfg, i), x, rotary, cache, i,
                                       meta["prefill_tokens"])
            for name, value in tensors.items():
                filename = out / f"layer_{i}_{name}.bin"
                if name == "ids":
                    value.numpy().astype("<i4").tofile(filename)
                else:
                    if not torch.isfinite(value).all():
                        raise ValueError(f"Nonfinite values in {filename}")
                    _to_f32_bin(value, filename)
            x = tensors["hidden"]
            print(f"[slice] layer {i}: {cfg.layer_types[i]}, "
                  f"{tensors['ids'].unique().numel()} distinct experts")
        meta["shards"] = sorted(reader.shards)
    manifest.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] decoder prefix references written to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--moe-layers", type=int, choices=(4, 8), required=True,
                    help="Local-only Qwen3.6 BF16 decoder prefix on CPU")
    ap.add_argument("--moe-tokens", nargs="+", type=int,
                    help="Prefix token IDs followed by a forced next input")
    args = ap.parse_args()
    torch.manual_seed(0)
    dumps = Path(__file__).resolve().parents[1] / "dumps"
    root = args.model_dir or os.environ.get("BLACKWELL_MOE_MODEL")
    if not root:
        parent = os.environ.get("BLACKWELL_MODELS_DIR")
        if not parent:
            ap.error("select an offline checkpoint with --model-dir or BLACKWELL_MOE_MODEL")
        root = Path(parent) / "Qwen3.6-35B-A3B"
    out = Path(args.out_dir or dumps / f"qwen36_moe_{args.moe_layers}").resolve()
    if dumps.resolve() not in out.parents:
        ap.error("choose an output directory under Golden/dumps")
    generate_moe_slice(root, out, args.moe_layers, args.moe_tokens or [9707, 11, 1879, 0])


if __name__ == "__main__":
    main()
