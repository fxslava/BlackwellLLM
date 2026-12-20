#!/usr/bin/env python3
"""Verify E8 packing and emit converter fixtures for E8CheckpointIntegration.

python scripts/verify_e8_widths.py --output out/e8_width_fixtures
Set BLACKWELL_E8_FIXTURES to that absolute path when running integration_tests.
"""
import argparse
import json
from pathlib import Path
import torch
from e8w5_convert import quantize_tensor, ShardWriter, write_config
from pack_e8w5 import pack_width, unpack_width, pack_planes
from eval_fixed_rate_e8 import _alpha_grid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("out/e8_width_fixtures"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(model_type="llama", hidden_size=1152, intermediate_size=1152,
                  num_hidden_layers=1, num_attention_heads=9, num_key_value_heads=1,
                  vocab_size=128, rms_norm_eps=1e-5)
    (args.output / "config.json").write_text(json.dumps(config))
    torch.manual_seed(1234)
    for bits in (2, 3, 4, 5):
        k = torch.randint(-(1 << (bits-1)), 1 << (bits-1), (10001, 8), device=args.device)
        k[:, 7] = (k[:, 7] & ~1) | (k[:, :7].sum(-1) & 1)
        c = torch.randint(2, (len(k),), device=args.device)
        lo, hi = pack_width(k, c, bits)
        kk, cc = unpack_width(lo, hi, bits)
        assert torch.equal(kk, k) and torch.equal(cc, c)
        assert lo.numel() + (0 if hi is None else hi.numel()) == bits * len(k)
        if bits == 5:
            old_lo, old_hi = pack_planes(k, c)
            assert torch.equal(lo.reshape(-1).view(torch.int32), old_lo.to(torch.int32))
            assert torch.equal(hi, old_hi)
        w = torch.randn(9, 1152, device=args.device)
        packed, stats = quantize_tensor(w, _alpha_grid(16, device=args.device),
                                       [0., 0.25, 0.5, 1.], True, bits)
        # Independent byte-stream reconstruction, without the packer's unpack helpers.
        raw = packed["plane_lo"].view(torch.uint8).reshape(-1).tolist()
        high = packed["plane_hi"].view(torch.uint8).reshape(-1).tolist() if bits == 5 else None
        cb = packed["codebook"].float()
        sc = packed["scales"].float().reshape(-1)
        expected = []
        width = min(bits, 4)
        for block in range(w.numel() // 8):
            word = sum(raw[block*width+j] << (8*j) for j in range(width))
            coset = (word >> (7*width)) & 1
            coords = [(word >> (width*i)) & ((1 << width)-1) for i in range(8)]
            coords[7] = (coords[7] & ~1) | (sum(coords[:7]) & 1)
            if high is not None:
                coords = [u | (((high[block] >> i) & 1) << 4) for i, u in enumerate(coords)]
            expected.extend(float(cb[coset*(1 << bits)+u] * sc[block//16]) for u in coords)
        expected = torch.tensor(expected).reshape(9, 1152)
        assert torch.isfinite(expected).all()
        dst = args.output / str(bits)
        dst.mkdir(exist_ok=True)
        writer = ShardWriter(str(dst), 1024*1024)
        for suffix, tensor in packed.items():
            writer.add("model.layers.0.self_attn.q_proj." + suffix, tensor)
        writer.add("reference", expected)
        writer.write_index()
        write_config(str(args.output), str(dst), bits)
        print(f"b={bits}: 10001 block round-trips; fixture W-SQNR {stats['wsqnr_db']:.3f} dB")


if __name__ == "__main__":
    main()
