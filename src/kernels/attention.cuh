#pragma once
#include <cstddef>

// Single-token decode attention (online softmax over LOCAL positions 0..pos of
// the zone that starts at kv_base).
//
// ZONE OFFSET (ping-pong dual-slot MVP)
//   kv_base shifts every cache read by a fixed number of TOKEN columns, so one
//   physical slab can host several mutually invisible sequences: the kernel only
//   ever reads columns [kv_base, kv_base + pos], and `pos` stays the sequence's
//   own LOCAL position (which is also what RoPE rotated by). This IS the
//   attention mask for the dual-slot layout — slot A cannot address slot B's
//   columns at all, rather than being masked out of them. kv_base == 0 (the
//   default) is byte-for-byte the original single-sequence kernel.
//
// HARD LAUNCH CONTRACT (violations are NOT diagnosed at runtime):
//   * head_dim <= 128 (the fixed block size). Each thread owns one channel
//     of the head; channels >= blockDim.x would be SILENTLY DROPPED from
//     both the Q*K dot product and the output vector.
//   * q_heads % kv_heads == 0 (GQA ratio is derived as gridDim.x / kv_heads).
//   * K_cache / V_cache layout: float[kv_heads][max_seq_len][head_dim].
//   * kv_base + pos < max_seq_len (the caller owns the zone bound; a violation
//     reads another zone's columns or runs off the slab).
void launch_attention_decoding_kernel(
    const float* d_Q,
    const float* d_K_cache,
    const float* d_V_cache,
    float* d_O,
    int pos,
    size_t q_heads,
    size_t kv_heads,
    size_t head_dim,
    size_t max_seq_len,
    int kv_base = 0);