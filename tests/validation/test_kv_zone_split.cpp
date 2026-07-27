// Hardcoded dual-zone KV split (ping-pong MVP) — kernel-level parity.
//
// The engine's Continuous FP32 cache is statically halved so two sequences can
// live in one slab: slot s addresses physical column (s * slot_stride + pos).
// That physical separation IS the attention mask — there is no masking kernel —
// so these tests prove the two properties the design rests on:
//
//   PARITY    a sequence decoded in zone 1 produces the SAME result it would in
//             zone 0 (the offset shifts columns without perturbing the math, and
//             RoPE keeps rotating by the LOCAL position);
//   ISOLATION the neighbouring zone's contents cannot influence that result, no
//             matter what is written there.
//
// Both run at the shipping Llama-3.1-8B head geometry (32 q / 8 kv / 128).
#include <gtest/gtest.h>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/cpu_reference.h"
#include "kernels/attention.cuh"
#include "kernels/rope.cuh"

namespace {

class KvZoneSplit : public test_utils::CudaTest {};

constexpr size_t kQHeads  = 32;
constexpr size_t kKvHeads = 8;
constexpr size_t kHeadDim = 128;
constexpr int    kZone    = 96;              // slot_stride: columns one slot owns
constexpr size_t kSlab    = 2 * kZone;       // the whole physical slab (both slots)

// Scatter a single-zone cache [kv_heads, kZone, head_dim] into slot `slot` of a
// dual-zone slab [kv_heads, kSlab, head_dim]. Per head, because the head stride
// differs between the two layouts — which is exactly the indexing the kernel's
// (kvh * max_seq_len + kv_base + t) has to get right.
void scatter_into_zone(const std::vector<float>& zone_src, int slot,
                       std::vector<float>& slab_dst) {
    for (size_t h = 0; h < kKvHeads; ++h) {
        const float* src = zone_src.data() + h * kZone * kHeadDim;
        float* dst = slab_dst.data() + (h * kSlab + static_cast<size_t>(slot) * kZone) * kHeadDim;
        std::copy(src, src + static_cast<size_t>(kZone) * kHeadDim, dst);
    }
}

std::vector<float> run_decode(const std::vector<float>& h_Q,
                              const std::vector<float>& h_K,
                              const std::vector<float>& h_V,
                              int pos, size_t max_seq_len, int kv_base) {
    CudaVector<float> d_Q(h_Q.size()); d_Q.upload(h_Q);
    CudaVector<float> d_K(h_K.size()); d_K.upload(h_K);
    CudaVector<float> d_V(h_V.size()); d_V.upload(h_V);
    CudaVector<float> d_O(kQHeads * kHeadDim);
    test_utils::poison(d_O);

    launch_attention_decoding_kernel(d_Q, d_K, d_V, d_O, pos, kQHeads, kKvHeads,
                                     kHeadDim, max_seq_len, kv_base);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_O(kQHeads * kHeadDim);
    d_O.download(h_O);
    return h_O;
}

}  // namespace

// A sequence living in slot 1 must decode exactly as it would in slot 0: same
// content, same local pos, shifted columns. Compared against the CPU reference
// over the un-shifted single-zone cache, so this pins the absolute math too, not
// just self-consistency between two kernel launches.
TEST_F(KvZoneSplit, SlotOneMatchesTheUnshiftedReference) {
    constexpr int kPos = 61;   // local position inside the zone

    const std::vector<float> h_Q =
        test_utils::random_uniform(kQHeads * kHeadDim, 401, -0.3f, 0.3f);
    const std::vector<float> zone_K =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 402, -0.2f, 0.2f);
    const std::vector<float> zone_V =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 403, -0.2f, 0.2f);

    // Reference: the same sequence in a slab that holds ONLY it (base 0).
    std::vector<float> h_ref(kQHeads * kHeadDim, 0.0f);
    cpu_attention_decoding(h_Q.data(), zone_K.data(), zone_V.data(), h_ref.data(),
                           kPos, kQHeads, kKvHeads, kHeadDim, kZone);

    // Dual slab: slot 1 holds that sequence, slot 0 holds unrelated content.
    std::vector<float> slab_K =
        test_utils::random_uniform(kKvHeads * kSlab * kHeadDim, 404, -5.0f, 5.0f);
    std::vector<float> slab_V =
        test_utils::random_uniform(kKvHeads * kSlab * kHeadDim, 405, -5.0f, 5.0f);
    scatter_into_zone(zone_K, /*slot=*/1, slab_K);
    scatter_into_zone(zone_V, /*slot=*/1, slab_V);

    const std::vector<float> h_gpu =
        run_decode(h_Q, slab_K, slab_V, kPos, kSlab, /*kv_base=*/kZone);
    test_utils::expect_allclose(h_ref, h_gpu, 1e-3f, "slot-1 attention output");
}

// The mask test. Slot 0 is deliberately filled with large-magnitude values: if a
// single column of it were reachable from slot 1, the online softmax would be
// dominated by it and the output would move. It must not move AT ALL.
TEST_F(KvZoneSplit, NeighbouringZoneCannotInfluenceTheResult) {
    constexpr int kPos = 61;

    const std::vector<float> h_Q =
        test_utils::random_uniform(kQHeads * kHeadDim, 411, -0.3f, 0.3f);
    const std::vector<float> zone_K =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 412, -0.2f, 0.2f);
    const std::vector<float> zone_V =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 413, -0.2f, 0.2f);

    std::vector<float> slab_K(kKvHeads * kSlab * kHeadDim, 0.0f);
    std::vector<float> slab_V(kKvHeads * kSlab * kHeadDim, 0.0f);
    scatter_into_zone(zone_K, 1, slab_K);
    scatter_into_zone(zone_V, 1, slab_V);
    const std::vector<float> quiet =
        run_decode(h_Q, slab_K, slab_V, kPos, kSlab, /*kv_base=*/kZone);

    // Now shout into slot 0 and re-run. Same zone-1 content, same query.
    const std::vector<float> loud_K =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 414, -50.0f, 50.0f);
    const std::vector<float> loud_V =
        test_utils::random_uniform(kKvHeads * kZone * kHeadDim, 415, -50.0f, 50.0f);
    scatter_into_zone(loud_K, 0, slab_K);
    scatter_into_zone(loud_V, 0, slab_V);
    const std::vector<float> noisy =
        run_decode(h_Q, slab_K, slab_V, kPos, kSlab, /*kv_base=*/kZone);

    // Bit-exact: the neighbouring zone is not merely down-weighted, it is never
    // read, so the two runs execute the identical sequence of operations.
    test_utils::expect_allclose(quiet, noisy, 0.0f,
                                "slot-1 output under a hostile slot-0 fill");
}

// The write side. The fused RoPE+append kernel must land K/V in the zone's
// column (kv_base + pos) while rotating by the LOCAL pos — if the zone offset
// leaked into the rotation angle, slot 1 would silently use different positional
// encoding from slot 0 and the two slots would stop being interchangeable.
TEST_F(KvZoneSplit, FusedRopeAppendWritesTheZoneColumnAtTheLocalAngle) {
    constexpr int kPos = 17;
    const size_t q_elems  = kQHeads * kHeadDim;
    const size_t kv_elems = kKvHeads * kHeadDim;

    const std::vector<float> h_Q = test_utils::random_uniform(q_elems, 421, -0.5f, 0.5f);
    const std::vector<float> h_K = test_utils::random_uniform(kv_elems, 422, -0.5f, 0.5f);
    const std::vector<float> h_V = test_utils::random_uniform(kv_elems, 423, -0.5f, 0.5f);

    // (a) Baseline: single-zone slab, base 0.
    CudaVector<float> b_Q(q_elems);  b_Q.upload(h_Q);
    CudaVector<float> b_K(kv_elems); b_K.upload(h_K);
    CudaVector<float> b_V(kv_elems); b_V.upload(h_V);
    CudaVector<float> b_Kc(kKvHeads * kZone * kHeadDim);
    CudaVector<float> b_Vc(kKvHeads * kZone * kHeadDim);
    CUDA_CHECK(cudaMemset(b_Kc.d_ptr, 0, b_Kc.num_elements * sizeof(float)));
    CUDA_CHECK(cudaMemset(b_Vc.d_ptr, 0, b_Vc.num_elements * sizeof(float)));
    launch_fused_rope_kv_kernel(b_Q, b_K, b_V, b_Kc, b_Vc, kPos, kQHeads, kKvHeads,
                                kHeadDim, kZone);
    CUDA_CHECK(cudaGetLastError());

    // (b) Dual slab, base = kZone (slot 1), same inputs and same LOCAL pos.
    CudaVector<float> z_Q(q_elems);  z_Q.upload(h_Q);
    CudaVector<float> z_K(kv_elems); z_K.upload(h_K);
    CudaVector<float> z_V(kv_elems); z_V.upload(h_V);
    CudaVector<float> z_Kc(kKvHeads * kSlab * kHeadDim);
    CudaVector<float> z_Vc(kKvHeads * kSlab * kHeadDim);
    CUDA_CHECK(cudaMemset(z_Kc.d_ptr, 0, z_Kc.num_elements * sizeof(float)));
    CUDA_CHECK(cudaMemset(z_Vc.d_ptr, 0, z_Vc.num_elements * sizeof(float)));
    launch_fused_rope_kv_kernel(z_Q, z_K, z_V, z_Kc, z_Vc, kPos, kQHeads, kKvHeads,
                                kHeadDim, kSlab, /*rope_theta=*/500000.0f,
                                /*scaling=*/{}, /*kv_base=*/kZone);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> base_Kc(b_Kc.num_elements), base_Vc(b_Vc.num_elements);
    std::vector<float> zone_Kc(z_Kc.num_elements), zone_Vc(z_Vc.num_elements);
    b_Kc.download(base_Kc); b_Vc.download(base_Vc);
    z_Kc.download(zone_Kc); z_Vc.download(zone_Vc);

    // The rotated Q must be identical: it never sees kv_base at all.
    std::vector<float> base_Q(q_elems), zone_Q(q_elems);
    b_Q.download(base_Q); z_Q.download(zone_Q);
    test_utils::expect_allclose(base_Q, zone_Q, 0.0f, "rotated Q (zone-independent)");

    for (size_t h = 0; h < kKvHeads; ++h) {
        const size_t base_off = (h * kZone + kPos) * kHeadDim;
        const size_t zone_off = (h * kSlab + kZone + kPos) * kHeadDim;
        for (size_t c = 0; c < kHeadDim; ++c) {
            // Same value, shifted column: local angle, zoned slot.
            ASSERT_EQ(base_Kc[base_off + c], zone_Kc[zone_off + c])
                << "K head " << h << " channel " << c
                << ": zone write diverged from the base-0 write (a leaked kv_base "
                   "in the RoPE angle would show up here)";
            ASSERT_EQ(base_Vc[base_off + c], zone_Vc[zone_off + c])
                << "V head " << h << " channel " << c;
        }
        // And nothing landed in the neighbouring zone.
        for (size_t t = 0; t < static_cast<size_t>(kZone); ++t) {
            const size_t other = (h * kSlab + t) * kHeadDim;
            ASSERT_EQ(zone_Kc[other], 0.0f)
                << "K spilled into slot 0 at column " << t << " (head " << h << ")";
            ASSERT_EQ(zone_Vc[other], 0.0f)
                << "V spilled into slot 0 at column " << t << " (head " << h << ")";
        }
    }
}
