// Chunked gated-delta-rule kernel: correctness against an FP64 sequential
// reference, and speed, at the real Qwen3.5 linear-attention geometry.
//
// It #includes a production ssm_kernels.cu chosen at build time, so the SAME
// binary shape can be built against the current tree and against an older copy
// of that file and the two outputs compared BITWISE:
//
//   cmd /c "build_ssm.bat bench_delta_rule"                      -> current tree
//   cmd /c "build_ssm.bat bench_delta_rule <path-to-old.cu>"     -> that copy
//
// Each run writes its outputs to <exe>.bin so the two can be diffed byte for
// byte; a refactor that is meant to be numerically identical must produce an
// identical file, which is a far sharper check than any tolerance.
//
// The FP64 reference is the single-token recurrence the chunked algorithm
// replaces (the same math selective_scan_update_kernel runs per token), so this
// also pins the chunked algorithm itself, not just the refactor:
//     a_t   = exp(ld_t),  b_t = beta_t
//     Sk[d] = sum_i (a_t S[i,d]) k_t[i]
//     S[i,d] := a_t S[i,d] + b_t (v_t[d] - Sk[d]) k_t[i]
//     o_t[d] = sum_i S[i,d] q_t[i]          (post-write S)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <string>
#include <cuda_runtime.h>

#ifndef SSM_SRC
#define SSM_SRC "kernels/ssm_kernels.cu"
#endif
#include SSM_SRC

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

namespace {

constexpr int H  = 32;    // linear_num_value_heads
constexpr int Dk = 128;   // linear_key_head_dim
constexpr int Dv = 128;   // linear_value_head_dim

size_t iKD(int t, int h, int i) { return ((size_t)t * H + h) * Dk + i; }
size_t iVD(int t, int h, int d) { return ((size_t)t * H + h) * Dv + d; }
size_t iS (int h, int i, int d) { return ((size_t)h * Dk + i) * Dv + d; }

template <typename F>
double time_us(F&& f, int warm, int iters) {
    for (int i = 0; i < warm; ++i) f();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return (double)ms * 1e3 / iters;
}

// Sequential single-token recurrence in FP64 -- the ground truth.
void reference(int L, const std::vector<float>& q, const std::vector<float>& k,
               const std::vector<float>& v, const std::vector<float>& ld,
               const std::vector<float>& beta, const std::vector<float>& h0,
               std::vector<double>& o_ref, std::vector<double>& s_ref) {
    o_ref.assign((size_t)L * H * Dv, 0.0);
    s_ref.assign((size_t)H * Dk * Dv, 0.0);
    for (int h = 0; h < H; ++h) {
        std::vector<double> S((size_t)Dk * Dv);
        for (int i = 0; i < Dk; ++i)
            for (int d = 0; d < Dv; ++d) S[(size_t)i * Dv + d] = h0[iS(h, i, d)];
        for (int t = 0; t < L; ++t) {
            const double a = std::exp((double)ld[(size_t)t * H + h]);
            const double b = beta[(size_t)t * H + h];
            std::vector<double> Sk(Dv, 0.0);
            for (int d = 0; d < Dv; ++d) {
                double acc = 0.0;
                for (int i = 0; i < Dk; ++i)
                    acc += a * S[(size_t)i * Dv + d] * (double)k[iKD(t, h, i)];
                Sk[d] = acc;
            }
            for (int i = 0; i < Dk; ++i) {
                const double ki = k[iKD(t, h, i)];
                for (int d = 0; d < Dv; ++d) {
                    const double vd = v[iVD(t, h, d)];
                    S[(size_t)i * Dv + d] = a * S[(size_t)i * Dv + d] + b * (vd - Sk[d]) * ki;
                }
            }
            for (int d = 0; d < Dv; ++d) {
                double acc = 0.0;
                for (int i = 0; i < Dk; ++i)
                    acc += S[(size_t)i * Dv + d] * (double)q[iKD(t, h, i)];
                o_ref[iVD(t, h, d)] = acc;
            }
        }
        for (int i = 0; i < Dk; ++i)
            for (int d = 0; d < Dv; ++d) s_ref[iS(h, i, d)] = S[(size_t)i * Dv + d];
    }
}

double rel_frob(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        num += d * d; den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 1e-30 ? den : 1e-30));
}

}  // namespace

int main(int argc, char** argv) {
    const char* dump = (argc > 1) ? argv[1] : nullptr;
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s, %d SMs.  H=%d Dk=%d Dv=%d   [%s]\n\n",
           prop.name, prop.multiProcessorCount, H, Dk, Dv, SSM_SRC);

    std::vector<float> all_out;   // every L's outputs+state, for the bitwise dump

    printf("| %5s | %10s | %12s | %12s |\n", "L", "time(us)", "rel o", "rel state");
    printf("|-------|------------|--------------|--------------|\n");

    for (const int L : {1, 7, 64, 65, 130, 256}) {
        std::mt19937 rng(7000 + L);
        std::normal_distribution<float> nrm(0.0f, 1.0f);
        std::uniform_real_distribution<float> u01(0.05f, 0.95f);

        std::vector<float> q((size_t)L * H * Dk), k(q.size()), v((size_t)L * H * Dv);
        std::vector<float> ld((size_t)L * H), beta((size_t)L * H);
        std::vector<float> h0((size_t)H * Dk * Dv);
        for (auto& x : q) x = nrm(rng) * 0.1f;
        for (auto& x : v) x = nrm(rng);
        for (auto& x : h0) x = nrm(rng) * 0.01f;
        // k is L2-normalized per head, as launch_ssm_split_norm_broadcast leaves it.
        for (int t = 0; t < L; ++t)
            for (int h = 0; h < H; ++h) {
                double n2 = 0.0;
                for (int i = 0; i < Dk; ++i) { const float z = nrm(rng); k[iKD(t,h,i)] = z; n2 += (double)z*z; }
                const float inv = (float)(1.0 / std::sqrt(n2 + 1e-12));
                for (int i = 0; i < Dk; ++i) k[iKD(t,h,i)] *= inv;
            }
        // ld must be <= 0 (a log-decay); beta in (0,1).
        for (auto& x : ld) x = -u01(rng) * 0.3f;
        for (auto& x : beta) x = u01(rng);

        std::vector<double> o_ref, s_ref;
        reference(L, q, k, v, ld, beta, h0, o_ref, s_ref);

        float *d_q, *d_k, *d_v, *d_ld, *d_beta, *d_state, *d_o, *d_u;
        CK(cudaMalloc(&d_q, q.size()*4));     CK(cudaMemcpy(d_q, q.data(), q.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_k, k.size()*4));     CK(cudaMemcpy(d_k, k.data(), k.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_v, v.size()*4));     CK(cudaMemcpy(d_v, v.data(), v.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ld, ld.size()*4));   CK(cudaMemcpy(d_ld, ld.data(), ld.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_beta, beta.size()*4));CK(cudaMemcpy(d_beta, beta.data(), beta.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_state, h0.size()*4));
        CK(cudaMalloc(&d_o, (size_t)L*H*Dv*4));
        CK(cudaMalloc(&d_u, (size_t)H*64*Dv*4));   // u_scratch: H * kDeltaChunk * Dv

        auto run = [&] {
            CK(cudaMemcpy(d_state, h0.data(), h0.size()*4, cudaMemcpyHostToDevice));
            blackwell::ssm::launch_gated_delta_chunked_prefill(
                d_k, d_q, d_v, d_ld, d_beta, d_state, d_o, d_state, d_u, H, L, Dk, Dv);
        };
        run(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());

        std::vector<float> o((size_t)L*H*Dv), st(h0.size());
        CK(cudaMemcpy(o.data(), d_o, o.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(st.data(), d_state, st.size()*4, cudaMemcpyDeviceToHost));

        const double us = time_us(run, 2, 10);
        printf("| %5d | %10.1f | %12.3e | %12.3e |\n", L, us, rel_frob(o, o_ref), rel_frob(st, s_ref));

        all_out.insert(all_out.end(), o.begin(), o.end());
        all_out.insert(all_out.end(), st.begin(), st.end());

        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_ld));
        CK(cudaFree(d_beta)); CK(cudaFree(d_state)); CK(cudaFree(d_o)); CK(cudaFree(d_u));
    }

    if (dump) {
        FILE* f = std::fopen(dump, "wb");
        if (!f) { printf("cannot open %s\n", dump); return 1; }
        std::fwrite(all_out.data(), sizeof(float), all_out.size(), f);
        std::fclose(f);
        printf("\nwrote %zu floats to %s\n", all_out.size(), dump);
    }
    return 0;
}
