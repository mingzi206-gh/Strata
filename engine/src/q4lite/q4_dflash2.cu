// src/q4lite/q4_dflash2.cu - DFlash2 5-layer parallel block drafter for Qwen4-35B-A3B (CUDA & HIP wave32).
#include "q4_dflash2.hpp"

#include "q4_gemv.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

constexpr int kLayers = 5;
constexpr int kD = 2048;
constexpr int kNTaps = 5;
constexpr int kBlock = 8;
constexpr int kDrafts = kBlock - 1;
constexpr int kMaskId = 248077;
constexpr int kWindow = 2048;
constexpr int kCap = kWindow + 64;   // 2112
constexpr int kNH = 16;
constexpr int kNKV = 2;
constexpr int kHD = 128;
constexpr int kFF = 6144;
constexpr int kConvGroup = 16;
constexpr int kGroups = kD / kConvGroup;   // 128
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr float kEps = 1e-6f;
constexpr float kRopeTheta = 10000000.0f;

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

inline float host_bf16_to_f32(uint16_t u) {
    uint32_t v = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ---- Minimal safetensors header parser (extracts tensor name -> {off0, off1})
struct StEntry {
    uint64_t off0 = 0, off1 = 0;
};

bool parse_safetensors_header(const std::string& hdr, std::unordered_map<std::string, StEntry>& out, std::string& err) {
    size_t i = 0, n = hdr.size();
    auto skip_ws = [&]() { while (i < n && (hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '\r' || hdr[i] == '\t')) ++i; };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (i >= n || hdr[i] != '"') return false;
        ++i;
        s.clear();
        while (i < n && hdr[i] != '"') {
            if (hdr[i] == '\\' && i + 1 < n) { ++i; }
            s.push_back(hdr[i++]);
        }
        if (i >= n || hdr[i] != '"') return false;
        ++i;
        return true;
    };
    auto skip_val = [&](auto&& self) -> bool {
        skip_ws();
        if (i >= n) return false;
        if (hdr[i] == '"') { std::string dummy; return parse_str(dummy); }
        if (hdr[i] == '{') {
            ++i;
            skip_ws();
            if (i < n && hdr[i] == '}') { ++i; return true; }
            while (i < n) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (i >= n || hdr[i] != ':') return false;
                ++i;
                if (!self(self)) return false;
                skip_ws();
                if (i < n && hdr[i] == ',') { ++i; continue; }
                if (i < n && hdr[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (hdr[i] == '[') {
            ++i;
            skip_ws();
            if (i < n && hdr[i] == ']') { ++i; return true; }
            while (i < n) {
                if (!self(self)) return false;
                skip_ws();
                if (i < n && hdr[i] == ',') { ++i; continue; }
                if (i < n && hdr[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        while (i < n && hdr[i] != ',' && hdr[i] != '}' && hdr[i] != ']' && hdr[i] != ' ' && hdr[i] != '\n' && hdr[i] != '\r' && hdr[i] != '\t') ++i;
        return true;
    };
    auto parse_u64 = [&](uint64_t& v) -> bool {
        skip_ws();
        if (i >= n || hdr[i] < '0' || hdr[i] > '9') return false;
        v = 0;
        while (i < n && hdr[i] >= '0' && hdr[i] <= '9') v = v * 10 + static_cast<uint64_t>(hdr[i++] - '0');
        return true;
    };
    skip_ws();
    if (i >= n || hdr[i] != '{') { err = "safetensors: bad header"; return false; }
    ++i;
    while (i < n) {
        skip_ws();
        if (i < n && hdr[i] == '}') break;
        std::string tname;
        if (!parse_str(tname)) { err = "safetensors: expected key"; return false; }
        skip_ws();
        if (i >= n || hdr[i] != ':') { err = "safetensors: expected ':'"; return false; }
        ++i;
        if (tname == "__metadata__") {
            if (!skip_val(skip_val)) { err = "safetensors: bad metadata"; return false; }
        } else {
            skip_ws();
            if (i >= n || hdr[i] != '{') { err = "safetensors: expected tensor object"; return false; }
            ++i;
            StEntry e;
            bool got_off = false;
            while (i < n) {
                skip_ws();
                if (i < n && hdr[i] == '}') { ++i; break; }
                std::string fk;
                if (!parse_str(fk)) { err = "safetensors: bad field key"; return false; }
                skip_ws();
                if (i >= n || hdr[i] != ':') { err = "safetensors: expected field ':'"; return false; }
                ++i;
                if (fk == "data_offsets") {
                    skip_ws();
                    if (i >= n || hdr[i] != '[') { err = "safetensors: bad data_offsets"; return false; }
                    ++i;
                    if (!parse_u64(e.off0)) { err = "safetensors: bad off0"; return false; }
                    skip_ws();
                    if (i >= n || hdr[i] != ',') { err = "safetensors: expected ','"; return false; }
                    ++i;
                    if (!parse_u64(e.off1)) { err = "safetensors: bad off1"; return false; }
                    skip_ws();
                    if (i >= n || hdr[i] != ']') { err = "safetensors: expected ']'"; return false; }
                    ++i;
                    got_off = true;
                } else {
                    if (!skip_val(skip_val)) { err = "safetensors: bad field val"; return false; }
                }
                skip_ws();
                if (i < n && hdr[i] == ',') ++i;
            }
            if (got_off) out[tname] = e;
        }
        skip_ws();
        if (i < n && hdr[i] == ',') ++i;
    }
    return true;
}

// ---- GPU Kernels

// BF16 weight matrix [rows, K] x float32 activation [N, K] -> float32 out [N, rows].
// 1 warp per output row, 4 warps/block; processes up to 8 tokens per block in registers for 8x BF16 weight reuse.
__global__ void __launch_bounds__(128) k_bf16_gemv_n(const uint16_t* __restrict__ W, int rows, int K,
                                                     const float* __restrict__ X, int N, float* __restrict__ Y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= rows) return;
    const int t0 = blockIdx.y * 8;
    const int nt = (N - t0 < 8) ? (N - t0) : 8;
    const uint16_t* wr = W + static_cast<size_t>(r) * K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = lane * 4; k < K; k += 128) {
        const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
        const float w0 = d_bf16_to_f32(static_cast<uint16_t>(wb.x & 0xffffu));
        const float w1 = d_bf16_to_f32(static_cast<uint16_t>(wb.x >> 16));
        const float w2 = d_bf16_to_f32(static_cast<uint16_t>(wb.y & 0xffffu));
        const float w3 = d_bf16_to_f32(static_cast<uint16_t>(wb.y >> 16));
        for (int t = 0; t < nt; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(t0 + t) * K + k);
            acc[t] = fmaf(w0, xv.x, acc[t]);
            acc[t] = fmaf(w1, xv.y, acc[t]);
            acc[t] = fmaf(w2, xv.z, acc[t]);
            acc[t] = fmaf(w3, xv.w, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) Y[static_cast<size_t>(t0 + t) * rows + r] = v;
    }
}

void bf16_gemv(const uint16_t* W, int rows, int K, const float* X, int N, float* Y, cudaStream_t s) {
    dim3 grid((rows + 3) / 4, (N + 7) / 8);
    k_bf16_gemv_n<<<grid, 128, 0, s>>>(W, rows, K, X, N, Y);
}

// Qwen3 RMSNorm (w directly, no +1): out[t, i] = x[t, i] * rsqrt(mean(x^2) + eps) * w[i]
__global__ void __launch_bounds__(256) k_rms_rows(const float* __restrict__ x, const float* __restrict__ w,
                                                  int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[8];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) acc += xr[i] * xr[i];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += 256) o[i] = xr[i] * inv * w[i];
}

// Dynamic 2-tap group-16 causal convolution along block rows [0..B-1].
// Mode 0: pre-conv out[t, c] = (base[c] + dyn[t, g]) * x[t, c] + (t > 0 ? (base[D+c] + dyn[t, G+g]) * x[t-1, c] : 0)
// Mode 1: post-conv residual out[t, c] += (base[2D+c] + dyn[t, 2G+g]) * x[t, c] + (t > 0 ? (base[3D+c] + dyn[t, 3G+g]) * x[t-1, c] : 0)
template <int Mode>
__global__ void __launch_bounds__(256) k_dyn_conv2(const float* __restrict__ x, const float* __restrict__ dyn,
                                                   const float* __restrict__ base, float* __restrict__ out, int B) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= B * kD) return;
    const int t = i / kD;
    const int c = i % kD;
    const int g = c / kConvGroup;
    const float* dr = dyn + static_cast<size_t>(t) * (4 * kGroups) + (Mode == 1 ? 2 * kGroups : 0);
    const float* br = base + (Mode == 1 ? 2 * kD : 0);
    float acc = (br[c] + dr[g]) * x[i];
    if ((t % kBlock) > 0) acc += (br[kD + c] + dr[kGroups + g]) * x[i - kD];
    if constexpr (Mode == 0) out[i] = acc;
    else out[i] += acc;
}

// SwiGLU: out[i] = silu(g[i]) * u[i]
__global__ void __launch_bounds__(256) k_swiglu(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float a = g[i];
        out[i] = (a / (1.0f + expf(-a))) * u[i];
    }
}

// Per-head QK RMSNorm + NeoX RoPE (head_dim=128) + store K/V into BF16 ring buffer [cap, nkv, hd].
// Grid: dim3(N, nq_heads + nkv_heads), block 64 (each thread handles pair (d, d + 64)).
__global__ void __launch_bounds__(64) k_qk_norm_rope_store(const float* __restrict__ q_in, const float* __restrict__ k_in,
                                                           const float* __restrict__ v_in, const float* __restrict__ q_norm,
                                                           const float* __restrict__ k_norm, int pos0, int nq, int nkv,
                                                           float* __restrict__ q_out, uint16_t* __restrict__ ring_k,
                                                           uint16_t* __restrict__ ring_v) {
    const int t = blockIdx.x;
    const int h_all = blockIdx.y;
    const int d = threadIdx.x;   // 0..63
    const int pos = pos0 + t;
    const float freq = powf(kRopeTheta, -static_cast<float>(2 * d) / static_cast<float>(kHD));
    float sn, cs;
    sincosf(static_cast<float>(pos) * freq, &sn, &cs);

    __shared__ float sh[2];
    const int warp = d >> 5, lane = d & 31;

    if (h_all < nq) {
        const float* qr = q_in + (static_cast<size_t>(t) * nq + h_all) * kHD;
        const float x0 = qr[d], x1 = qr[d + 64];
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) sh[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((sh[0] + sh[1]) / static_cast<float>(kHD) + kEps);
        const float y0 = x0 * inv * q_norm[d];
        const float y1 = x1 * inv * q_norm[d + 64];
        float* qo = q_out + (static_cast<size_t>(t) * nq + h_all) * kHD;
        qo[d] = y0 * cs - y1 * sn;
        qo[d + 64] = y1 * cs + y0 * sn;
    } else {
        const int kh = h_all - nq;
        const float* kr = k_in + (static_cast<size_t>(t) * nkv + kh) * kHD;
        const float* vr = v_in + (static_cast<size_t>(t) * nkv + kh) * kHD;
        const float x0 = kr[d], x1 = kr[d + 64];
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) sh[warp] = ss;
        __syncthreads();
        const float inv = rsqrtf((sh[0] + sh[1]) / static_cast<float>(kHD) + kEps);
        const float y0 = x0 * inv * k_norm[d];
        const float y1 = x1 * inv * k_norm[d + 64];
        const int cell = pos % kCap;
        uint16_t* rk = ring_k + (static_cast<size_t>(cell) * nkv + kh) * kHD;
        uint16_t* rv = ring_v + (static_cast<size_t>(cell) * nkv + kh) * kHD;
        rk[d] = d_f32_to_bf16(y0 * cs - y1 * sn);
        rk[d + 64] = d_f32_to_bf16(y1 * cs + y0 * sn);
        rv[d] = d_f32_to_bf16(vr[d]);
        rv[d + 64] = d_f32_to_bf16(vr[d + 64]);
    }
}

// Sliding-window causal GQA attention for B=8 block rows over BF16 ring buffer.
// Grid: dim3(kNH, B), block 128 (1 thread per head_dim element d=0..127).
__global__ void __launch_bounds__(128) k_gqa_window_attn(const float* __restrict__ Q, const uint16_t* __restrict__ ring_k,
                                                         const uint16_t* __restrict__ ring_v, int pos0, int B,
                                                         float* __restrict__ O) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int kh = h / (kNH / kNKV);
    const int qpos = pos0 + t;
    const int k_start = (qpos - kWindow + 1 > 0) ? (qpos - kWindow + 1) : 0;
    const float qv = Q[(static_cast<size_t>(t) * kNH + h) * kHD + d];
    const float scale = 0.08838834764831845f;   // 1 / sqrt(128)

    __shared__ float sh[4];
    const int warp = d >> 5, lane = d & 31;
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p = k_start; p <= qpos; ++p) {
        const int cell = p % kCap;
        const size_t off = (static_cast<size_t>(cell) * kNKV + kh) * kHD + d;
        float dot = qv * d_bf16_to_f32(ring_k[off]);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sh[warp] = dot;
        __syncthreads();
        const float sc = ((sh[0] + sh[1]) + (sh[2] + sh[3])) * scale;
        const float m_new = fmaxf(m, sc);
        const float alpha = expf(m - m_new);
        const float beta = expf(sc - m_new);
        acc = acc * alpha + beta * d_bf16_to_f32(ring_v[off]);
        l = l * alpha + beta;
        m = m_new;
        __syncthreads();
    }
    O[(static_cast<size_t>(t) * kNH + h) * kHD + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

// Extract top-16 (value, index) per row of logits [D1, V_score] in ONE pass over global memory.
// Grid: dim3(D1), block 256 (8 warps). Each thread tracks its local top-2 in registers (1 global pass -> 16x less DRAM traffic),
// then writes 512 candidates to shared memory and runs 16 fast in-LDS argmax reductions (< 0.1 ms even at V=248320!).
__global__ void __launch_bounds__(256) k_topk16_rows(const float* __restrict__ lg, int V, int* __restrict__ top_ids,
                                                     float* __restrict__ top_vals) {
    __shared__ float c_val[512];
    __shared__ int c_idx[512];
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int row = blockIdx.x;
    const float* lr = lg + static_cast<size_t>(row) * V;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f;
    int i0 = -1, i1 = -1;
    for (int i = tid; i < V; i += 256) {
        const float v = lr[i];
        if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
        else if (v > v1) { v1 = v; i1 = i; }
    }
    c_val[tid] = v0; c_idx[tid] = i0;
    c_val[tid + 256] = v1; c_idx[tid + 256] = i1;
    __syncthreads();

    for (int k = 0; k < kTopK; ++k) {
        float bv = c_val[tid];
        int bi = tid;
        const float bv2 = c_val[tid + 256];
        if (bv2 > bv) { bv = bv2; bi = tid + 256; }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_val[0];
            int gi = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
            }
            top_ids[row * kTopK + k] = c_idx[gi];
            top_vals[row * kTopK + k] = gv;
            c_val[gi] = -1e30f;
        }
        __syncthreads();
    }
}

// Compact + RMSNorm proposal rows 1..kBlock-1 of each slot block [nslots, kBlock, kD] -> [nslots * kDrafts, kD].
__global__ void __launch_bounds__(256) k_rms_draft_rows(const float* __restrict__ x, const float* __restrict__ w,
                                                        int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[8];
    const int out_row = blockIdx.x;
    const int sl = out_row / kDrafts;
    const int pos = out_row % kDrafts;
    const int src_row = sl * kBlock + 1 + pos;
    const float* xr = x + static_cast<size_t>(src_row) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += 256) acc += xr[i] * xr[i];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(out_row) * dim;
    for (int i = threadIdx.x; i < dim; i += 256) o[i] = xr[i] * inv * w[i];
}

// Rank-256 bilinear candidate path selector (greedy path through top-16 candidates for positions 0..D1-1).
// Grid: nslots, block 256 (8 warps, each warp handles 2 candidates per position).
__global__ void __launch_bounds__(256) k_candidate_path(const int* __restrict__ top_ids, const float* __restrict__ top_vals,
                                                        const float* __restrict__ h, const uint16_t* __restrict__ pred,
                                                        const uint16_t* __restrict__ succ, const int* __restrict__ anchors,
                                                        int D1, int* __restrict__ out_ids) {
    __shared__ float score[kTopK];
    __shared__ int prev_s;
    const int sl = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    top_ids += static_cast<size_t>(sl) * D1 * kTopK;
    top_vals += static_cast<size_t>(sl) * D1 * kTopK;
    h += static_cast<size_t>(sl) * D1 * kRank;
    out_ids += static_cast<size_t>(sl) * D1;
    if (tid == 0) prev_s = anchors[sl];
    __syncthreads();

    for (int p = 0; p < D1; ++p) {
        const int prev = prev_s;
        for (int k = warp; k < kTopK; k += 8) {
            const int cand = top_ids[p * kTopK + k];
            float dot = 0.0f;
            if (cand >= 0 && prev >= 0) {
                for (int r = lane; r < kRank; r += 32) {
                    const float ph = d_bf16_to_f32(pred[static_cast<size_t>(prev) * kRank + r]) * h[static_cast<size_t>(p) * kRank + r];
                    dot = fmaf(ph, d_bf16_to_f32(succ[static_cast<size_t>(cand) * kRank + r]), dot);
                }
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            }
            if (lane == 0) score[k] = (cand >= 0) ? (top_vals[p * kTopK + k] + dot) : -1e30f;
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            float bs = score[0];
            for (int k = 1; k < kTopK; ++k) if (score[k] > bs) { bs = score[k]; best = k; }
            const int pick = top_ids[p * kTopK + best];
            out_ids[p] = pick;
            prev_s = pick;
        }
        __syncthreads();
    }
}

}  // namespace

struct Q4Dflash2::Impl {
    int device = 0;
    uint8_t* w_buf = nullptr;       // raw BF16 weights from safetensors on GPU
    size_t w_bytes = 0;
    float* f32_norms = nullptr;     // widened 1D norms & base_kernels on GPU
    size_t f32_bytes = 0;

    const uint16_t* fc = nullptr;
    const float* hidden_norm = nullptr;
    const float* norm = nullptr;
    const uint16_t* sel_h = nullptr;
    const uint16_t* pred = nullptr;
    const uint16_t* succ = nullptr;

    struct LayerW {
        const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
        const uint16_t *gate = nullptr, *up = nullptr, *down = nullptr;
        const uint16_t *conv_a = nullptr, *conv_f = nullptr;
        const float *attn_norm = nullptr, *post_norm = nullptr;
        const float *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_f = nullptr;
    };
    LayerW L[kLayers];

    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int nslots = 1;
    int max_batch = 1;
    int max_taps = 256;
    int head_rows = 65536;
    double load_s = 0.0;

    void* arena = nullptr;
    size_t arena_bytes = 0;
    float* taps = nullptr;          // [max_taps, kNTaps * kD]
    float* ctx = nullptr;           // [max_taps, kD]
    float* ctx_n = nullptr;         // [max_taps, kD]
    float* ck = nullptr;            // [max_taps, kNKV * kHD]
    float* cv = nullptr;            // [max_taps, kNKV * kHD]
    float* x = nullptr;             // [kBlock, kD]
    float* xn = nullptr;            // [kBlock, kD]
    float* xc = nullptr;            // [kBlock, kD]
    float* dyn = nullptr;           // [kBlock, 4 * kGroups]
    float* q = nullptr;             // [kBlock, kNH * kHD]
    float* qo = nullptr;            // [kBlock, kNH * kHD]
    float* bk = nullptr;            // [kBlock, kNKV * kHD]
    float* bv = nullptr;            // [kBlock, kNKV * kHD]
    float* ao = nullptr;            // [kBlock, kNH * kHD]
    float* tmp = nullptr;           // [kBlock, kD]
    float* g = nullptr;             // [kBlock, kFF]
    float* u = nullptr;             // [kBlock, kFF]
    float* act = nullptr;           // [kBlock, kFF]
    float* sel_out = nullptr;       // [kDrafts, kRank]
    float* xlast = nullptr;         // [kDrafts, kD]
    float* lg = nullptr;            // [kDrafts, V]
    float* mask_emb = nullptr;      // [kD]
    bool mask_ready = false;
    int* d_tok = nullptr;           // [kBlock]
    int* d_top_ids = nullptr;       // [kDrafts, kTopK]
    float* d_top_vals = nullptr;    // [kDrafts, kTopK]
    int* d_out_ids = nullptr;       // [kDrafts]

    // Per-slot rings: rings_k[slot * kLayers + l] -> [kCap, kNKV * kHD] BF16
    std::vector<uint16_t*> ring_k, ring_v;
    size_t ring_bytes_one = 0;
};

Q4Dflash2::Q4Dflash2() : p_(new Impl) {}
Q4Dflash2::~Q4Dflash2() { destroy(); }

bool Q4Dflash2::load(const std::string& path, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    I.device = device;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "dflash2: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (64ull << 20)) { err = "dflash2: invalid safetensors header length"; return false; }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(&hdr[0], static_cast<std::streamsize>(hdr_len));
    if (!f) { err = "dflash2: truncated safetensors header"; return false; }
    std::unordered_map<std::string, StEntry> entries;
    if (!parse_safetensors_header(hdr, entries, err)) return false;
    uint64_t max_end = 0;
    for (const auto& kv : entries) max_end = std::max(max_end, kv.second.off1);
    if (max_end == 0) { err = "dflash2: empty safetensors"; return false; }
    std::vector<uint8_t> raw(static_cast<size_t>(max_end));
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(max_end));
    if (!f) { err = "dflash2: truncated safetensors payload"; return false; }

    if (!cu_ok(cudaMalloc(&I.w_buf, raw.size()), "dflash2 cudaMalloc weights", err) ||
        !cu_ok(cudaMemcpy(I.w_buf, raw.data(), raw.size(), cudaMemcpyHostToDevice), "dflash2 H2D weights", err))
        return false;
    I.w_bytes = raw.size();

    auto get_bf = [&](const std::string& name, size_t elems) -> const uint16_t* {
        auto it = entries.find(name);
        if (it == entries.end() || (it->second.off1 - it->second.off0) != elems * 2) {
            err = "dflash2: missing/bad tensor " + name;
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(I.w_buf + it->second.off0);
    };

    std::vector<float> f32_host;
    auto push_f32 = [&](const std::string& name, size_t elems, size_t& out_off) -> bool {
        auto it = entries.find(name);
        if (it == entries.end() || (it->second.off1 - it->second.off0) != elems * 2) {
            err = "dflash2: missing/bad norm tensor " + name;
            return false;
        }
        out_off = f32_host.size();
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data() + it->second.off0);
        f32_host.resize(out_off + elems);
        for (size_t i = 0; i < elems; ++i) f32_host[out_off + i] = host_bf16_to_f32(src[i]);
        return true;
    };

    I.fc = get_bf("fc.weight", static_cast<size_t>(kD) * kNTaps * kD);
    I.sel_h = get_bf("candidate_selector.hidden_projection.weight", static_cast<size_t>(kRank) * kD);
    auto it_pred = entries.find("candidate_selector.predecessor_codebook");
    auto it_succ = entries.find("candidate_selector.successor_codebook");
    if (!I.fc || !I.sel_h || it_pred == entries.end() || it_succ == entries.end()) {
        if (err.empty()) err = "dflash2: missing codebook tensors";
        return false;
    }
    I.pred = reinterpret_cast<const uint16_t*>(I.w_buf + it_pred->second.off0);
    I.succ = reinterpret_cast<const uint16_t*>(I.w_buf + it_succ->second.off0);

    size_t off_hn = 0, off_n = 0;
    if (!push_f32("hidden_norm.weight", kD, off_hn) || !push_f32("norm.weight", kD, off_n)) return false;

    size_t off_an[kLayers], off_pn[kLayers], off_qn[kLayers], off_kn[kLayers], off_ba[kLayers], off_bf[kLayers];
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& Lw = I.L[l];
        Lw.q = get_bf(p + "self_attn.q_proj.weight", static_cast<size_t>(kNH * kHD) * kD);
        Lw.k = get_bf(p + "self_attn.k_proj.weight", static_cast<size_t>(kNKV * kHD) * kD);
        Lw.v = get_bf(p + "self_attn.v_proj.weight", static_cast<size_t>(kNKV * kHD) * kD);
        Lw.o = get_bf(p + "self_attn.o_proj.weight", static_cast<size_t>(kD) * kNH * kHD);
        Lw.gate = get_bf(p + "mlp.gate_proj.weight", static_cast<size_t>(kFF) * kD);
        Lw.up = get_bf(p + "mlp.up_proj.weight", static_cast<size_t>(kFF) * kD);
        Lw.down = get_bf(p + "mlp.down_proj.weight", static_cast<size_t>(kD) * kFF);
        Lw.conv_a = get_bf(p + "attention_conv.kernel_projection.weight", static_cast<size_t>(4 * kGroups) * kD);
        Lw.conv_f = get_bf(p + "mlp_conv.kernel_projection.weight", static_cast<size_t>(4 * kGroups) * kD);
        if (!Lw.q || !Lw.k || !Lw.v || !Lw.o || !Lw.gate || !Lw.up || !Lw.down || !Lw.conv_a || !Lw.conv_f) return false;
        if (!push_f32(p + "input_layernorm.weight", kD, off_an[l]) ||
            !push_f32(p + "post_attention_layernorm.weight", kD, off_pn[l]) ||
            !push_f32(p + "self_attn.q_norm.weight", kHD, off_qn[l]) ||
            !push_f32(p + "self_attn.k_norm.weight", kHD, off_kn[l]) ||
            !push_f32(p + "attention_conv.base_kernel", 4 * kD, off_ba[l]) ||
            !push_f32(p + "mlp_conv.base_kernel", 4 * kD, off_bf[l]))
            return false;
    }

    I.f32_bytes = f32_host.size() * sizeof(float);
    if (!cu_ok(cudaMalloc(&I.f32_norms, I.f32_bytes), "dflash2 cudaMalloc norms", err) ||
        !cu_ok(cudaMemcpy(I.f32_norms, f32_host.data(), I.f32_bytes, cudaMemcpyHostToDevice), "dflash2 H2D norms", err))
        return false;
    I.hidden_norm = I.f32_norms + off_hn;
    I.norm = I.f32_norms + off_n;
    for (int l = 0; l < kLayers; ++l) {
        I.L[l].attn_norm = I.f32_norms + off_an[l];
        I.L[l].post_norm = I.f32_norms + off_pn[l];
        I.L[l].q_norm = I.f32_norms + off_qn[l];
        I.L[l].k_norm = I.f32_norms + off_kn[l];
        I.L[l].base_a = I.f32_norms + off_ba[l];
        I.L[l].base_f = I.f32_norms + off_bf[l];
    }
    I.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return cu_ok(cudaDeviceSynchronize(), "dflash2 load sync", err);
}

bool Q4Dflash2::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    if (!I.w_buf) { err = "dflash2: init before load"; return false; }
    if (!target.embed.p) { err = "dflash2: requires resident GPU embed_tokens"; return false; }
    I.tgt = &target;
    I.s = stream;
    I.nslots = std::max(1, eo.slots);
    I.max_batch = std::min(I.nslots, 4);
    I.max_taps = std::max(eo.max_tokens, 64);

    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t MT = static_cast<size_t>(I.max_taps);
    const size_t MB = static_cast<size_t>(I.max_batch);
    const size_t RB = MB * kBlock;
    const size_t RD = MB * kDrafts;
    const size_t KV = static_cast<size_t>(kNKV * kHD);
    const size_t V = static_cast<size_t>(target.cfg.V);
    I.ring_bytes_one = al(static_cast<size_t>(kCap) * KV * sizeof(uint16_t));

    size_t total = 0;
    total += al(MT * kNTaps * kD * 4);   // taps
    total += al(MT * kD * 4) * 2;        // ctx, ctx_n
    total += al(MT * KV * 4) * 2;        // ck, cv
    total += al(RB * kD * 4) * 4;        // x, xn, xc, tmp
    total += al(RB * 4 * kGroups * 4);   // dyn
    total += al(RB * kNH * kHD * 4) * 3; // q, qo, ao
    total += al(RB * KV * 4) * 2;        // bk, bv
    total += al(RB * kFF * 4) * 3;       // g, u, act
    total += al(RD * kRank * 4);         // sel_out
    total += al(RD * kD * 4);            // xlast
    total += al(RD * V * 4);             // lg
    total += al(kD * 4);                 // mask_emb
    total += al(RB * 4);                 // d_tok
    total += al(RD * kTopK * 4) * 2;     // d_top_ids, d_top_vals
    total += al(RD * 4);                 // d_out_ids
    total += static_cast<size_t>(I.nslots) * kLayers * 2 * I.ring_bytes_one;

    if (!cu_ok(cudaMalloc(&I.arena, total), "dflash2 cudaMalloc arena", err)) return false;
    I.arena_bytes = total;
    uint8_t* ptr = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = ptr; ptr += al(b); return static_cast<void*>(r); };

    I.taps = static_cast<float*>(take(MT * kNTaps * kD * 4));
    I.ctx = static_cast<float*>(take(MT * kD * 4));
    I.ctx_n = static_cast<float*>(take(MT * kD * 4));
    I.ck = static_cast<float*>(take(MT * KV * 4));
    I.cv = static_cast<float*>(take(MT * KV * 4));
    I.x = static_cast<float*>(take(RB * kD * 4));
    I.xn = static_cast<float*>(take(RB * kD * 4));
    I.xc = static_cast<float*>(take(RB * kD * 4));
    I.tmp = static_cast<float*>(take(RB * kD * 4));
    I.dyn = static_cast<float*>(take(RB * 4 * kGroups * 4));
    I.q = static_cast<float*>(take(RB * kNH * kHD * 4));
    I.qo = static_cast<float*>(take(RB * kNH * kHD * 4));
    I.ao = static_cast<float*>(take(RB * kNH * kHD * 4));
    I.bk = static_cast<float*>(take(RB * KV * 4));
    I.bv = static_cast<float*>(take(RB * KV * 4));
    I.g = static_cast<float*>(take(RB * kFF * 4));
    I.u = static_cast<float*>(take(RB * kFF * 4));
    I.act = static_cast<float*>(take(RB * kFF * 4));
    I.sel_out = static_cast<float*>(take(RD * kRank * 4));
    I.xlast = static_cast<float*>(take(RD * kD * 4));
    I.lg = static_cast<float*>(take(RD * V * 4));
    I.mask_emb = static_cast<float*>(take(kD * 4));
    I.d_tok = static_cast<int*>(take(RB * 4));
    I.d_top_ids = static_cast<int*>(take(RD * kTopK * 4));
    I.d_top_vals = static_cast<float*>(take(RD * kTopK * 4));
    I.d_out_ids = static_cast<int*>(take(RD * 4));

    I.ring_k.resize(static_cast<size_t>(I.nslots) * kLayers);
    I.ring_v.resize(static_cast<size_t>(I.nslots) * kLayers);
    for (int sl = 0; sl < I.nslots; ++sl) {
        for (int l = 0; l < kLayers; ++l) {
            I.ring_k[sl * kLayers + l] = static_cast<uint16_t*>(take(I.ring_bytes_one));
            I.ring_v[sl * kLayers + l] = static_cast<uint16_t*>(take(I.ring_bytes_one));
        }
    }
    I.mask_ready = false;
    reset();
    return cu_ok(cudaDeviceSynchronize(), "dflash2 init sync", err);
}

void Q4Dflash2::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.f32_norms) { cudaFree(I.f32_norms); I.f32_norms = nullptr; }
    if (I.w_buf) { cudaFree(I.w_buf); I.w_buf = nullptr; }
    I.ring_k.clear();
    I.ring_v.clear();
    I.mask_ready = false;
}

void Q4Dflash2::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    for (int sl = 0; sl < I.nslots; ++sl) reset_slot(sl);
    cudaStreamSynchronize(I.s);
}

void Q4Dflash2::reset_slot(int slot) {
    Impl& I = *p_;
    if (!I.arena || slot < 0 || slot >= I.nslots) return;
    for (int l = 0; l < kLayers; ++l) {
        cudaMemsetAsync(I.ring_k[slot * kLayers + l], 0, I.ring_bytes_one, I.s);
        cudaMemsetAsync(I.ring_v[slot * kLayers + l], 0, I.ring_bytes_one, I.s);
    }
}

float* Q4Dflash2::taps_dev() const { return p_ ? p_->taps : nullptr; }
int Q4Dflash2::taps_max_rows() const { return p_ ? p_->max_taps : 0; }
int Q4Dflash2::block_size() const { return kBlock; }
int Q4Dflash2::num_drafts() const { return kDrafts; }
int Q4Dflash2::max_batch() const { return p_ ? p_->max_batch : 1; }
void Q4Dflash2::set_head_rows(int n) { if (p_) p_->head_rows = n; }

bool Q4Dflash2::commit(int slot, int n, int pos0, std::string& err) {
    const int r0 = 0;
    return commit_segments(&slot, &r0, &n, &pos0, 1, err);
}

bool Q4Dflash2::commit_segments(const int* slots, const int* row0, const int* lens, const int* pos0, int nseg, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || nseg <= 0) return true;
    int T = 0;
    for (int i = 0; i < nseg; ++i) {
        if (slots[i] < 0 || slots[i] >= I.nslots) { err = "dflash2 commit_segments: bad slot"; return false; }
        if (lens[i] < 0 || row0[i] < 0 || row0[i] + lens[i] > I.max_taps) { err = "dflash2 commit_segments: row out of range"; return false; }
        T = std::max(T, row0[i] + lens[i]);
    }
    if (T <= 0) return true;
    cudaStream_t s = I.s;
    const size_t KV = static_cast<size_t>(kNKV * kHD);
    bf16_gemv(I.fc, kD, kNTaps * kD, I.taps, T, I.ctx, s);
    k_rms_rows<<<T, 256, 0, s>>>(I.ctx, I.hidden_norm, kD, kEps, I.ctx_n);
    for (int l = 0; l < kLayers; ++l) {
        bf16_gemv(I.L[l].k, kNKV * kHD, kD, I.ctx_n, T, I.ck, s);
        bf16_gemv(I.L[l].v, kNKV * kHD, kD, I.ctx_n, T, I.cv, s);
        for (int i = 0; i < nseg; ++i) {
            if (lens[i] <= 0) continue;
            const size_t off = static_cast<size_t>(row0[i]) * KV;
            k_qk_norm_rope_store<<<dim3(lens[i], kNKV), 64, 0, s>>>(
                nullptr, I.ck + off, I.cv + off, nullptr, I.L[l].k_norm, pos0[i], 0, kNKV, nullptr,
                I.ring_k[slots[i] * kLayers + l], I.ring_v[slots[i] * kLayers + l]);
        }
    }
    return cu_ok(cudaGetLastError(), "dflash2 commit_segments", err);
}

bool Q4Dflash2::draft(int slot, int anchor, int pos, int* drafts_out, std::string& err) {
    return draft_batch(&slot, &anchor, &pos, 1, drafts_out, err);
}

bool Q4Dflash2::draft_batch(const int* slots, const int* anchors, const int* pos0, int nslots, int* drafts_out, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || nslots < 1 || nslots > I.max_batch) { err = "dflash2 draft_batch: bad nslots"; return false; }
    for (int i = 0; i < nslots; ++i) {
        if (slots[i] < 0 || slots[i] >= I.nslots) { err = "dflash2 draft_batch: bad slot"; return false; }
    }
    cudaStream_t s = I.s;
    if (!I.mask_ready) {
        int mid = kMaskId;
        if (!cu_ok(cudaMemcpyAsync(I.d_tok, &mid, sizeof(int), cudaMemcpyHostToDevice, s), "dflash2 mask id", err)) return false;
        L::embed_s8k(I.tgt->embed.p, kD, I.d_tok, 1, I.tmp, s);
        L::fwht128(I.tmp, I.mask_emb, 1, kD, s);
        I.mask_ready = true;
    }
    if (!cu_ok(cudaMemcpyAsync(I.d_tok, anchors, static_cast<size_t>(nslots) * sizeof(int), cudaMemcpyHostToDevice, s), "dflash2 anchor ids", err)) return false;
    L::embed_s8k(I.tgt->embed.p, kD, I.d_tok, nslots, I.tmp, s);
    L::fwht128(I.tmp, I.xn, nslots, kD, s);
    for (int i = 0; i < nslots; ++i) {
        float* xb = I.x + static_cast<size_t>(i) * kBlock * kD;
        cudaMemcpyAsync(xb, I.xn + static_cast<size_t>(i) * kD, kD * sizeof(float), cudaMemcpyDeviceToDevice, s);
        for (int t = 1; t < kBlock; ++t) {
            cudaMemcpyAsync(xb + static_cast<size_t>(t) * kD, I.mask_emb, kD * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
    }

    const int RB = nslots * kBlock;
    const int RD = nslots * kDrafts;
    const int conv_blocks = (RB * kD + 255) / 256;
    const int swi_blocks = (RB * kFF + 255) / 256;
    const size_t AQ = static_cast<size_t>(kNH * kHD);
    const size_t KV = static_cast<size_t>(kNKV * kHD);
    for (int l = 0; l < kLayers; ++l) {
        const auto& Lw = I.L[l];
        // Attention block wrapped by 2-tap group-16 dynamic conv
        k_rms_rows<<<RB, 256, 0, s>>>(I.x, Lw.attn_norm, kD, kEps, I.xn);
        bf16_gemv(Lw.conv_a, 4 * kGroups, kD, I.xn, RB, I.dyn, s);
        k_dyn_conv2<0><<<conv_blocks, 256, 0, s>>>(I.xn, I.dyn, Lw.base_a, I.xc, RB);
        bf16_gemv(Lw.q, kNH * kHD, kD, I.xc, RB, I.q, s);
        bf16_gemv(Lw.k, kNKV * kHD, kD, I.xc, RB, I.bk, s);
        bf16_gemv(Lw.v, kNKV * kHD, kD, I.xc, RB, I.bv, s);
        for (int i = 0; i < nslots; ++i) {
            uint16_t* rk = I.ring_k[slots[i] * kLayers + l];
            uint16_t* rv = I.ring_v[slots[i] * kLayers + l];
            const size_t qoff = static_cast<size_t>(i) * kBlock * AQ;
            const size_t kvoff = static_cast<size_t>(i) * kBlock * KV;
            k_qk_norm_rope_store<<<dim3(kBlock, kNH + kNKV), 64, 0, s>>>(
                I.q + qoff, I.bk + kvoff, I.bv + kvoff, Lw.q_norm, Lw.k_norm, pos0[i], kNH, kNKV, I.qo + qoff, rk, rv);
            k_gqa_window_attn<<<dim3(kNH, kBlock), 128, 0, s>>>(I.qo + qoff, rk, rv, pos0[i], kBlock, I.ao + qoff);
        }
        bf16_gemv(Lw.o, kD, kNH * kHD, I.ao, RB, I.tmp, s);
        k_dyn_conv2<1><<<conv_blocks, 256, 0, s>>>(I.tmp, I.dyn, Lw.base_a, I.x, RB);

        // MLP block wrapped by 2-tap group-16 dynamic conv
        k_rms_rows<<<RB, 256, 0, s>>>(I.x, Lw.post_norm, kD, kEps, I.xn);
        bf16_gemv(Lw.conv_f, 4 * kGroups, kD, I.xn, RB, I.dyn, s);
        k_dyn_conv2<0><<<conv_blocks, 256, 0, s>>>(I.xn, I.dyn, Lw.base_f, I.xc, RB);
        bf16_gemv(Lw.gate, kFF, kD, I.xc, RB, I.g, s);
        bf16_gemv(Lw.up, kFF, kD, I.xc, RB, I.u, s);
        k_swiglu<<<swi_blocks, 256, 0, s>>>(I.g, I.u, RB * kFF, I.act);
        bf16_gemv(Lw.down, kD, kFF, I.act, RB, I.tmp, s);
        k_dyn_conv2<1><<<conv_blocks, 256, 0, s>>>(I.tmp, I.dyn, Lw.base_f, I.x, RB);
    }

    // Final RMSNorm on proposal rows 1..7 of each slot, target lm_head, top-16, bilinear candidate path
    k_rms_draft_rows<<<RD, 256, 0, s>>>(I.x, I.norm, kD, kEps, I.xn);
    L::fwht128(I.xn, I.xlast, RD, kD, s);
    const int V = I.tgt->cfg.V;
    const int V_score = (I.head_rows > 0 && I.head_rows < V && I.tgt->head.qp && I.tgt->head.ep) ? I.head_rows : V;
    if (I.tgt->head.qp && I.tgt->head.ep) {
        gpu::gemv_s8_split(I.tgt->head.qp, I.tgt->head.ep, V_score, I.tgt->head.cols, I.xlast, RD, I.lg, V_score, s);
    } else {
        gemv_dense(I.tgt->head, I.xlast, RD, I.lg, V, s);
    }
    k_topk16_rows<<<RD, 256, 0, s>>>(I.lg, V_score, I.d_top_ids, I.d_top_vals);
    bf16_gemv(I.sel_h, kRank, kD, I.xn, RD, I.sel_out, s);
    k_candidate_path<<<nslots, 256, 0, s>>>(I.d_top_ids, I.d_top_vals, I.sel_out, I.pred, I.succ, I.d_tok, kDrafts, I.d_out_ids);
    if (!cu_ok(cudaMemcpyAsync(drafts_out, I.d_out_ids, static_cast<size_t>(RD) * sizeof(int), cudaMemcpyDeviceToHost, s), "dflash2 drafts D2H", err)) return false;
    return cu_ok(cudaStreamSynchronize(s), "dflash2 draft sync", err);
}

uint64_t Q4Dflash2::bytes() const { return p_ ? (p_->w_bytes + p_->f32_bytes + p_->arena_bytes) : 0; }

std::string Q4Dflash2::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "DFlash2: weights %.0f MiB (bf16), rings+scratch %.0f MiB (%d slots), load %.2f s",
                  (p_->w_bytes + p_->f32_bytes) / 1048576.0, p_->arena_bytes / 1048576.0, p_->nslots, p_->load_s);
    return b;
}

bool dflash2_generate_greedy(Q4Engine& eng, Q4Dflash2& df2, const int* prompt, int P, int gen,
                             std::vector<int>& out, Dflash2Stats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || gen < 1) { err = "dflash2: P >= 1 and gen >= 1"; return false; }
    st = Dflash2Stats();
    out.clear();
    eng.reset();
    df2.reset();
    eng.set_dflash2_taps(df2.taps_dev(), df2.taps_max_rows());
    const int maxt = std::min(eng.opt.max_tokens, df2.taps_max_rows());
    int cur = 0, am[16] = {};
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        if (!df2.commit(0, n, done, err)) return false;
        if (last) cur = am[0];
        done += n;
    }
    const auto t_start = clk::now();
    int dr[16] = {}, win[16] = {};
    const int K = df2.num_drafts();   // 7
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int p0 = eng.pos();
        if (p0 + K + 1 > eng.opt.max_ctx) { err = "dflash2: context full"; return false; }
        const auto t0 = clk::now();
        if (!df2.draft(0, cur, p0, dr, err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = dr[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == dr[a]) ++a;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        if (!df2.commit(0, n_keep, p0, err)) return false;
        const auto t3 = clk::now();
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(dr[j]);
        cur = am[a];
        ++st.rounds;
        st.accepted_sum += a;
        st.draft_ms += ms(t0, t1);
        st.verify_ms += ms(t1, t2);
        st.commit_ms += ms(t2, t3);
    }
    eng.set_dflash2_taps(nullptr, 0);
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
