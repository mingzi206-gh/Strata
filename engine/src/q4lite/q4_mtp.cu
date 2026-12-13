// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"

#include "q4_attn.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
__global__ void clamp_ids_kernel(const int* __restrict__ ids, int limit, int n, int* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = ids[i] < limit ? ids[i] : 0;
}
__global__ void gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int* __restrict__ out) {
    if (threadIdx.x == 0) *out = ids[*idx];
}
__global__ void gather_tokens_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int n, int* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ids[idx[i]];
}
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}

// Coalesced multi-token BF16 GEMV for MTP trunk: out[t][r] = sum_k bf16(W[r][k]) * x[t][k].
// Each warp (32 lanes) owns 1 output row r across up to TB tokens, reading W[r] ONCE per tile of TB tokens via 128-bit uint4 loads (8 BF16 weights/iter).
template <int TB>
__global__ void __launch_bounds__(128) gemv_bf16_vec_k(
    const uint16_t* __restrict__ W, int rows, int K,
    const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * TB;
    if (r >= rows || t0 >= N) return;
    const int nt = (t0 + TB <= N) ? TB : (N - t0);
    const uint4* Wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * K);
    const int K8 = K >> 3;
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 wq = Wr[k8];
        const float w0 = __uint_as_float((wq.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(wq.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((wq.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(wq.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((wq.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(wq.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((wq.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(wq.w & 0xFFFF0000u);
        const int k = k8 << 3;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (t < nt) {
                const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + k);
                const float4 a = xt[0];
                const float4 b = xt[1];
                acc[t] = fmaf(w0, a.x, acc[t]);
                acc[t] = fmaf(w1, a.y, acc[t]);
                acc[t] = fmaf(w2, a.z, acc[t]);
                acc[t] = fmaf(w3, a.w, acc[t]);
                acc[t] = fmaf(w4, b.x, acc[t]);
                acc[t] = fmaf(w5, b.y, acc[t]);
                acc[t] = fmaf(w6, b.z, acc[t]);
                acc[t] = fmaf(w7, b.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (t < nt) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) out[static_cast<size_t>(t0 + t) * rows + r] = v;
        }
    }
}

__global__ void __launch_bounds__(128) gemv_bf16_scalar_k(
    const uint16_t* __restrict__ W, int rows, int K,
    const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (r >= rows || t >= N) return;
    const uint16_t* Wr = W + static_cast<size_t>(r) * K;
    const float* xt = x + static_cast<size_t>(t) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__uint_as_float(static_cast<uint32_t>(Wr[k]) << 16), xt[k], acc);
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) out[static_cast<size_t>(t) * rows + r] = acc;
}

void gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 0 || rows <= 0) return;
    if ((K & 7) == 0) {
        const int gx = (rows + 3) / 4;
        if (N == 1) gemv_bf16_vec_k<1><<<dim3(gx, 1), 128, 0, s>>>(W, rows, K, x, N, out);
        else gemv_bf16_vec_k<4><<<dim3(gx, (N + 3) / 4), 128, 0, s>>>(W, rows, K, x, N, out);
    } else {
        gemv_bf16_scalar_k<<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
    }
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

}  // namespace

struct Q4Mtp::Impl {
    struct Hc { const float* norm = nullptr; const uint16_t *down = nullptr, *up = nullptr, *inject = nullptr; };
    Q4Cfg c;
    int device = 0;
    // weights (norms/gammas fp32, trunk matrices bf16: halves VRAM & HBM bandwidth with zero loss vs on-disk BF16)
    void* warena = nullptr;
    size_t warena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr;
    const uint16_t *fc_emb = nullptr, *fc_hid = nullptr;
    Hc ahc, mhc, fhc;
    const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const uint16_t *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int nslots = 1, slot_max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    std::vector<AttnState> asts;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *R_in = nullptr, *slot_R_last = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    int K = 2;
    bool use_graphs = true;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host (12 GB cards): the drafter keeps its own device copy of the first emb_rows rows (S8_K); other ids embed as id 0 (only the draft quality suffers)
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_dr = nullptr, *d_pn = nullptr, *d_pos = nullptr, *d_report = nullptr;
    int* h_report = nullptr;        // pinned
    cudaGraphExec_t gstep[4] = {nullptr}, gref[17] = {nullptr};
    int gstate_step[4] = {0}, gstate_ref[17] = {0};

    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err);
    bool draft_step(int j, std::string& err);
    bool run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err);

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        gemv_bf16(w.down, c.hc_rank, c.hcD(), hn, n, t, s);
        gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
        gemv_bf16(w.up, c.hcD(), c.hc_rank, t, n, u, s);
        gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        if (inject) gemv_bf16(w.inject, c.hc, c.hcD(), hn, n, raw, s);
    }
    void moe_routed(int n) {
        const int P = n * c.top_k;
        if (n >= 16 && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: one arena (norms/gammas fp32, projection matrices bf16)
    struct ItemF32 { std::string name; int64_t numel; float add; const float** dst; };
    struct ItemBF16 { std::string name; int64_t numel; const uint16_t** dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<ItemF32> items_f32 = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1},
        {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {a + "hc_norm.weight", HD, 0, &I.ahc.norm},
        {m + "hc_norm.weight", HD, 0, &I.mhc.norm},
        {fh + "hc_norm.weight", HD, 0, &I.fhc.norm},
    };
    std::vector<ItemBF16> items_bf16 = {
        {"mtp.fc_embedding.weight", D * D, &I.fc_emb}, {"mtp.fc_hidden.weight", D * D, &I.fc_hid},
        {a + "input_mix_weight_down.weight", R * HD, &I.ahc.down}, {a + "input_mix_weight_up.weight", R * HD, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc * HD, &I.ahc.inject},
        {m + "input_mix_weight_down.weight", R * HD, &I.mhc.down}, {m + "input_mix_weight_up.weight", R * HD, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc * HD, &I.mhc.inject},
        {fh + "input_mix_weight_down.weight", R * HD, &I.fhc.down}, {fh + "input_mix_weight_up.weight", R * HD, &I.fhc.up},
        {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, &I.wq}, {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, &I.wk}, {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, &I.wv},
        {sa + "o_proj.weight", D * c.q_dim(), &I.wo}, {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, &I.w_ix},
        {ml + "gate.weight", int64_t(c.n_exp) * D, &I.router}, {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, &I.sh_u}, {ml + "shared_expert.down_proj.weight", D * c.I_shared, &I.sh_d},
        {ml + "shared_expert_gate.weight", D, &I.sh_gate},
    };
    size_t total = 0;
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    for (const ItemF32& it : items_f32) total += al(static_cast<size_t>(it.numel) * 4);
    for (const ItemBF16& it : items_bf16) total += al(static_cast<size_t>(it.numel) * 2);
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(&I.warena, total), "cudaMalloc (MTP weights)", err)) return false;
    I.warena_bytes = total;
    size_t at = 0;
    std::vector<float> v;
    std::vector<uint16_t> vb16;
    for (const ItemF32& it : items_f32) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    for (const ItemBF16& it : items_bf16) {
        if (!read_vec(f, it.name, it.numel, 0.0f, v, err)) return false;
        vb16.resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) vb16[i] = f32_to_bf16(v[i]);
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, vb16.data(), vb16.size() * 2, cudaMemcpyHostToDevice), "MTP bf16 weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const uint16_t*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(vb16.size() * 2);
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return false;
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return false;
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(tot));
        constexpr size_t kStage = 64ull << 20;
        for (uint64_t done = 0; done < tot; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
            if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
        }
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = static_cast<size_t>(2) * c.I_moe * c.D / 256 * sk_bytes(en.gu_code_id), dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b || en.dn_offset + dn_b > en.body_bytes ||
                en.body_offset + en.body_bytes > tot) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return false;
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
            d.off = cur;
            at[e] = cur;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        std::vector<uint8_t> packed(cur, 0);
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + at[e]);
            for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
            const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            std::memcpy(packed.data() + at[e] + sx, raw.data() + en.body_offset, static_cast<size_t>(en.dn_offset) + dn_b);
        }
        raw.clear();
        raw.shrink_to_fit();
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.sec4), cur), "cudaMalloc (MTP experts)", err) ||
            !cu_ok(cudaMemcpy(I.sec4, packed.data(), cur, cudaMemcpyHostToDevice), "MTP experts H2D", err))
            return false;
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc)), "MTP expert table", err) ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*)), "MTP slab table", err) ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return false;
    }
    cudaDeviceSynchronize();
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p && !target.h_embed) { err = "MTP: the target has no embed_tokens"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    I.tgt = &target;
    I.s = stream;
    I.M = std::max(eo.max_tokens, 16);
    I.max_ctx = (eo.max_ctx + 3) / 4 * 4;
    I.nslots = std::max(1, eo.slots);
    I.slot_max_ctx = I.nslots > 1 ? std::min(I.max_ctx, 32768) : I.max_ctx;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD(), S = static_cast<size_t>(I.nslots);
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t fl[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                         M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                         M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D, S * static_cast<size_t>(c.V), S * D};
    float** fp[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                    &I.shy, &I.sg, &I.gu, &I.act, &I.ye, &I.lg, &I.xlast};
    static_assert(sizeof(fl) / sizeof(fl[0]) == sizeof(fp) / sizeof(fp[0]), "scratch table");
    size_t total = al(M * 4) * 2 + al(M * c.top_k * 4);   // d_ids, d_arg, ridx
    for (size_t n : fl) total += al(n * 4);
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx)), ast_b = al(attn_state_bytes(I.as, I.max_ctx));
    const size_t ast_slot_b = I.nslots > 1 ? al(attn_state_bytes(I.as, I.slot_max_ctx)) : 0;
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    total += asc_b + ast_b + static_cast<size_t>(I.nslots - 1) * ast_slot_b + win_b + vb_b + al(S * HD * 4) + al(M * HD * 4) + al(S * HD * 4) + al(64 * 4);
    if (!cu_ok(cudaMalloc(&I.arena, total), "cudaMalloc (MTP scratch + KV)", err)) return false;
    if (!cu_ok(cudaMemset(I.arena, 0, total), "cudaMemset (MTP scratch + KV)", err)) return false;
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take(asc_b), I.asc)) { err = "MTP attn scratch"; return false; }
    if (!attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast)) { err = "MTP attn state"; return false; }
    I.asts.resize(I.nslots);
    I.asts[0] = I.ast;
    for (int k = 1; k < I.nslots; ++k)
        if (!attn_state_assign(I.as, I.slot_max_ctx, take(ast_slot_b), I.asts[k])) { err = "MTP attn state (slot)"; return false; }
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return false; }
    I.Rsel = static_cast<float*>(take(S * HD * 4));
    I.R_in = static_cast<float*>(take(M * HD * 4));
    I.slot_R_last = static_cast<float*>(take(S * HD * 4));
    {
        int* ip = static_cast<int*>(take(64 * 4));
        I.d_dr = ip; I.d_pn = ip + 8; I.d_pos = ip + 16; I.d_report = ip + 24;
    }
    if (!I.h_report && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 16 * sizeof(int)), "MTP pinned report", err)) return false;
    if (!target.embed.p) {
        const int rows = std::min(c.V, 65536);
        const size_t rb = static_cast<size_t>(c.D / 256) * 262;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows) * rb), "MTP embedding rows", err) ||
            !cu_ok(cudaMemcpy(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int)), "MTP ids", err))
            return false;
        I.emb_rows = rows;
    }
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return false; }
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return false; }
    I.have_gw = true;
    reset();
    return cu_ok(cudaDeviceSynchronize(), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    for (cudaGraphExec_t& g : I.gstep) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int& v : I.gstate_step) v = 0;
    for (int& v : I.gstate_ref) v = 0;
    if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
    if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
    if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
    if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
    I.emb_rows = 0;
    if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
    I.use_screen = false;
    I.screen_rows = 0;
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.warena) { cudaFree(I.warena); I.warena = nullptr; }
    if (I.sec4) { cudaFree(I.sec4); I.sec4 = nullptr; }
    if (I.d_experts) { cudaFree(I.d_experts); I.d_experts = nullptr; }
    if (I.slab_tab) { cudaFree(I.slab_tab); I.slab_tab = nullptr; }
    I.last_n = 0;
}

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    for (int k = 0; k < I.nslots; ++k) attn_state_reset(I.as, I.asts[k], I.s);
    cudaStreamSynchronize(I.s);
    I.last_n = 0;
}

int Q4Mtp::slots() const { return p_ ? p_->nslots : 1; }
int Q4Mtp::slot_max_ctx() const { return p_ ? p_->slot_max_ctx : 0; }
void Q4Mtp::reset_slot(int k) {
    Impl& I = *p_;
    if (!I.arena || k < 0 || k >= I.nslots) return;
    attn_state_reset(I.as, I.asts[k], I.s);
}
bool Q4Mtp::save_slot_stream(int k, const float* d_R_row, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || k < 0 || k >= I.nslots) { err = "MTP save_slot_stream: invalid slot"; return false; }
    const size_t HD = static_cast<size_t>(I.c.hcD());
    return cu_ok(cudaMemcpyAsync(I.slot_R_last + static_cast<size_t>(k) * HD, d_R_row, HD * sizeof(float), cudaMemcpyDeviceToDevice, I.s), "MTP save_slot_stream", err);
}
const float* Q4Mtp::slot_stream(int k) const {
    const Impl& I = *p_;
    return (I.arena && k >= 0 && k < I.nslots) ? (I.slot_R_last + static_cast<size_t>(k) * I.c.hcD()) : nullptr;
}
const float* Q4Mtp::selected_streams() const { return p_ ? p_->Rsel : nullptr; }

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->expert_bytes + p_->arena_bytes; }
std::string Q4Mtp::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (bf16), experts %.0f MiB, scratch + KV %.0f MiB, load %.1f s", p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0,
                  p_->load_seconds);
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller (draft steps: the indexer tail is not advanced)
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(ids_dev, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    L::fwht128(E, Ex, n, D, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    gemv_bf16(fc_emb, D, D, en, n, e2, s);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2
    sec("embed_fc_emb");
    rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    gemv_bf16(fc_hid, D, D, HN, n * c.hc, H2, s);
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x);
    sec("hc_attn");
    gemv_bf16(wq, 2 * c.q_dim(), D, x, n, pq, s);
    gemv_bf16(wk, c.kv_dim(), D, x, n, pk, s);
    gemv_bf16(wv, c.kv_dim(), D, x, n, pv, s);
    gemv_bf16(w_ix, as.ix_width(), D, x, n, pix, s);
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else {
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err)) return false;
        if (mode == 2 && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err)) return false;
    }
    sec("attn_run");
    gemv_bf16(wo, D, c.q_dim(), po, n, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x);
    sec("hc_mlp");
    gemv_bf16(router, c.n_exp, D, x, n, rlog, s);
    gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
    gemv_bf16(sh_g, c.I_shared, D, x, n, shg, s);
    gemv_bf16(sh_u, c.I_shared, D, x, n, shu, s);
    swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(shg, shu, n * c.I_shared, sha);
    gemv_bf16(sh_d, D, c.I_shared, sha, n, shy, s);
    gemv_bf16(sh_gate, 1, D, x, n, sg, s);
    sec("router_shared");
    L::fwht128(x, xr, n, D, s);
    moe_routed(n);
    sec("moe_routed");
    gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x);
        L::fwht128(x, xlast, 1, D, s);
        if (use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, d_tok_out);
        } else if (head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            // draft head over the first head_rows token ids only (the packed S8_K rows are contiguous): the lm_head read is the biggest part of a drafter pass
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
        }
    }
    return true;
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++I.prof_calls;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, n * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok && !cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

bool Q4Mtp::step_segments(const int* slots_of, const float* d_R, const int* src_row0, const int* toks, const int* lens, const int* pos0, int B, int* next_toks, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step_segments before init"; return false; }
    if (B < 1 || B > I.nslots) { err = "MTP step_segments: B out of range"; return false; }
    int n = 0;
    std::vector<int> row0(B);
    for (int j = 0; j < B; ++j) {
        const int k = slots_of[j];
        if (k < 0 || k >= I.nslots) { err = "MTP step_segments: slot out of range"; return false; }
        if (lens[j] < 1) { err = "MTP step_segments: empty segment"; return false; }
        const int lim = (k == 0 ? I.max_ctx : I.slot_max_ctx);
        if (pos0[j] < 0 || pos0[j] + lens[j] > lim) { err = "MTP step_segments: context full in slot " + std::to_string(k); return false; }
        row0[j] = n;
        n += lens[j];
    }
    if (n > I.M) { err = "MTP step_segments: total tokens " + std::to_string(n) + " > M " + std::to_string(I.M); return false; }
    const Q4Cfg& c = I.c;
    cudaStream_t s = I.s;
    const int D = c.D, HD = c.hcD();
    const float* d_R_use = d_R;
    if (src_row0) {
        for (int j = 0; j < B; ++j) {
            if (!cu_ok(cudaMemcpyAsync(I.R_in + static_cast<size_t>(row0[j]) * HD, d_R + static_cast<size_t>(src_row0[j]) * HD,
                                       static_cast<size_t>(lens[j]) * HD * sizeof(float), cudaMemcpyDeviceToDevice, s),
                       "MTP gather R", err))
                return false;
        }
        d_R_use = I.R_in;
    }
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, s), "MTP seg ids H2D", err)) return false;
    if (I.emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(I.d_ids, I.emb_rows, n, I.d_embids);
        L::embed_s8k(I.emb_dev, D, I.d_embids, n, I.E, s);
    } else {
        L::embed_s8k(I.tgt->embed.p, D, I.d_ids, n, I.E, s);
    }
    L::fwht128(I.E, I.Ex, n, D, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(I.Ex, I.emb_n1, D, c.eps, I.en);
    gemv_bf16(I.fc_emb, D, D, I.en, n, I.e2, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(d_R_use, I.hid_n1, HD, c.eps, I.HN);
    gemv_bf16(I.fc_hid, D, D, I.HN, n * c.hc, I.H2, s);
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(I.H2, I.e2, c.hc, D, I.Rm);
    I.hc_read(I.ahc, I.Rm, n, true, I.x);
    gemv_bf16(I.wq, 2 * c.q_dim(), D, I.x, n, I.pq, s);
    gemv_bf16(I.wk, c.kv_dim(), D, I.x, n, I.pk, s);
    gemv_bf16(I.wv, c.kv_dim(), D, I.x, n, I.pv, s);
    gemv_bf16(I.w_ix, I.as.ix_width(), D, I.x, n, I.pix, s);
    for (int j = 0; j < B; ++j) {
        const size_t r = static_cast<size_t>(row0[j]);
        if (!attn_run(I.as, I.aw, I.asts[slots_of[j]], I.asc, I.pq + r * 2 * c.q_dim(), I.pk + r * c.kv_dim(), I.pv + r * c.kv_dim(), I.pix + r * I.as.ix_width(),
                      lens[j], pos0[j], I.po + r * c.q_dim(), s, err, I.aopt, nullptr))
            return false;
    }
    gemv_bf16(I.wo, D, c.q_dim(), I.po, n, I.y, s);
    gpu::hc_inject(I.Rm, I.y, I.raw, n, c.hc, D, s);
    I.hc_read(I.mhc, I.Rm, n, true, I.x);
    gemv_bf16(I.router, c.n_exp, D, I.x, n, I.rlog, s);
    gpu::route_topk(I.rlog, n, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, s);
    gemv_bf16(I.sh_g, c.I_shared, D, I.x, n, I.shg, s);
    gemv_bf16(I.sh_u, c.I_shared, D, I.x, n, I.shu, s);
    swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(I.shg, I.shu, n * c.I_shared, I.sha);
    gemv_bf16(I.sh_d, D, c.I_shared, I.sha, n, I.shy, s);
    gemv_bf16(I.sh_gate, 1, D, I.x, n, I.sg, s);
    L::fwht128(I.x, I.xr, n, D, s);
    I.moe_routed(n);
    gpu::moe_merge(I.ye, I.rw, I.shy, I.sg, n, c.top_k, D, I.y, s);
    gpu::hc_inject(I.Rm, I.y, I.raw, n, c.hc, D, s);
    I.last_n = n;
    if (next_toks) {
        for (int j = 0; j < B; ++j) {
            const int last_r = row0[j] + lens[j] - 1;
            if (!cu_ok(cudaMemcpyAsync(I.Rsel + static_cast<size_t>(j) * HD, I.Rm + static_cast<size_t>(last_r) * HD,
                                       static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, s),
                       "MTP Rsel copy", err))
                return false;
        }
        I.hc_read(I.fhc, I.Rsel, B, false, I.x);
        L::fwht128(I.x, I.xlast, B, D, s);
        if (I.use_screen && I.screen_rows > 0) {
            gemv_dense(I.screen, I.xlast, B, I.lg, I.screen_rows, s);
            gpu::argmax_rows_q4(I.lg, B, I.screen_rows, I.d_screen_idx, 2048, s);
            gather_tokens_kernel<<<1, 64, 0, s>>>(I.d_screen_ids, I.d_screen_idx, B, I.d_arg);
        } else if (I.head_rows > 0 && I.head_rows < c.V && I.tgt->head.qp && I.tgt->head.ep) {
            gpu::gemv_s8_split(I.tgt->head.qp, I.tgt->head.ep, I.head_rows, I.tgt->head.cols, I.xlast, B, I.lg, I.head_rows, s);
            gpu::argmax_rows_q4(I.lg, B, I.head_rows, I.d_arg, 2048, s);
        } else {
            gemv_dense(I.tgt->head, I.xlast, B, I.lg, c.V, s);
            gpu::argmax_rows_q4(I.lg, B, c.V, I.d_arg, 2048, s);
        }
        if (!cu_ok(cudaMemcpyAsync(next_toks, I.d_arg, static_cast<size_t>(B) * sizeof(int), cudaMemcpyDeviceToHost, s), "MTP seg argmax D2H", err)) return false;
        return cu_ok(cudaStreamSynchronize(s), "MTP step_segments", err);
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
void Q4Mtp::set_graphs(bool on) { p_->use_graphs = on; }
void Q4Mtp::set_head_rows(int n) { p_->head_rows = n; }
int Q4Mtp::head_rows() const { return p_ ? p_->head_rows : 0; }

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    const int rows = static_cast<int>(ti->bytes / 4);
    if (static_cast<uint64_t>(rows) * (I.c.D / 256) * sk_bytes(4) != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_ids), raw.size()), "screen ids", err) || !cu_ok(cudaMemcpy(I.d_screen_ids, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen ids H2D", err) ||
        !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_idx), 256 * sizeof(int)), "screen idx", err))
        return false;
    if (!f.read_tensor(*th, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(&I.screen_buf, raw.size()), "screen head", err) || !cu_ok(cudaMemcpy(I.screen_buf, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen head H2D", err)) return false;
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    return true;
}

bool Q4Mtp::spec_init(int K, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::spec_init before init"; return false; }
    if (K < 1 || K > 3) { err = "spec_init: 1 <= K <= 3"; return false; }
    I.K = K;
    return true;
}

// d1 (host) is the first draft of the next window whose first position is pn; chains the draft steps 2..K from the drafter's Rsel.  drafts[0..K-1] out.
bool Q4Mtp::spec_prime(int pn, int d1, int* drafts, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    const int hp[2] = {pn, d1};
    if (!cu_ok(cudaMemcpyAsync(I.d_pn, &hp[0], sizeof(int), cudaMemcpyHostToDevice, s), "pn H2D", err) || !cu_ok(cudaMemcpyAsync(I.d_dr, &hp[1], sizeof(int), cudaMemcpyHostToDevice, s), "d1 H2D", err))
        return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(I.d_pn, I.d_pn, I.d_dr, I.d_report, s);   // (keep / am slots unused here)
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 16 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec_prime", err)) return false;
    for (int j = 0; j < I.K; ++j) drafts[j] = I.h_report[5 + j];
    return true;
}

// draft step j (1-based, j >= 1): Rsel + the token d_dr[j - 1] at position (next window start) - 1 + j -> d_dr[j]; graph-captured after one eager call
bool Q4Mtp::Impl::draft_step(int j, std::string& err) {
    auto launch = [&](cudaStream_t st) -> bool {
        gpu::scalar_sum(d_pos, d_pn, nullptr, j - 1, st);
        attn_win_set_pos_dev(as, win, d_pos, 0, 1, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        return body(1, Rsel, d_dr + (j - 1), 1, 0, nullptr, d_dr + j, nosec, err);
    };
    return run_graph(gstep[j], gstate_step[j], launch, err);
}

bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err) {
    if (state == 0 || !use_graphs) {   // first call: eagerly (kernel warm-up)
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

// after eng.spec_launch(window of N = K + 1 tokens): the refresh window with the TRUE residuals of the kept rows (the drafter's KV; draft 1 of the next round from its last
// row), the draft steps 2..K, and the report [keep, argmax rows, drafts] -> rep[16] (host, one sync)
bool Q4Mtp::spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    if (N < 2 || N > 16) { err = "spec: window size out of range (" + std::to_string(N) + ")"; return false; }
    auto refresh = [&](cudaStream_t st) -> bool {
        gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
        attn_win_set_pos_dev(I.as, I.win, sd.p0, 0, N, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    if (!I.run_graph(I.gref[N], I.gstate_ref[N], refresh, err)) return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_report, s);
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 16 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec round", err)) return false;
    std::memcpy(rep, I.h_report, 16 * sizeof(int));
    return true;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d) {
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

void make_dist_topk(const int* ids, const float* vals, int k, const SpecSampling& q, Dist& d) {
    if (q.temperature <= 0.0f) {
        d.n = 1; d.idx[0] = ids[0]; d.pr[0] = 1.0;
        return;
    }
    int n = 0;
    double z = 0;
    const double m = static_cast<double>(vals[0]);
    for (int i = 0; i < k; ++i) {
        if (ids[i] < 0) break;
        d.idx[n] = ids[i];
        d.pr[n] = std::exp((static_cast<double>(vals[i]) - m) / q.temperature);
        z += d.pr[n];
        ++n;
    }
    if (n == 0) { d.n = 1; d.idx[0] = 0; d.pr[0] = 1.0; return; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) {
        for (int i = 0; i < cut; ++i) {
            acc += d.pr[i] / z;
            if (acc >= q.top_p) { cut = i + 1; break; }
        }
    }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}
}  // namespace


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m, int K) : eng_(e), mtp_(m), K_(K) {}

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
}

void SpecDecoder::resume_at(int start) {
    // the drafter's KV pool keeps the old rows of positions < start (dense attention reads them); a gap (a few plain-decoded tokens) only costs draft quality, so nothing is cleared
    if (start == 0) reset();
    else mtp_pos_ = start;
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = first_tok;
    int d1 = 0;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, &d1, err)) return false;
    mtp_pos_ = done + n;
    if (!mtp_.spec_init(K_, err)) return false;
    return mtp_.spec_prime(eng_.pos(), d1, dr_, err);
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                         const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int K = K_, V = eng_.vocab();
    const bool sampled = force_host || sp.temperature > 0.0f || sp.has_penalty();
    static const bool topk_on = [] {
        const char* e = std::getenv("STRATA_Q4_MTP_TOPK");
        return !(e && e[0] == '0');
    }();
    static const bool adaptive_on = [] {
        const char* e = std::getenv("STRATA_Q4_MTP_ADAPTIVE");
        return !(e && e[0] == '0');
    }();
    static const bool suffix_on = [] {
        const char* e = std::getenv("STRATA_Q4_MTP_SUFFIX");
        return !(e && e[0] == '0');
    }();
    auto find_suffix_draft = [](const std::vector<int>& h, int max_k, int min_ng, int* out_dr, int& out_ng) -> int {
        const int n = static_cast<int>(h.size());
        if (n < 12 || max_k < 5) return 0;
        const int scan_lo = std::max(0, n - 16384);
        const int last_tok = h[n - 1];
        for (int ng = 8; ng >= min_ng; --ng) {
            if (n < ng + 5) continue;
            for (int p = n - 2; p >= scan_lo + ng - 1; --p) {
                if (h[p] != last_tok) continue;
                bool ok = true;
                for (int j = 1; j < ng; ++j) {
                    if (h[p - j] != h[n - 1 - j]) { ok = false; break; }
                }
                if (ok) {
                    const int avail = std::min(max_k, (n - 1) - p);
                    if (avail >= 5) {
                        for (int j = 0; j < avail; ++j) out_dr[j] = h[p + 1 + j];
                        out_ng = ng;
                        return avail;
                    }
                }
            }
        }
        return 0;
    };
    const int gpu_topk = (sampled && topk_on && !sp.has_penalty() && sp.temperature > 0.0f)
                             ? std::min(std::max(1, sp.top_k), 64)
                             : 0;
    const int vocab_cap = (mtp_.head_rows() > 0 && mtp_.head_rows() < V) ? mtp_.head_rows() : V;
    end = DecodeEnd::Done;
    if (!eng_.window_ok(K + 1)) { end = DecodeEnd::NeedPlain; return true; }
    int win[16], rep[16], sdr[16];
    int top_ids[16 * 64];
    float top_vals[16 * 64];
    std::vector<float> win_lg, copy, plain_lg;
    std::vector<int> scratch, hist;
    if (sampled && gpu_topk == 0) win_lg.resize(static_cast<size_t>(K + 1) * V);
    Dist dist;
    double acc_ema = 1.4;
    int low_streak = 0;
    int oov_streak = 0;
    int plain_left = 0;
    int plain_budget = 24;
    int ascii_streak = 0;
    bool just_probed = false;
    int suffix_cool = 0;
    while (made < limit) {
        if (cancelled && cancelled()) { end = DecodeEnd::Cancel; return true; }
        // Suffix Burst: zero-cost n-gram lookup over prompt + history.
        // Only activate when sampled (temp > 0 / penalties) or during low-hit / Chinese bypass so high-hit greedy code stays on fast N=3 BF16 MTP (~55 tok/s).
        int k_use = K;
        bool from_suffix = false;
        const bool suffix_eligible = sampled || plain_left > 0 || oov_streak >= 1 || acc_ema < 1.00;
        if (suffix_on && suffix_eligible && suffix_cool == 0) {
            const int room_k = std::min(9, std::min(eng_.opt.max_ctx - eng_.pos() - 1, limit - made - 1));
            if (room_k >= 5) {
                const int min_ng = (plain_left > 0 || acc_ema < 1.1) ? 5 : 6;
                int matched_ng = 0;
                const int avail = find_suffix_draft(seq, room_k, min_ng, sdr, matched_ng);
                if (avail >= 9 && matched_ng >= 7 && eng_.window_ok(10)) { k_use = 9; from_suffix = true; }
                else if (avail >= 5 && eng_.window_ok(6)) { k_use = 5; from_suffix = true; }
            }
        }
        if (!from_suffix && adaptive_on && plain_left > 0) {
            if (eng_.pos() + 1 > eng_.opt.max_ctx) { end = DecodeEnd::NeedPlain; return true; }
            int nxt = -1;
            if (!sampled) {
                if (!eng_.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            } else if (gpu_topk > 0) {
                if (!eng_.forward_topk(&seq.back(), 1, gpu_topk, top_ids, top_vals, err)) return false;
                if (std::isfinite(top_vals[0]) && top_ids[0] >= 0) {
                    make_dist_topk(top_ids, top_vals, gpu_topk, sp, dist);
                    nxt = dist.draw(rng);
                } else {
                    if (!eng_.spec_logits(plain_lg.empty() ? (plain_lg.resize(V), plain_lg.data()) : plain_lg.data(), 1, err)) return false;
                    make_dist(plain_lg.data(), V, sp, seq, copy, scratch, dist);
                    nxt = dist.draw(rng);
                }
            } else {
                if (!eng_.forward(&seq.back(), 1, 1, &plain_lg, err)) return false;
                make_dist(plain_lg.data(), V, sp, seq, copy, scratch, dist);
                nxt = dist.draw(rng);
            }
            seq.push_back(nxt);
            ++made;
            if (!emit(nxt)) { end = DecodeEnd::Stopped; return true; }
            if (made >= limit) break;
            if (suffix_cool > 0) --suffix_cool;
            // Qwen4 vocab has 0 CJK below 95726; all tokens < vocab_cap (65536) are MTP-draftable non-CJK (ASCII/code/punct),
            // while rare English/Python identifiers in [65536, 95725] should not reset the streak. Only CJK (>= 95726) resets it.
            // Exiting after 8 consecutive draftable tokens lets code blocks snap back to ~50+ tok/s MTP immediately after Chinese comments/prose.
            if (nxt >= 0 && nxt < vocab_cap) {
                if (++ascii_streak >= 8) plain_left = 1;
            } else if (nxt >= 95726) {
                ascii_streak = 0;
            }
            if (--plain_left == 0) {
                if (eng_.pos() + K + 1 <= eng_.opt.max_ctx && limit - made >= K + 1) {
                    int d1 = 0;
                    if (!mtp_.step(eng_.streams_dev(), &nxt, 1, eng_.pos() - 1, &d1, err)) return false;
                    mtp_pos_ = eng_.pos();
                    if (!mtp_.spec_prime(eng_.pos(), d1, dr_, err)) return false;
                    just_probed = true;
                }
            }
            continue;
        }
        const int N_use = k_use + 1;
        if (eng_.pos() + N_use > eng_.opt.max_ctx || limit - made < N_use) { end = DecodeEnd::NeedPlain; return true; }   // no room, or a window could produce tokens beyond the limit (they would be fed for nothing)
        const auto t0 = clk::now();
        win[0] = seq.back();   // the pending token: emitted and counted, not yet fed
        for (int j = 0; j < k_use; ++j) win[1 + j] = from_suffix ? sdr[j] : dr_[j];
        int keep = 1, next_tok = -1;
        if (!sampled) {
            if (!eng_.spec_launch(win, N_use, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N_use, rep, err)) return false;
            keep = rep[0];
            if (keep < 1 || keep > N_use) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
            next_tok = rep[8];   // am[keep - 1] packed by pack_report_kernel for any N <= 16
            if (st) {
                for (int j = 0; j <= std::min(keep - 1, k_use - 1); ++j) st->tried[std::min(j, 3)]++;
                for (int j = 0; j < keep - 1; ++j) st->accepted[std::min(j, 3)]++;
            }
        } else {
            if (!eng_.spec_launch(win, N_use, err, true)) return false;
            bool used_topk = false;
            if (gpu_topk > 0) {
                if (!eng_.spec_topk(N_use, gpu_topk, top_ids, top_vals, err)) return false;
                bool ok_finite = true;
                for (int j = 0; j < N_use; ++j) {
                    if (!std::isfinite(top_vals[j * gpu_topk]) || top_ids[j * gpu_topk] < 0) { ok_finite = false; break; }
                }
                if (ok_finite) {
                    used_topk = true;
                    for (int j = 0; j < k_use; ++j) {
                        make_dist_topk(top_ids + j * gpu_topk, top_vals + j * gpu_topk, gpu_topk, sp, dist);
                        const int d = win[1 + j];
                        if (st) st->tried[std::min(j, 3)]++;
                        const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                        if (u < dist.prob_of(d)) {
                            if (st) st->accepted[std::min(j, 3)]++;
                            ++keep;
                            continue;
                        }
                        next_tok = dist.draw(rng, d);
                        break;
                    }
                    if (next_tok < 0) {
                        make_dist_topk(top_ids + k_use * gpu_topk, top_vals + k_use * gpu_topk, gpu_topk, sp, dist);
                        next_tok = dist.draw(rng);
                    }
                }
            }
            if (!used_topk) {
                if (win_lg.size() < static_cast<size_t>(N_use) * V) win_lg.resize(static_cast<size_t>(N_use) * V);
                if (!eng_.spec_logits(win_lg.data(), N_use, err)) return false;
                // lossless acceptance of the greedy drafts (point-mass proposals): draft d at row j is kept with probability p_j(d); a rejection draws from p_j without d; all kept: a bonus from row k_use
                hist = seq;   // penalties see the tokens up to the row's input
                for (int j = 0; j < k_use; ++j) {
                    make_dist(win_lg.data() + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
                    const int d = win[1 + j];
                    if (st) st->tried[std::min(j, 3)]++;
                    const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    if (u < dist.prob_of(d)) {
                        if (st) st->accepted[std::min(j, 3)]++;
                        ++keep;
                        hist.push_back(d);
                        continue;
                    }
                    next_tok = dist.draw(rng, d);
                    break;
                }
                if (next_tok < 0) {
                    make_dist(win_lg.data() + static_cast<size_t>(k_use) * V, V, sp, hist, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                }
            }
            if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N_use, rep, err)) return false;
        }
        eng_.spec_finish(keep);
        mtp_pos_ = eng_.pos();
        for (int j = 0; j < K; ++j) dr_[j] = rep[5 + j];
        if (st) { ++st->rounds; st->verify_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }
        // the tokens of this round: the kept drafts, then the new pending one.  All of them are fed / pending in the engine (so they go to seq), emission stops at the limit or when emit says so.
        int produced[16], np = 0;
        for (int j = 0; j < keep - 1; ++j) produced[np++] = win[1 + j];
        produced[np++] = next_tok;
        for (int i = 0; i < np; ++i) seq.push_back(produced[i]);
        bool stop = false;
        for (int i = 0; i < np; ++i)
            if (!stop && made < limit) {
                ++made;
                if (!emit(produced[i])) stop = true;
            }
        if (stop) { end = DecodeEnd::Stopped; return true; }
        if (from_suffix) {
            suffix_cool = (keep <= 2) ? 4 : 0;
        } else {
            if (suffix_cool > 0) --suffix_cool;
            if (adaptive_on && made < limit) {
                const int acc = keep - 1;
                acc_ema = 0.65 * acc_ema + 0.35 * static_cast<double>(acc);
                // Qwen4 vocab has 0 CJK below 95726 (all 55,328 CJK tokens live >= 95726), while 64,794 pure-ASCII tokens live in [65536, 95725].
                const bool cjk_oov_miss = (keep == 1 && next_tok >= vocab_cap && next_tok >= 95726);
                if (just_probed) {
                    just_probed = false;
                    if (keep == 1) {
                        plain_budget = std::min(64, plain_budget * 2);
                        plain_left = plain_budget;
                        low_streak = 0;
                        oov_streak = 0;
                        ascii_streak = 0;
                    } else if (keep >= K + 1) {
                        // Full draft acceptance (e.g. code/English resumed): reset bypass state cleanly.
                        plain_budget = 24;
                        acc_ema = 1.4;
                        low_streak = 0;
                        oov_streak = 0;
                    } else if (next_tok >= 95726) {
                        // Marginal probe landing back on CJK: keep on 1-round probation.
                        acc_ema = std::min(acc_ema, 0.70);
                        low_streak = 3;
                        oov_streak = 1;
                    } else {
                        // Marginal probe on non-CJK code right after KV gap: give MTP a few rounds to warm up.
                        plain_budget = 24;
                        acc_ema = std::max(acc_ema, 0.95);
                        low_streak = 1;
                        oov_streak = 0;
                    }
                } else {
                    if (cjk_oov_miss) ++oov_streak;
                    else oov_streak = 0;
                    if (acc_ema < 0.72) ++low_streak;
                    else low_streak = 0;
                    if (oov_streak >= 3 || low_streak >= 4) {
                        plain_left = plain_budget;
                        low_streak = 0;
                        oov_streak = 0;
                        ascii_streak = 0;
                    }
                }
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loops
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[4] = {0, 0, 0, 0}, am[16];
    if (graphs && eng.window_ok(K + 1)) {
        SpecDecoder dec(eng, mtp, K);
        for (int done = 0; done < P;) {
            const int n = std::min(maxt, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
            if (last) {
                cur = am[0];
                if (!dec.start(prompt + done, n, done, cur, err)) return false;
            } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
                return false;
            }
            done += n;
        }
        const auto t_start = clk::now();
        std::vector<int> seq(prompt, prompt + P);
        seq.push_back(cur);
        out.push_back(cur);
        int made = 1;
        std::mt19937_64 rng(1);
        SpecDecoder::DecodeEnd end;
        if (!dec.decode(seq, made, gen, SpecSampling(), rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
        while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
            int nxt = -1;
            if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            seq.push_back(nxt);
            out.push_back(nxt);
            ++made;
        }
        st.emitted = static_cast<long>(out.size());
        st.total_ms = ms(t_start, clk::now());
        return true;
    }
    // eager cycle (forward_spec / spec_commit, the drafter steps on the host): the reference for the graph one
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        std::vector<int> nt(n);
        for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
        nt[n - 1] = last ? am[0] : prompt[done + n];
        if (last) cur = am[0];
        if (!mtp.step(eng.streams_dev(), nt.data(), n, done, last ? &d[0] : nullptr, err)) return false;
        done += n;
    }
    const auto t_start = clk::now();
    int win[16];
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int q = eng.pos() - 1;   // the last fed position; d[0] was drafted from (R_q, cur)
        if (eng.pos() + K + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        const auto t0 = clk::now();
        for (int j = 1; j < K; ++j)
            if (!mtp.step(mtp.last_stream(), &d[j - 1], 1, q + j, &d[j], err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = d[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == d[a]) ++a;
        for (int j = 0; j <= std::min(a, K - 1); ++j) st.tried[j]++;
        for (int j = 0; j < a; ++j) st.accepted[j]++;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(d[j]);
        cur = am[a];
        ++st.rounds;
        if (static_cast<int>(out.size()) >= gen) { st.verify_ms += ms(t1, t2); st.mtp_ms += ms(t0, t1); break; }
        // refresh the drafter's KV with the TRUE residuals of the kept rows and draft step 1 of the next round from the last of them
        int nt[16];
        for (int i = 0; i + 1 < n_keep; ++i) nt[i] = win[i + 1];
        nt[n_keep - 1] = cur;
        if (!mtp.step(eng.streams_dev(), nt, n_keep, q + 1, &d[0], err)) return false;
        const auto t3 = clk::now();
        st.mtp_ms += ms(t0, t1) + ms(t2, t3);
        st.verify_ms += ms(t1, t2);
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    if (!eng.window_ok(K + 1)) { err = "spec sampling needs the window graphs"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int V = eng.vocab();
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::vector<int> seq(prompt, prompt + P), scratch;
    std::vector<float> lg, copy;
    const int maxt = eng.opt.max_tokens;
    SpecDecoder dec(eng, mtp, K);
    dec.force_host = true;
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) return false;
        if (last) {
            make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
            cur = dist.draw(rng);
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    seq.push_back(cur);
    out.push_back(cur);
    int made = 1;
    SpecDecoder::DecodeEnd end;
    if (!dec.decode(seq, made, gen, sp, rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
        make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
        const int nxt = dist.draw(rng);
        seq.push_back(nxt);
        out.push_back(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
