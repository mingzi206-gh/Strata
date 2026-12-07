// src/q4lite/q4_dflash2.hpp - DFlash2 5-layer parallel block drafter (RadixArk/Qwen4-35B-A3B-Dflash2) for Q4Engine.
//
// Taps target layers [19, 23, 27, 31, 35] (captured right after the next layer's attn_hc read, i.e. layers 20, 24, 28, 32, 36),
// maintains per-slot sliding-window (2048) BF16 KV rings (only ~10.5 MiB/slot), and drafts 7 coherent tokens in one parallel
// forward pass via 2-tap group-16 dynamic convolutions + rank-256 bilinear candidate path selector.
#pragma once

#include "q4_engine.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4lite {

struct Dflash2Stats {
    int block_size = 8;
    long rounds = 0;
    long emitted = 0;
    long accepted_sum = 0;   // total accepted draft tokens (excluding anchor's bonus/correction)
    double verify_ms = 0, commit_ms = 0, draft_ms = 0, total_ms = 0;
};

class Q4Dflash2 {
public:
    Q4Dflash2();
    ~Q4Dflash2();
    Q4Dflash2(const Q4Dflash2&) = delete;
    Q4Dflash2& operator=(const Q4Dflash2&) = delete;

    // Load RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors (82 BF16 tensors) onto device.
    bool load(const std::string& safetensors_path, int device, std::string& err);
    // Allocate per-slot KV rings (eo.slots), tap buffer, and block scratch; binds target embed & lm_head.
    bool init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err);
    void destroy();
    void reset();
    void reset_slot(int slot);

    // Tap buffer [max_tokens][5 * 2048] fp32 on device for Q4Engine::set_dflash2_taps().
    float* taps_dev() const;
    int taps_max_rows() const;
    int block_size() const;     // 8
    int num_drafts() const;     // 7
    int max_batch() const;      // up to 4 concurrent slots in draft_batch
    void set_head_rows(int n);  // cap lm_head rows for drafting (default 65536, 0 = full vocab)

    // Commit n tap rows (from taps_dev()[0..n)) at positions pos0..pos0+n-1 into slot's KV rings.
    bool commit(int slot, int n, int pos0, std::string& err);
    // Commit multiple contiguous segments from taps_dev() into each segment's slot KV rings in one batched projection.
    bool commit_segments(const int* slots, const int* row0, const int* lens, const int* pos0, int nseg, std::string& err);
    // Draft up to n_drafts (1..7) coherent tokens starting from anchor at position pos (block covers pos..pos+7).
    // Blocking on stream; writes n_drafts token ids to drafts_out.
    bool draft(int slot, int anchor, int pos, int* drafts_out, std::string& err, int n_drafts = 7);
    // Batched draft for nslots (1..max_batch()) concurrent slots; writes nslots * num_drafts() ids to drafts_out.
    bool draft_batch(const int* slots, const int* anchors, const int* pos0, int nslots, int* drafts_out, std::string& err, int n_drafts = 7);

    uint64_t bytes() const;
    std::string report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Greedy speculative decoding with DFlash2 (block_size = 8 -> 7 parallel drafts per round).
bool dflash2_generate_greedy(Q4Engine& eng, Q4Dflash2& df2, const int* prompt, int P, int gen,
                             std::vector<int>& out, Dflash2Stats& st, std::string& err);

}  // namespace strata::q4lite
