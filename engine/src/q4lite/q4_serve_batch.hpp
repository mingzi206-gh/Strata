// src/q4lite/q4_serve_batch.hpp - `strata-q4-lite --serve --parallel N`: continuous batching over the engine's batch slots (q4_engine.hpp select_slot / forward_batch).
//
// The protocol is the one the Python server already speaks to the other engines (docs/BATCHING.md), on top of the single-request lines of q4_serve.hpp:
//   INFO ... batch_slots=K           the slots the engine runs
//   BGEN <slot> <max_new> [keys] <ids>    read the prompt in <slot> (PP lines, [RESUME n]; the first token comes from the prompt's logits: T <id>, STAT, DONE), then BADM <slot> 1|0
//                                    (1 = the slot goes on decoding).  A free slot only (ERR BGEN: no such free slot).  The slot keeps its conversation: a later BGEN whose prompt extends it reads only the new tokens.
//   BCO <slot> <ids>                 read a prompt into a free slot ahead of its BGEN (the server's STRATA_COALESCE_PREFILL): all the BCO / BGEN prompts that arrived together are read in ONE pass over their rows;
//                                    BCOK <slot> <tokens> when the slot holds it (the logits of its last token are kept: the BGEN with the same prompt reads nothing: RESUME <tokens-1>)
//   BT <slot> <id>                   a token of a decoding slot, one per batched step
//   BDONE <slot> <generated> <stop|length|cancel|nonfinite> <ms>     (generated counts the admission's token)
//   BSTOP <slot>                     end that slot at its next step (BDONE ... cancel)
//   GEN ...                          the single request (slot 0; MTP when loaded) - only while no slot decodes (ERR GEN: batch slots busy)
//   STOP                             ends the request being read / the solo request at its next chunk / token
// One loop: new requests join between steps; each pass reads one prompt chunk (of the oldest admission, or of all the waiting ones together: one chunk of rows in all), then runs ONE decode step for every decoding slot (dense, hyper-connection,
// router and expert work batched over the slots' tokens; the recurrences per slot).  Greedy rows take the device argmax; sampled rows / penalties use the logits on the host.
// MTP (when loaded) runs for the single request only (the drafter holds one sequence); with the Loop on the engine has one slot and this loop is not used.
#pragma once

#include "q4_batch.hpp"
#include "q4_serve.hpp"

#include <functional>

namespace strata::q4lite {

inline int q4_serve_batch(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx, S = E.slots();
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=0 loop=0 batch_slots=%d%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.dflash2 ? "dflash2" : (cfg.mtp ? "mtp" : "off"), S, cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    enum class St { Idle, Prefill, Decode };
    struct Sl {
        St st = St::Idle;
        GenReq q;
        std::vector<int> tok;       // the slot's conversation: the prompt and what it generated (the last token is pending: not fed yet while decoding)
        int fed = 0;                // positions of tok that are resident (== E.slot_pos(k) when valid)
        int T0 = 0, start = 0, done = 0, made = 0, limit = 0, pending = -1, goal = 0;   // goal: where the read of the prompt ends (T0)
        std::mt19937_64 rng;
        double t_prompt0 = 0, t_dec0 = 0, prompt_ms = 0;
        std::vector<float> lg;      // the logits of the prompt's last token (the first token)
        bool stop_req = false;
        bool co = false;            // BCO: the prompt is being read for a BGEN that comes later (no request yet)
        std::vector<float> colg;    // the logits of a BCO prompt's last token, kept for that BGEN (valid while the slot holds exactly that prompt: colg_ok)
        bool colg_ok = false;
        std::string held;           // a BGEN that arrived while the slot was still reading its BCO prompt
        // batched MTP / DFlash2 state per slot
        int mtp_pos = 0;
        bool mtp_has_last_r = false;
        int dr[4] = {0, 0, 0, 0};
        int dr_n = 0;
        int df2_pos = 0;
        double df2_acc_ema = 3.5;
        int df2_low = 0;
        int df2_plain_left = 0;
    };
    std::vector<Sl> sl(S);
    std::deque<int> adm;            // slots being read, oldest first
    LineInput in;
    in.start();
    std::string line, err;
    std::vector<int> cnt;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    const bool batch_mtp_env = [] { const char* e = std::getenv("STRATA_Q4_BATCH_MTP"); return !(e && e[0] == '0'); }();
    const int batch_k = [&]() {
        if (!cfg.mtp || cfg.spec_k < 1 || S < 2 || !batch_mtp_env) return 0;
        const char* e = std::getenv("STRATA_Q4_BATCH_SPEC_K");
        const int k = (e && e[0]) ? std::atoi(e) : 1;   // K=1 keeps N=2*B<=16 inside k_hc_up_mix_mn<4,2..16> and minimizes draft/verify overhead on gfx1100
        return std::max(0, std::min(3, k));
    }();
    const bool batch_mtp = batch_k >= 1 && cfg.mtp && cfg.mtp->slots() >= S;
    const bool batch_df2_env = [] { const char* e = std::getenv("STRATA_Q4_BATCH_DF2"); return e && e[0] == '1'; }();   // opt-in: on gfx1100, B>=2 Batched MTP (N=2*B<=16) beats B>=2 DFlash2 (N=8*B)
    const bool batch_df2 = cfg.dflash2 != nullptr && S >= 2 && batch_df2_env;
    if (batch_df2) E.set_dflash2_taps(cfg.dflash2->taps_dev(), cfg.dflash2->taps_max_rows());
    auto mtp_lim = [&](int k) -> int { return !cfg.mtp ? 0 : (k == 0 ? max_ctx : cfg.mtp->slot_max_ctx()); };
    const int HD = 8192;   // hc * D = 4 * 2048 for Qwen4-35B-A3B (guarded by batch_mtp)
    struct BatchDist {
        int n = 0, id[64] = {};
        double pr[64] = {};
        double prob_of(int tok) const { for (int i = 0; i < n; ++i) if (id[i] == tok) return pr[i]; return 0.0; }
        int draw(std::mt19937_64& rng, int excl = -1) const {
            double z = 0.0;
            for (int i = 0; i < n; ++i) if (id[i] != excl) z += pr[i];
            if (z <= 0.0) return id[0];
            double u = std::uniform_real_distribution<double>(0.0, z)(rng), acc = 0.0;
            int last = id[0];
            for (int i = 0; i < n; ++i) if (id[i] != excl) { last = id[i]; acc += pr[i]; if (u <= acc) return id[i]; }
            return last;
        }
    };
    auto make_batch_dist = [&](float* lg, const GenReq& q, const std::vector<int>& hist, BatchDist& d) {
        apply_penalties(lg, V, q, hist, cnt);
        if (q.temperature <= 0.0f) {
            int best = 0;
            for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
            d.n = 1; d.id[0] = best; d.pr[0] = 1.0;
            return;
        }
        const int K = std::min(std::max(1, q.top_k), 64);
        int idx[64];
        float val[64];
        int n = 0;
        for (int i = 0; i < V; ++i) {
            const float v = lg[i];
            if (n < K) {
                int p = n++;
                while (p > 0 && val[p - 1] < v) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
                val[p] = v; idx[p] = i;
            } else if (v > val[K - 1]) {
                int p = K - 1;
                while (p > 0 && val[p - 1] < v) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
                val[p] = v; idx[p] = i;
            }
        }
        const float invT = 1.0f / q.temperature, m = val[0];
        double z = 0.0;
        for (int i = 0; i < n; ++i) { d.id[i] = idx[i]; d.pr[i] = std::exp(static_cast<double>((val[i] - m) * invT)); z += d.pr[i]; }
        int cut = n;
        if (q.min_p > 0.0f) {
            const double th = q.min_p * d.pr[0];
            while (cut > 1 && d.pr[cut - 1] < th) --cut;
        }
        if (q.top_p < 1.0f) {
            double acc = 0.0;
            for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
        }
        double zc = 0.0;
        for (int i = 0; i < cut; ++i) zc += d.pr[i];
        for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
        d.n = cut;
    };
    auto make_batch_dist_topk = [&](const int* ids, const float* vals, int n, const GenReq& q, BatchDist& d) {
        const float invT = 1.0f / q.temperature, m = vals[0];
        double z = 0.0;
        for (int i = 0; i < n; ++i) { d.id[i] = ids[i]; d.pr[i] = std::exp(static_cast<double>((vals[i] - m) * invT)); z += d.pr[i]; }
        int cut = n;
        if (q.min_p > 0.0f) {
            const double th = q.min_p * d.pr[0];
            while (cut > 1 && d.pr[cut - 1] < th) --cut;
        }
        if (q.top_p < 1.0f) {
            double acc = 0.0;
            for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
        }
        double zc = 0.0;
        for (int i = 0; i < cut; ++i) zc += d.pr[i];
        for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
        d.n = cut;
    };
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    auto any_decode = [&]() { for (const Sl& s : sl) if (s.st == St::Decode) return true; return false; };
    auto any_busy = [&]() { for (const Sl& s : sl) if (s.st != St::Idle) return true; return false; };

    // ---- the single request (GEN): slot 0, the engine's graph decode, MTP when loaded (the loop of q4_serve.hpp, on slot 0's conversation)
    auto solo = [&](const std::string& gline) -> int {
        GenReq q;
        std::string perr;
        if (!parse_gen(gline, q, perr)) { proto("ERR %s", perr.c_str()); return 0; }
        in.stop.store(false);
        if (q.has_image) { proto("ERR image: this engine has no picture reader yet (--vision is not built)"); return 0; }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return 0; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return 0; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return 0; }
        Sl& s = sl[0];
        E.select_slot(0);
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (s.fed > 0 && E.pos() == s.fed && common >= s.fed && s.fed < T0) {
            start = s.fed;
        } else if (common >= 256 && T0 > 1) {
            const int best = E.find_prefix_snapshot(std::min(common, T0 - 1));
            if (best >= 0 && E.restore_prefix_snapshot(best, err)) {
                start = E.pos();
                s.fed = start;
                E.invalidate_prefix_snapshots_after(start);
            }
        }
        if (start == 0) { E.clear_prefix_snapshots(); E.reset(); s.fed = 0; if (cfg.dflash2) cfg.dflash2->reset_slot(0); }
        if (spec && !cfg.dflash2) spec->resume_at(start);
        if (cfg.dflash2) E.set_dflash2_taps(cfg.dflash2->taps_dev(), cfg.dflash2->taps_max_rows());
        s.tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);
        const double t0 = now_s();
        int done = start, last_off = 0, last_n = 0;
        bool cancelled = false;
        std::vector<float> lg;
        auto pick_snap_slot = [&]() -> int {
            int empty = -1, oldest = 0, min_pos = 1 << 30;
            for (int k = 0; k < Q4Engine::kMaxPrefixSnaps; ++k) {
                const int p = E.prefix_snapshot_pos(k);
                if (p <= 0) { empty = k; break; }
                if (p == done) return k;
                if (p < min_pos) { min_pos = p; oldest = k; }
            }
            return empty >= 0 ? empty : oldest;
        };
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) { if (cfg.dflash2) E.set_dflash2_taps(nullptr, 0); proto("ERR forward: %s", err.c_str()); return 1; }
            if (cfg.dflash2) {
                if (!cfg.dflash2->commit(0, n, done, err)) { E.set_dflash2_taps(nullptr, 0); proto("ERR dflash2: %s", err.c_str()); return 1; }
            } else if (spec) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) { proto("ERR mtp: %s", err.c_str()); return 1; }
            }
            done += n;
            s.fed = done;
            if (done >= 256 && (last || (done % std::max(1024, cfg.chunk)) == 0)) {
                std::string snap_err;
                E.save_prefix_snapshot(pick_snap_slot(), snap_err);
            }
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            return 0;
        }
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            apply_penalties(lg.data(), V, q, s.tok, cnt);
            const int next = pick(lg.data(), V, q, rng);
            s.tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (cfg.dflash2 && made == 1) {
                const int K = cfg.dflash2->num_drafts();
                const bool sampled = q.temperature > 0.0f || q.has_penalty();
                const int gpu_topk = (sampled && !q.has_penalty() && q.temperature > 0.0f) ? std::min(std::max(1, q.top_k), 64) : 0;
                const bool use_suffix = [] { const char* e = std::getenv("STRATA_Q4_SUFFIX_DRAFT"); return !(e && e[0] == '0'); }();
                auto find_suffix_draft = [&](const std::vector<int>& hist, int max_k, int* out_dr) -> int {
                    const int n = static_cast<int>(hist.size());
                    if (n < 10 || T0 < 10 || max_k < 4) return 0;
                    const int scan_lo = std::max(0, T0 - 8192);
                    const int last_tok = hist[n - 1];
                    for (int ng = 6; ng >= 5; --ng) {
                        if (T0 < ng + 4) continue;
                        for (int p = T0 - 2; p >= scan_lo + ng - 1; --p) {
                            if (hist[p] != last_tok) continue;
                            bool ok = true;
                            for (int j = 1; j < ng; ++j) {
                                if (hist[p - j] != hist[n - 1 - j]) { ok = false; break; }
                            }
                            if (ok) {
                                const int avail = std::min(max_k, (T0 - 1) - p);
                                if (avail >= 4) {
                                    for (int j = 0; j < avail; ++j) out_dr[j] = hist[p + 1 + j];
                                    return avail;
                                }
                            }
                        }
                    }
                    return 0;
                };
                int dr[16] = {}, win[16] = {}, am_df[16] = {};
                int top_ids[16 * 64] = {};
                float top_vals[16 * 64] = {};
                std::vector<float> win_lg;
                BatchDist dist;
                bool done_df = false;
                double acc_ema = 3.5;
                int low_streak = 0;
                int df_tier = 0;   // 0 = full K=7 (N=8), 1 = compact K=3 (N=4) for Chinese/low-acc prose
                int plain_left = 0;
                while (made < limit && E.pos() + 2 <= max_ctx && (limit - made) >= 2) {
                    if (in.stop.load()) { finish = "cancel"; done_df = true; break; }
                    const int p0 = E.pos();
                    const int max_k_room = std::min(15, std::min(max_ctx - p0 - 1, limit - made - 1));
                    int k_use = 0;
                    bool from_suffix = false;
                    if (use_suffix && max_k_room >= 4) {
                        k_use = find_suffix_draft(s.tok, max_k_room, dr);
                        if (k_use >= 4) from_suffix = true;
                    }
                    if (!from_suffix && plain_left > 0) {
                        int nxt_tok = -1;
                        if (!sampled) {
                            if (!E.forward(&s.tok.back(), 1, 1, nullptr, err, &nxt_tok)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR forward: %s", err.c_str()); return 1; }
                        } else {
                            if (!E.forward(&s.tok.back(), 1, 1, &lg, err)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR forward: %s", err.c_str()); return 1; }
                            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; done_df = true; break; }
                            apply_penalties(lg.data(), V, q, s.tok, cnt);
                            nxt_tok = pick(lg.data(), V, q, rng);
                        }
                        s.fed = E.pos();
                        if (!cfg.dflash2->commit(0, 1, p0, err)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR dflash2 commit: %s", err.c_str()); return 1; }
                        s.tok.push_back(nxt_tok);
                        ++made;
                        proto("T %d", nxt_tok);
                        if (is_eos(nxt_tok)) { finish = "stop"; done_df = true; break; }
                        if (in.stop.load()) { finish = "cancel"; done_df = true; break; }
                        if (made >= limit) { done_df = true; break; }
                        if (--plain_left == 0) { df_tier = 1; acc_ema = 1.5; low_streak = 0; }
                        continue;
                    }
                    if (!from_suffix) {
                        const int want_k = (df_tier == 0) ? K : std::min(3, K);
                        if (max_k_room < want_k) break;
                        if (!cfg.dflash2->draft(0, s.tok.back(), p0, dr, err, want_k)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR dflash2: %s", err.c_str()); return 1; }
                        k_use = want_k;
                    }
                    win[0] = s.tok.back();
                    for (int j = 0; j < k_use; ++j) win[1 + j] = dr[j];
                    if (gpu_topk > 0) {
                        if (!E.forward_spec(win, k_use + 1, am_df, err, nullptr, gpu_topk, top_ids, top_vals)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR forward_spec: %s", err.c_str()); return 1; }
                    } else {
                        if (!E.forward_spec(win, k_use + 1, am_df, err, sampled ? &win_lg : nullptr)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR forward_spec: %s", err.c_str()); return 1; }
                    }
                    int keep = 1, next_tok = -1;
                    bool bad = false;
                    if (!sampled) {
                        int a = 0;
                        while (a < k_use && am_df[a] == dr[a] && !is_eos(dr[a])) ++a;
                        if (a < k_use && am_df[a] == dr[a] && is_eos(dr[a])) { keep = a + 1; next_tok = dr[a]; }
                        else { keep = a + 1; next_tok = am_df[a]; }
                    } else if (gpu_topk > 0) {
                        for (int j = 0; j < k_use; ++j) {
                            const int* r_ids = top_ids + j * gpu_topk;
                            const float* r_vals = top_vals + j * gpu_topk;
                            if (!std::isfinite(r_vals[0]) || r_ids[0] < 0) { bad = true; break; }
                            make_batch_dist_topk(r_ids, r_vals, gpu_topk, q, dist);
                            const int d = dr[j];
                            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                            if (u < dist.prob_of(d)) {
                                if (is_eos(d)) { next_tok = d; break; }
                                ++keep;
                                continue;
                            }
                            next_tok = dist.draw(rng, d);
                            break;
                        }
                        if (!bad && next_tok < 0) {
                            const int* r_ids = top_ids + k_use * gpu_topk;
                            const float* r_vals = top_vals + k_use * gpu_topk;
                            if (!std::isfinite(r_vals[0]) || r_ids[0] < 0) bad = true;
                            else { make_batch_dist_topk(r_ids, r_vals, gpu_topk, q, dist); next_tok = dist.draw(rng); }
                        }
                    } else {
                        std::vector<int> hist = s.tok;
                        for (int j = 0; j < k_use; ++j) {
                            float* row = win_lg.data() + static_cast<size_t>(j) * V;
                            if (!finite_row(row, V)) { bad = true; break; }
                            make_batch_dist(row, q, hist, dist);
                            const int d = dr[j];
                            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                            if (u < dist.prob_of(d)) {
                                if (is_eos(d)) { next_tok = d; break; }
                                ++keep;
                                hist.push_back(d);
                                continue;
                            }
                            next_tok = dist.draw(rng, d);
                            break;
                        }
                        if (!bad && next_tok < 0) {
                            float* row = win_lg.data() + static_cast<size_t>(k_use) * V;
                            if (!finite_row(row, V)) bad = true;
                            else { make_batch_dist(row, q, hist, dist); next_tok = dist.draw(rng); }
                        }
                    }
                    if (!E.spec_commit(keep, err)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR spec_commit: %s", err.c_str()); return 1; }
                    s.fed = E.pos();
                    if (bad) { finish = "nonfinite"; done_df = true; break; }
                    if (!cfg.dflash2->commit(0, keep, p0, err)) { if (!batch_df2) E.set_dflash2_taps(nullptr, 0); proto("ERR dflash2 commit: %s", err.c_str()); return 1; }
                    if (!from_suffix) {
                        acc_ema = 0.65 * acc_ema + 0.35 * static_cast<double>(keep - 1);
                        if (df_tier == 0) {
                            if (acc_ema < 1.9) {
                                if (++low_streak >= 2) { df_tier = 1; low_streak = 0; }
                            } else {
                                low_streak = 0;
                            }
                        } else {
                            if (acc_ema >= 2.2) {
                                df_tier = 0;
                                low_streak = 0;
                            } else if (acc_ema < 0.75) {
                                if (++low_streak >= 2) { plain_left = 16; low_streak = 0; }
                            } else {
                                low_streak = 0;
                            }
                        }
                    }
                    for (int j = 0; j < keep - 1; ++j) {
                        s.tok.push_back(dr[j]);
                        ++made;
                        proto("T %d", dr[j]);
                        if (is_eos(dr[j])) { finish = "stop"; done_df = true; break; }
                        if (made >= limit) { done_df = true; break; }
                    }
                    if (done_df) break;
                    s.tok.push_back(next_tok);
                    ++made;
                    proto("T %d", next_tok);
                    if (is_eos(next_tok)) { finish = "stop"; done_df = true; break; }
                    if (in.stop.load()) { finish = "cancel"; done_df = true; break; }
                    if (made >= limit) { done_df = true; break; }
                }
                if (done_df || made >= limit) break;
                if (!E.forward(&s.tok.back(), 1, 1, &lg, err)) { E.set_dflash2_taps(nullptr, 0); proto("ERR forward: %s", err.c_str()); return 1; }
                s.fed = E.pos();
                continue;
            }
            if (spec && made == 1) {
                SpecSampling sp;
                sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                    !spec->decode(s.tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto("T %d", t);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      if (in.stop.load()) { finish = "cancel"; return false; }
                                      return true;
                                  },
                                  [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, nullptr, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                s.fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                if (!E.forward(&s.tok.back(), 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                s.fed = E.pos();
                continue;
            }
            if (!E.forward(&next, 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            s.fed = E.pos();
        }
        if (cfg.dflash2 && !batch_df2) E.set_dflash2_taps(nullptr, 0);
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.clear_prefix_snapshots(); E.reset(); if (spec) spec->reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
        return 0;
    };

    // ---- BGEN: take a free slot, set the request up (prefix reuse), queue it for its prompt chunks
    std::function<bool(int, bool)> finish_admission;   // (declared first: a BGEN whose prompt a BCO already read finishes at once)
    auto admit = [&](const std::string& bline, bool co) {
        const size_t p1 = bline.find(' ');
        const size_t p2 = p1 == std::string::npos ? p1 : bline.find(' ', p1 + 1);
        if (p2 == std::string::npos) { proto(co ? "ERR expected: BCO <slot> <ids>" : "ERR expected: BGEN <slot> <max_new> [key=value ...] <ids>"); return; }
        const int k = std::atoi(bline.substr(p1 + 1, p2 - p1 - 1).c_str());
        GenReq q;
        std::string perr;
        if (!parse_gen((co ? "GEN 1" : "GEN") + bline.substr(p2), q, perr)) { proto("ERR %s", perr.c_str()); return; }
        if (k < 0 || k >= S || sl[k].st != St::Idle) { proto(co ? "ERR BCO: no such free slot" : "ERR BGEN: no such free slot"); return; }
        if (q.has_image) { proto("ERR image: this engine has no picture reader yet (--vision is not built)"); return; }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return; }
        for (int t : q.ids) if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return; }
        if (!co) in.stop.store(false);   // a STOP that ended the single request just before this BGEN (the server stops the solo request and re-sends it as a slot) must not cancel this admission
        Sl& s = sl[k];
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(s.tok.size()), T0);
            while (common < m && s.tok[common] == q.ids[common]) ++common;
        }
        // the slot already holds exactly this prompt (a BCO read it, the logits of its last token are kept)
        const bool same = s.colg_ok && s.fed == T0 && static_cast<int>(s.tok.size()) == T0 && common == T0 && E.slot_pos(k) == T0 && s.colg.size() >= static_cast<size_t>(V);
        if (co && same) { proto("BCOK %d %d", k, T0); return; }
        s.q = q;
        s.rng.seed(q.seed ? q.seed : std::random_device{}());
        s.T0 = T0;
        s.limit = std::min(q.max_new, std::max(0, max_ctx - T0 - 1));
        s.made = 0;
        s.stop_req = false;
        s.t_prompt0 = now_s();
        s.co = co;
        s.goal = T0;
        if (same) {   // nothing to read: the first token comes from the kept logits
            s.start = T0 - 1;
            s.done = T0;
            s.lg = std::move(s.colg);
            s.colg_ok = false;
            s.st = St::Prefill;
            adm.push_back(k);
            s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
            proto("RESUME %d", s.start);
            proto("PP %d %d %.0f %.1f", T0, T0, s.prompt_ms, 0.0);
            finish_admission(k, false);
            return;
        }
        s.colg_ok = false;
        s.colg.clear();
        s.colg.shrink_to_fit();
        int start = 0;
        if (s.fed > 0 && E.slot_pos(k) == s.fed && common >= s.fed && s.fed < T0) start = s.fed;
        E.select_slot(k);
        if (k == 0) E.clear_prefix_snapshots();   // slot 0 is about to diverge in batch mode: drop solo prefix snapshots
        if (start == 0) {
            E.reset();
            s.fed = 0;
            if (batch_mtp) { cfg.mtp->reset_slot(k); s.mtp_pos = 0; }
            if (batch_df2) { cfg.dflash2->reset_slot(k); s.df2_pos = 0; }
        } else {
            if (batch_mtp) s.mtp_pos = start;
            if (batch_df2 && s.df2_pos != start) s.df2_pos = -1;
        }
        s.mtp_has_last_r = false;
        s.dr_n = 0;
        s.df2_acc_ema = 3.5;
        s.df2_low = 0;
        s.df2_plain_left = 0;
        if (k == 0 && spec) spec->reset();   // slot 0 is about to move without the drafter
        s.tok.assign(q.ids.begin(), q.ids.end());
        s.start = start;
        s.done = start;
        s.lg.clear();
        s.st = St::Prefill;
        if (start > 0 && !co) proto("RESUME %d", start);
        adm.push_back(k);
    };

    // the end of an admission: the first token from the prompt's logits, then DONE and BADM
    finish_admission = [&](int k, bool cancelled) -> bool {
        Sl& s = sl[k];
        adm.erase(std::find(adm.begin(), adm.end(), k));
        const char* finish = "length";
        int made = 0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (s.fed - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", s.T0, s.prompt_ms, s.start);
            proto("BADM %d 0", k);
            s.st = St::Idle;
            return true;
        }
        bool goes_on = false;
        if (s.limit < 1) {
            finish = "length";
        } else if (s.lg.size() < static_cast<size_t>(V) || !finite_row(s.lg.data(), V)) {
            finish = "nonfinite";
        } else {
            apply_penalties(s.lg.data(), V, s.q, s.tok, cnt);
            const int next = pick(s.lg.data(), V, s.q, s.rng);
            s.tok.push_back(next);
            made = 1;
            s.made = 1;
            proto("T %d", next);
            if (is_eos(next)) finish = "stop";
            else if (s.limit <= 1) finish = "length";
            else if (in.stop.load()) finish = "cancel";
            else { goes_on = true; s.pending = next; }
        }
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=0.00 prefill_tps=%.1f", cfg.h2d_mb_per_tok,
              s.T0 - s.start > 0 ? (s.T0 - s.start) / std::max(1e-9, s.prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f 0.0 %s 0 0 %d 0 0", made, s.T0, s.prompt_ms, finish, s.start);
        proto("BADM %d %d", k, goes_on ? 1 : 0);
        if (goes_on) {
            s.st = St::Decode;
            s.t_dec0 = now_s();
            s.dr_n = 0;
            if (batch_mtp && s.mtp_has_last_r && s.T0 <= mtp_lim(k)) {
                int p_last = s.T0 - 1, one = 1, d1 = 0;
                if (cfg.mtp->step_segments(&k, cfg.mtp->slot_stream(k), nullptr, &s.pending, &one, &p_last, 1, &d1, err)) {
                    s.mtp_pos = s.T0;
                    s.mtp_has_last_r = false;
                    s.dr[0] = d1;
                    s.dr_n = 1;
                    for (int dj = 1; dj < batch_k && s.T0 + dj <= mtp_lim(k); ++dj) {
                        int pj = s.T0 - 1 + dj, dnext = 0;
                        if (!cfg.mtp->step_segments(&k, cfg.mtp->selected_streams(), nullptr, &s.dr[dj - 1], &one, &pj, 1, &dnext, err)) break;
                        s.dr[dj] = dnext;
                        s.dr_n = dj + 1;
                    }
                } else {
                    s.mtp_has_last_r = false;
                    s.dr_n = 0;
                }
            }
        } else s.st = St::Idle;
        return true;
    };

    auto end_slot = [&](int k, const char* finish) {
        Sl& s = sl[k];
        proto("BDONE %d %d %s %.1f", k, s.made, finish, (now_s() - s.t_dec0) * 1000.0);
        if (std::string(finish) == "nonfinite") { s.tok.clear(); s.fed = 0; E.select_slot(k); E.reset(); }
        s.st = St::Idle;
    };

    auto handle = [&](const std::string& l) -> int {   // 0 go on, 1 quit, 2 fatal
        if (l == "QUIT") return 1;
        if (l.empty()) return 0;
        if (l.rfind("BGEN ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 5);
            if (k >= 0 && k < S && sl[k].st == St::Prefill && sl[k].co) { sl[k].held = l; return 0; }   // the slot is still reading its BCO prompt: the BGEN follows it
            admit(l, false);
            return 0;
        }
        if (l.rfind("BCO ", 0) == 0) { admit(l, true); return 0; }
        if (l.rfind("BSTOP ", 0) == 0) {
            const int k = std::atoi(l.c_str() + 6);
            if (k >= 0 && k < S) sl[k].stop_req = true;
            return 0;
        }
        if (l.rfind("BYIELD ", 0) == 0) return 0;   // (a prompt being read does not give way: it finishes)
        if (l.rfind("GEN ", 0) == 0) {
            if (any_busy()) { proto("ERR GEN: batch slots busy"); return 0; }
            return solo(l) ? 2 : 0;
        }
        proto("ERR expected: GEN / BGEN / BSTOP <slot> / STOP / QUIT");
        return 0;
    };

    std::vector<int> rows, ids, am, jk, jn, jw, jids;
    std::vector<float> lgall, jl;
    for (;;) {
        // ---- lines: block when there is nothing to run, otherwise take what has arrived
        if (!any_busy()) {
            if (!in.next(line)) break;
            const int h = handle(line);
            if (h == 1) break;
            if (h == 2) return 1;
            continue;
        }
        bool quit = false;
        while (in.try_next(line)) {
            const int h = handle(line);
            if (h == 1) { quit = true; break; }
            if (h == 2) return 1;
        }
        if (quit || (in.at_eof() && !any_busy())) break;

        // ---- one prompt chunk of the oldest admission
        if (adm.size() > 1 || (adm.size() == 1 && sl[adm.front()].co)) {
            // several prompts at once (BGEN / BCO lines that arrived together): ONE pass over the rows of all of them, so every routed expert and dense weight is read once for all the prompts.
            // The pass holds at most one chunk of rows; the shortest remainders are served in full, the longer ones share what is left.
            std::vector<int> order(adm.begin(), adm.end());
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sl[a].goal - sl[a].done < sl[b].goal - sl[b].done; });
            int left = cfg.chunk, cnt = static_cast<int>(order.size());
            jk.clear(); jn.clear(); jw.clear(); jids.clear();
            for (int k : order) {
                const Sl& s = sl[k];
                const int share = std::max(1, left / cnt--);
                const int take = std::min(std::min(s.goal - s.done, share), left);
                if (take < 1) continue;
                left -= take;
                jk.push_back(k);
                jn.push_back(take);
                jw.push_back(s.done + take >= s.goal ? 1 : 0);
                jids.insert(jids.end(), s.q.ids.begin() + s.done, s.q.ids.begin() + s.done + take);
            }
            jl.clear();
            if (!E.forward_segments(jk.data(), jn.data(), jw.data(), static_cast<int>(jk.size()), jids.data(), &jl, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            if (batch_df2) {
                std::vector<int> ds, dr0, dl, dp0;
                int seg_r0 = 0;
                for (size_t j = 0; j < jk.size(); ++j) {
                    const int k = jk[j];
                    Sl& s = sl[k];
                    if (s.df2_pos == s.done) {
                        ds.push_back(k);
                        dr0.push_back(seg_r0);
                        dl.push_back(jn[j]);
                        dp0.push_back(s.done);
                    }
                    seg_r0 += jn[j];
                }
                if (!ds.empty()) {
                    std::string derr;
                    if (cfg.dflash2->commit_segments(ds.data(), dr0.data(), dl.data(), dp0.data(), static_cast<int>(ds.size()), derr)) {
                        for (size_t j = 0; j < ds.size(); ++j) sl[ds[j]].df2_pos = dp0[j] + dl[j];
                    } else {
                        for (int k : ds) sl[k].df2_pos = -1;
                    }
                }
            }
            if (batch_mtp) {
                std::vector<int> ms, mr0, ml, mp0, mt;
                int seg_r0 = 0;
                for (size_t j = 0; j < jk.size(); ++j) {
                    const int k = jk[j];
                    Sl& s = sl[k];
                    const int prev_done = s.done, take = jn[j];
                    if (prev_done + take <= mtp_lim(k)) {
                        const int feed_n = jw[j] ? (take - 1) : take;
                        if (feed_n > 0) {
                            ms.push_back(k);
                            mr0.push_back(seg_r0);
                            ml.push_back(feed_n);
                            mp0.push_back(prev_done);
                            for (int ii = 0; ii < feed_n; ++ii) mt.push_back(s.q.ids[prev_done + ii + 1]);
                            s.mtp_pos = prev_done + feed_n;
                        }
                        if (jw[j]) {
                            std::string serr;
                            if (cfg.mtp->save_slot_stream(k, E.streams_dev() + static_cast<size_t>(seg_r0 + take - 1) * HD, serr)) s.mtp_has_last_r = true;
                        }
                    }
                    seg_r0 += take;
                }
                if (!ms.empty()) {
                    std::string merr;
                    if (!cfg.mtp->step_segments(ms.data(), E.streams_dev(), mr0.data(), mt.data(), ml.data(), mp0.data(), static_cast<int>(ms.size()), nullptr, merr)) {
                        for (int k : ms) sl[k].mtp_has_last_r = false;
                    }
                }
            }
            int lr = 0;
            const double tnow = now_s();
            bool stopped = false;
            for (size_t j = 0; j < jk.size(); ++j) {
                const int k = jk[j];
                Sl& s = sl[k];
                s.done += jn[j];
                s.fed = s.done;
                const float* row = jw[j] ? jl.data() + static_cast<size_t>(lr++) * V : nullptr;
                if (s.co) {
                    if (!jw[j]) continue;
                    s.colg.assign(row, row + V);
                    s.colg_ok = true;
                    s.co = false;
                    s.st = St::Idle;
                    adm.erase(std::find(adm.begin(), adm.end(), k));
                    proto("BCOK %d %d", k, s.T0);
                    if (!s.held.empty()) { std::string h = std::move(s.held); s.held.clear(); admit(h, false); }
                    continue;
                }
                s.prompt_ms = (tnow - s.t_prompt0) * 1000.0;
                proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
                if (jw[j]) { s.lg.assign(row, row + V); finish_admission(k, false); }
                else if (s.stop_req) finish_admission(k, true);
                else if (in.stop.load() && !stopped) { stopped = true; finish_admission(k, true); }   // STOP ends the oldest prompt still being read
            }
            if (stopped) in.stop.store(false);
        } else if (!adm.empty()) {
            const int k = adm.front();
            Sl& s = sl[k];
            E.select_slot(k);
            const int n = std::min(cfg.chunk, s.T0 - s.done);
            const bool last = s.done + n >= s.T0;
            if (!last) E.hint_next(s.q.ids.data() + s.done + n, std::min(cfg.chunk, s.T0 - s.done - n));
            s.lg.clear();
            if (!E.forward(s.q.ids.data() + s.done, n, last ? 1 : 0, last ? &s.lg : nullptr, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
            if (batch_df2 && s.df2_pos == s.done) {
                std::string derr;
                if (cfg.dflash2->commit(k, n, s.done, derr)) s.df2_pos = s.done + n;
                else s.df2_pos = -1;
            }
            if (batch_mtp && s.done + n <= mtp_lim(k)) {
                const int feed_n = last ? (n - 1) : n;
                if (feed_n > 0) {
                    std::vector<int> mt(feed_n);
                    for (int ii = 0; ii < feed_n; ++ii) mt[ii] = s.q.ids[s.done + ii + 1];
                    int p0 = s.done;
                    std::string merr;
                    if (cfg.mtp->step_segments(&k, E.streams_dev(), nullptr, mt.data(), &feed_n, &p0, 1, nullptr, merr)) s.mtp_pos = s.done + feed_n;
                }
                if (last) {
                    std::string serr;
                    if (cfg.mtp->save_slot_stream(k, E.streams_dev() + static_cast<size_t>(n - 1) * HD, serr)) s.mtp_has_last_r = true;
                }
            }
            s.done += n;
            s.fed = s.done;
            s.prompt_ms = (now_s() - s.t_prompt0) * 1000.0;
            proto("PP %d %d %.0f %.1f", s.done, s.T0, s.prompt_ms, (s.done - s.start) / std::max(1e-9, s.prompt_ms / 1000.0));
            if (last) finish_admission(k, false);
            else if (in.stop.load() || s.stop_req) { in.stop.store(false); finish_admission(k, true); }
        }

        // ---- one decode step for every decoding slot
        rows.clear();
        ids.clear();
        bool need_lg = false;
        for (int k = 0; k < S; ++k) {
            Sl& s = sl[k];
            if (s.st != St::Decode) continue;
            if (s.stop_req) { end_slot(k, "cancel"); continue; }
            rows.push_back(k);
            ids.push_back(s.pending);
            need_lg = need_lg || s.q.temperature > 0.0f || s.q.has_penalty();
        }
        if (rows.empty()) continue;
        const int B = static_cast<int>(rows.size());
        bool use_spec = false;
        bool spec_is_df2 = false;
        std::vector<int> w_len(B, 1), w_row0(B, 0), w_pos0(B, 0), w_ids;
        bool any_penalty = false;
        int max_top_k = 0;
        for (int r = 0; r < B; ++r) {
            const GenReq& rq = sl[rows[r]].q;
            if (rq.has_penalty()) any_penalty = true;
            if (rq.temperature > 0.0f) max_top_k = std::max(max_top_k, std::min(std::max(1, rq.top_k), 64));
        }
        const bool can_gpu_topk = need_lg && !any_penalty && max_top_k > 0;
        if (batch_df2 && B >= 1 && B <= cfg.dflash2->max_batch()) {
            const int Kdf = cfg.dflash2->num_drafts();
            std::vector<int> df_slots, df_anchors, df_pos0, df_ridx;
            for (int r = 0; r < B; ++r) {
                const int k = rows[r];
                Sl& s = sl[k];
                const int room_ctx = max_ctx - s.fed;
                const int room_lim = s.limit - s.made;
                if (s.df2_pos == s.fed && s.df2_plain_left == 0 && room_lim >= 2 && room_ctx >= 2) {
                    df_slots.push_back(k);
                    df_anchors.push_back(s.pending);
                    df_pos0.push_back(s.fed);
                    df_ridx.push_back(r);
                }
            }
            if (!df_slots.empty()) {
                std::vector<int> df_out(df_slots.size() * static_cast<size_t>(Kdf), 0);
                std::string derr;
                if (cfg.dflash2->draft_batch(df_slots.data(), df_anchors.data(), df_pos0.data(), static_cast<int>(df_slots.size()), df_out.data(), derr)) {
                    std::vector<int> slot_to_df(B, -1);
                    for (size_t di = 0; di < df_ridx.size(); ++di) slot_to_df[df_ridx[di]] = static_cast<int>(di);
                    int tot_n = 0;
                    const int n_cap = std::min(E.opt.max_tokens, E.opt.logits_rows);
                    for (int r = 0; r < B; ++r) {
                        const int k = rows[r];
                        Sl& s = sl[k];
                        const int room_ctx = max_ctx - s.fed;
                        const int room_lim = s.limit - s.made;
                        int kr = 0;
                        if (slot_to_df[r] >= 0) {
                            kr = std::min(Kdf, std::min(room_lim - 1, room_ctx - 1));
                            if (tot_n + 1 + kr + (B - 1 - r) > n_cap) kr = std::max(0, n_cap - tot_n - 1 - (B - 1 - r));
                        }
                        w_len[r] = 1 + kr;
                        w_row0[r] = tot_n;
                        w_pos0[r] = s.fed;
                        w_ids.push_back(s.pending);
                        if (kr > 0) {
                            const int* drp = df_out.data() + static_cast<size_t>(slot_to_df[r]) * Kdf;
                            for (int dj = 0; dj < kr; ++dj) w_ids.push_back(drp[dj]);
                            use_spec = true;
                            spec_is_df2 = true;
                        }
                        tot_n += w_len[r];
                    }
                }
            }
        }
        if (!use_spec && batch_mtp && (!need_lg || can_gpu_topk || B < 5)) {
            int tot_n = 0;
            const int n_cap = std::min(E.opt.max_tokens, E.opt.logits_rows);
            for (int r = 0; r < B; ++r) {
                const int k = rows[r];
                Sl& s = sl[k];
                const int room_ctx = std::min(max_ctx, mtp_lim(k)) - s.fed;
                const int room_lim = s.limit - s.made;
                int kr = 0;
                if (s.dr_n >= 1 && room_lim >= 2 && room_ctx >= 2) {
                    kr = std::min(s.dr_n, std::min(room_lim - 1, room_ctx - 1));
                    if (tot_n + 1 + kr + (B - 1 - r) > n_cap) kr = std::max(0, n_cap - tot_n - 1 - (B - 1 - r));
                }
                w_len[r] = 1 + kr;
                w_row0[r] = tot_n;
                w_pos0[r] = s.fed;
                w_ids.push_back(s.pending);
                for (int dj = 0; dj < kr; ++dj) w_ids.push_back(s.dr[dj]);
                tot_n += w_len[r];
                if (kr >= 1) use_spec = true;
            }
        }
        if (use_spec) {
            static const bool mtp_stats = std::getenv("STRATA_Q4_BATCH_MTP_STATS") != nullptr;
            static long bm_rounds = 0, bm_toks = 0, bm_slots_sum = 0;
            static double bm_ver_ms = 0, bm_com_ms = 0, bm_mtp_ms = 0;
            const double tm0 = mtp_stats ? now_s() : 0.0;
            const int tot_n = static_cast<int>(w_ids.size());
            const int b_gpu_topk = (can_gpu_topk && tot_n <= 64) ? max_top_k : 0;
            std::vector<int> b_top_ids;
            std::vector<float> b_top_vals;
            if (b_gpu_topk > 0) {
                b_top_ids.resize(static_cast<size_t>(tot_n) * b_gpu_topk);
                b_top_vals.resize(static_cast<size_t>(tot_n) * b_gpu_topk);
            }
            am.assign(tot_n, -1);
            if (!E.forward_batch_spec(rows.data(), w_len.data(), B, w_ids.data(), (need_lg && b_gpu_topk == 0) ? &lgall : nullptr, am.data(), err,
                                      b_gpu_topk, b_gpu_topk > 0 ? b_top_ids.data() : nullptr, b_gpu_topk > 0 ? b_top_vals.data() : nullptr)) { proto("ERR forward: %s", err.c_str()); return 1; }
            const double tm1 = mtp_stats ? now_s() : 0.0;
            if (rows.front() == 0 && spec) spec->reset();
            std::vector<int> n_keep(B, 1);
            std::vector<std::vector<int>> emitted(B);
            std::vector<bool> ended(B, false);
            std::vector<const char*> end_reason(B, nullptr);
            BatchDist dist;
            for (int r = 0; r < B; ++r) {
                const int k = rows[r];
                Sl& s = sl[k];
                const int off = w_row0[r], W = w_len[r], kr = W - 1;
                const bool sampled = need_lg && (s.q.temperature > 0.0f || s.q.has_penalty());
                int keep = 1, next_tok = -1;
                bool bad = false;
                if (!sampled) {
                    int a = 0;
                    while (a < kr && am[off + a] == w_ids[off + 1 + a] && !is_eos(w_ids[off + 1 + a])) ++a;
                    if (a < kr && am[off + a] == w_ids[off + 1 + a] && is_eos(w_ids[off + 1 + a])) {
                        // accepted draft is EOS: stop right at this draft
                        keep = a + 1;
                        next_tok = w_ids[off + 1 + a];
                    } else {
                        keep = a + 1;
                        next_tok = am[off + a];
                    }
                } else if (b_gpu_topk > 0) {
                    const int rk = std::min(b_gpu_topk, std::max(1, s.q.top_k));
                    for (int j = 0; j < kr; ++j) {
                        const int* r_ids = b_top_ids.data() + static_cast<size_t>(off + j) * b_gpu_topk;
                        const float* r_vals = b_top_vals.data() + static_cast<size_t>(off + j) * b_gpu_topk;
                        if (!std::isfinite(r_vals[0]) || r_ids[0] < 0) { bad = true; break; }
                        make_batch_dist_topk(r_ids, r_vals, rk, s.q, dist);
                        const int d = w_ids[off + 1 + j];
                        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(s.rng);
                        if (u < dist.prob_of(d)) {
                            if (is_eos(d)) { next_tok = d; break; }
                            ++keep;
                            continue;
                        }
                        next_tok = dist.draw(s.rng, d);
                        break;
                    }
                    if (!bad && next_tok < 0) {
                        const int* r_ids = b_top_ids.data() + static_cast<size_t>(off + kr) * b_gpu_topk;
                        const float* r_vals = b_top_vals.data() + static_cast<size_t>(off + kr) * b_gpu_topk;
                        if (!std::isfinite(r_vals[0]) || r_ids[0] < 0) bad = true;
                        else { make_batch_dist_topk(r_ids, r_vals, rk, s.q, dist); next_tok = dist.draw(s.rng); }
                    }
                } else {
                    std::vector<int> hist = s.tok;
                    for (int j = 0; j < kr; ++j) {
                        float* row = lgall.data() + static_cast<size_t>(off + j) * V;
                        if (!finite_row(row, V)) { bad = true; break; }
                        make_batch_dist(row, s.q, hist, dist);
                        const int d = w_ids[off + 1 + j];
                        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(s.rng);
                        if (u < dist.prob_of(d)) {
                            if (is_eos(d)) { next_tok = d; break; }
                            ++keep;
                            hist.push_back(d);
                            continue;
                        }
                        next_tok = dist.draw(s.rng, d);
                        break;
                    }
                    if (!bad && next_tok < 0) {
                        float* row = lgall.data() + static_cast<size_t>(off + kr) * V;
                        if (!finite_row(row, V)) bad = true;
                        else { make_batch_dist(row, s.q, hist, dist); next_tok = dist.draw(s.rng); }
                    }
                }
                if (bad) {
                    n_keep[r] = 1;
                    ended[r] = true;
                    end_reason[r] = "nonfinite";
                    continue;
                }
                n_keep[r] = keep;
                for (int j = 0; j < keep - 1; ++j) emitted[r].push_back(w_ids[off + 1 + j]);
                emitted[r].push_back(next_tok);
            }
            if (!E.spec_commit_batch(n_keep.data(), err)) { proto("ERR spec_commit_batch: %s", err.c_str()); return 1; }
            const double tm2 = mtp_stats ? now_s() : 0.0;
            if (batch_df2) {
                std::vector<int> cs, cr0, cl, cp0;
                for (int r = 0; r < B; ++r) {
                    const int k = rows[r];
                    Sl& s = sl[k];
                    if (!ended[r] && s.df2_pos == w_pos0[r]) {
                        cs.push_back(k);
                        cr0.push_back(w_row0[r]);
                        cl.push_back(n_keep[r]);
                        cp0.push_back(w_pos0[r]);
                    }
                }
                if (!cs.empty()) {
                    std::string derr;
                    if (cfg.dflash2->commit_segments(cs.data(), cr0.data(), cl.data(), cp0.data(), static_cast<int>(cs.size()), derr)) {
                        for (size_t j = 0; j < cs.size(); ++j) sl[cs[j]].df2_pos = cp0[j] + cl[j];
                    } else {
                        for (int k : cs) sl[k].df2_pos = -1;
                    }
                }
                for (int r = 0; r < B; ++r) {
                    Sl& s = sl[rows[r]];
                    if (spec_is_df2 && w_len[r] > 1) {
                        s.df2_acc_ema = 0.65 * s.df2_acc_ema + 0.35 * static_cast<double>(n_keep[r] - 1);
                        if (s.df2_acc_ema < 1.5) {
                            if (++s.df2_low >= 2) { s.df2_plain_left = 16; s.df2_low = 0; }
                        } else {
                            s.df2_low = 0;
                        }
                    } else if (s.df2_plain_left > 0) {
                        if (--s.df2_plain_left == 0) { s.df2_acc_ema = 2.0; s.df2_low = 0; }
                    }
                }
            }
            std::vector<int> rf_slots, rf_src, rf_toks, rf_lens, rf_pos0;
            for (int r = 0; r < B; ++r) {
                const int k = rows[r];
                Sl& s = sl[k];
                s.fed = E.slot_pos(k);
                s.dr_n = 0;
                if (ended[r]) { end_slot(k, end_reason[r]); continue; }
                bool slot_done = false;
                for (int tok_out : emitted[r]) {
                    s.tok.push_back(tok_out);
                    ++s.made;
                    proto("BT %d %d", k, tok_out);
                    if (is_eos(tok_out)) { end_slot(k, "stop"); slot_done = true; break; }
                    if (s.made >= s.limit) { end_slot(k, "length"); slot_done = true; break; }
                    s.pending = tok_out;
                }
                if (!slot_done && batch_mtp && !spec_is_df2 && s.fed < mtp_lim(k)) {
                    rf_slots.push_back(k);
                    rf_src.push_back(w_row0[r]);
                    rf_lens.push_back(n_keep[r]);
                    rf_pos0.push_back(w_pos0[r]);
                    for (int tok_out : emitted[r]) rf_toks.push_back(tok_out);
                }
            }
            if (!rf_slots.empty()) {
                const int rf_B = static_cast<int>(rf_slots.size());
                std::vector<int> d_cur(rf_B, 0);
                std::string merr;
                if (cfg.mtp->step_segments(rf_slots.data(), E.streams_dev(), rf_src.data(), rf_toks.data(), rf_lens.data(), rf_pos0.data(), rf_B, d_cur.data(), merr)) {
                    for (int j = 0; j < rf_B; ++j) {
                        Sl& s = sl[rf_slots[j]];
                        s.mtp_pos = rf_pos0[j] + rf_lens[j];
                        s.dr[0] = d_cur[j];
                        s.dr_n = 1;
                    }
                    std::vector<int> ones(rf_B, 1), p_next(rf_B, 0), d_next(rf_B, 0);
                    for (int dj = 1; dj < batch_k; ++dj) {
                        bool ok_ctx = true;
                        for (int j = 0; j < rf_B; ++j) {
                            p_next[j] = rf_pos0[j] + rf_lens[j] + dj - 1;
                            if (p_next[j] + 1 > mtp_lim(rf_slots[j])) { ok_ctx = false; break; }
                        }
                        if (!ok_ctx) break;
                        if (!cfg.mtp->step_segments(rf_slots.data(), cfg.mtp->selected_streams(), nullptr, d_cur.data(), ones.data(), p_next.data(), rf_B, d_next.data(), merr)) break;
                        for (int j = 0; j < rf_B; ++j) {
                            Sl& s = sl[rf_slots[j]];
                            s.dr[dj] = d_next[j];
                            s.dr_n = dj + 1;
                        }
                        d_cur.swap(d_next);
                    }
                }
            }
            if (mtp_stats) {
                const double tm3 = now_s();
                long kept_sum = 0;
                for (int nk : n_keep) kept_sum += nk;
                ++bm_rounds;
                bm_toks += kept_sum;
                bm_slots_sum += B;
                bm_ver_ms += (tm1 - tm0) * 1000.0;
                bm_com_ms += (tm2 - tm1) * 1000.0;
                bm_mtp_ms += (tm3 - tm2) * 1000.0;
                if ((bm_rounds % 25) == 0) {
                    const double tot_ms = bm_ver_ms + bm_com_ms + bm_mtp_ms;
                    std::fprintf(stderr, "batch_mtp: rounds=%ld avg_B=%.1f avg_keep=%.2f verify=%.1fms commit=%.1fms mtp=%.1fms eff_tps=%.1f\n",
                                 bm_rounds, static_cast<double>(bm_slots_sum) / bm_rounds, static_cast<double>(bm_toks) / std::max(1L, bm_slots_sum),
                                 bm_ver_ms / bm_rounds, bm_com_ms / bm_rounds, bm_mtp_ms / bm_rounds, bm_toks / std::max(1e-9, tot_ms / 1000.0));
                    std::fflush(stderr);
                }
            }
            continue;
        }
        am.assign(B, -1);
        if (!E.forward_batch(rows.data(), ids.data(), B, need_lg ? &lgall : nullptr, err, am.data())) { proto("ERR forward: %s", err.c_str()); return 1; }
        if (rows.front() == 0 && spec) spec->reset();
        for (int r = 0; r < B; ++r) {
            const int k = rows[r];
            Sl& s = sl[k];
            s.fed = E.slot_pos(k);
            s.dr_n = 0;
            int next = am[r];
            if (need_lg && (s.q.temperature > 0.0f || s.q.has_penalty())) {
                float* row = lgall.data() + static_cast<size_t>(r) * V;
                if (!finite_row(row, V)) { end_slot(k, "nonfinite"); continue; }
                apply_penalties(row, V, s.q, s.tok, cnt);
                next = pick(row, V, s.q, s.rng);
            }
            s.tok.push_back(next);
            ++s.made;
            proto("BT %d %d", k, next);
            if (is_eos(next)) end_slot(k, "stop");
            else if (s.made >= s.limit) end_slot(k, "length");
            else s.pending = next;
        }
    }
    return 0;
}

}  // namespace strata::q4lite
