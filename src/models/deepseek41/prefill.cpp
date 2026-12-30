// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill.hpp"

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/handoff_layout.hpp"
#include "models/deepseek41/stage_handoff.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <type_traits>
#include <utility>

namespace basalt::models::deepseek41 {

bool expand_prompt_embeddings(const float* rows, float* residuals, int tokens, int width, void* stream) {
    if (!rows || !residuals || tokens <= 0 || width <= 0) return false;
    const size_t bytes = (size_t) width * sizeof(float);
    for (int s = 0; s < kHcMult; ++s)
        if (cudaMemcpy2DAsync(residuals + (size_t) s * width, kHcMult * bytes, rows, bytes, bytes, (size_t) tokens,
                              cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) return false;
    return true;
}

namespace {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int kMinSplitShareTokens = 128;
constexpr uint64_t kSplitShareHeadroom = 128ull << 20;

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const ops[2], void* const stream[2], int cap)
        : m_(m), g_(m.geo()), cap_(std::min(cap, prefillp::host_plan(m.network_stage(), g_.n_expert, g_.n_used).max_tokens)) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        xcut_ = m_.split_at();
        for (int c = 0; c < nc_; ++c) {
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            dev_[c] = m_.card_device(c);
        }
    }
    ~PrefillImpl() override {
        sync_streams();
        close_split_shares();
        finish_reads(ahead_);
        for (int il = 0; il < g_.n_layers && (size_t) il * 3 + 2 < ev_.size(); ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (ev_[(size_t) il * 3 + q]) cudaEventDestroy(ev_[(size_t) il * 3 + q]);
        }
        if (!ev_.empty() && ev_.back()) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_.back());
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].batch_open) op_[c]->close_batch();
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);   // a copy still landing reads rows_all
            for (void* p : cd_[c].allocs) cudaFree(p);
            for (cudaEvent_t e : cd_[c].wait_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : cd_[c].stage_host)
                if (e) cudaEventDestroy(e);
            if (cd_[c].stage_free) cudaEventDestroy(cd_[c].stage_free);
            if (cd_[c].stage_ready) cudaEventDestroy(cd_[c].stage_ready);
            if (cd_[c].stage_raw) cudaFree(cd_[c].stage_raw);
            if (cd_[c].stage_st) cudaStreamDestroy(cd_[c].stage_st);
            cd_[c].ffn.reset();
        }
        if (ev_link_) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_link_);
        }
        if (ev_in_) {
            core::OnDevice here(dev_[1]);
            cudaEventDestroy(ev_in_);
        }
        if (h_x_) cudaFreeHost(h_x_);
        if (h_c_) cudaFreeHost(h_c_);
    }

    bool init(std::string& err) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const auto engram = prompt_engram(m_.pack().engram);
        const size_t cols = engram.columns;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_[0], dev_[1]);
            peer_ = can != 0;
            if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                err = "out of pinned memory for the split hand-off";
                return false;
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err);
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            const size_t scratch = prefillp::layer_scratch_vectors(cols != 0);
            // All consumers below run in order on this card's compute stream.
            // - After Engram, kv_dev holds x2 and attn/moe. With no Engram, hc_post updates x in place.
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur holds the input embedding until the initial norm. Fused norms write only normed, leaving cur for sh.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, C * scratch * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      (!cols || (buf(cd.q8, q8) && buf(cd.rows_all, C * cols)));
            if (ok) {
                cd.x2 = cols ? cd.kv_dev : cd.x;
                cd.attn = cd.kv_dev + C * (scratch - 1) * n;
                cd.moe = cd.attn;
                cd.sh = cd.cur;
                cd.sum = cd.normed;
            }
            if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
                cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
                err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
                return false;
            }
            // the host slots and rows_all start out free
            cudaEventRecord(cd.stage_host[0], cd.stage_st);
            cudaEventRecord(cd.stage_host[1], cd.stage_st);
            cudaEventRecord(cd.stage_free, st_[c]);
            if (engram.device_raw) {
                cd.stage_raw_bytes = C * engram.device_raw;
                if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                    err = "out of device memory for the Engram rows";
                    return false;
                }
            }
            cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
            for (cudaEvent_t& e : cd.wait_ev)
                if (cudaEventCreate(&e) != cudaSuccess) {
                    err = "cannot create a CUDA event";
                    return false;
                }
        }
        ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
        for (int il = 0; il < g_.n_layers; ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                    err = "deepseek41: cannot create prefill timing events";
                    return false;
                }
        }
        {
            core::OnDevice here(dev_[0]);
            if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
        }
        if (nc_ > 1) {
            {
                core::OnDevice here(dev_[0]);
                if (cudaEventCreate(&ev_link_) != cudaSuccess) ev_link_ = nullptr;
            }
            {
                core::OnDevice here(dev_[1]);
                if (cudaEventCreate(&ev_in_) != cudaSuccess) ev_in_ = nullptr;
            }
            if (!ev_link_ || !ev_in_) {
                err = "cannot create a CUDA event";
                return false;
            }
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, next_tokens, next_n);
    }
    bool run_stage(std::span<const int32_t> tokens, int64_t pos, std::span<uint8_t> wire,
                   std::vector<int32_t>& hist, std::string& err, std::span<const int32_t> preview) override {
        const int cut = m_.tier_lo() ? m_.tier_lo() : m_.tier_layers();
        const auto shape = stage_handoff::Layout::make(pos, (int) tokens.size(), m_.context(), cut);
        if (!m_.network_stage() || nc_ != 1 || !shape || shape->wire_bytes() != wire.size() ||
            shape->rows() > stage_handoff::kBatchRows || preview.size() > stage_handoff::kBatchRows ||
            (!preview.empty() && (m_.tier_lo() != 0 || (int64_t) preview.size() > m_.context() - pos - shape->rows()))) {
            err = "deepseek41: invalid network prompt frame";
            return false;
        }
        cut_ = 0;   // every position is needed by the next stage
        // run_rows limits the preview to the first GPU window and uses it only on this batch's last window.
        return run_rows(tokens.data(), nullptr, shape->rows(), pos, hist, err, preview.data(), (int) preview.size(), wire, &*shape);
    }

    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens) override {
        if (nc_ < 2 || dev_[0] == dev_[1] || total_tokens < kMinSplitShareTokens) return;
        if (split_share_[0] || split_share_[1]) return;
        const size_t slot = m_.prompt_host().slot;
        if (slot == 0) return;
        const double macs = 3.0 * (double) g_.n_embd * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(dev_[0]), core::device_rates(dev_[1])};
        prefill::ShareRates rates[2]{};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            rates[c].link0 = rm.link_bytes;
            rates[c].link1 = rp.link_bytes;
            rates[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = rm.sm_hz;
        }
        const int64_t pairs = (int64_t) std::min(cap_, total_tokens) * (int64_t) g_.n_used;
        uint64_t ahead_need[2] = {0, 0};
        uint64_t floor_c[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            if (pairs >= prefillp::kAheadPairs) ahead_need[c] = prefillp::ahead_bytes(m_.prompt_dims());
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
        }
        const auto make_dims = [&](int lrows, int bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_embd;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = 6;
            d.launch_rows = lrows;
            d.stage_bufs = bufs;
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = basalt::prefill::mmq::q8_bytes(cap_, g_.n_embd);
            d.max_tokens = cap_;
            d.max_rows = (int64_t) cap_ * g_.n_used;
            d.n_expert = g_.n_expert;
            return d;
        };
        const auto try_open = [&](int c, int lrows, int bufs) -> bool {
            const int p = 1 - c;
            const prefill::PeerShare::Dims d = make_dims(lrows, bufs);
            const uint64_t need_peer =
                prefill::PeerShare::peer_bytes(d) + ahead_need[p] + std::max(kSplitShareHeadroom, floor_c[p]);
            const uint64_t need_main = basalt::prefill::mmq::q8_bytes(2048, g_.n_embd) + ahead_need[c] +
                                       std::max(kSplitShareHeadroom, floor_c[c]);
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev_[p], free_p, tot, why) || free_p < need_peer) return false;
            if (!core::device_memory(dev_[c], free_m, tot, why) || free_m < need_main) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev_[c], dev_[p], d, ignore)) return false;
            split_share_[c] = std::move(sh);
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(split_share_[c].get(), rates[c]);
            return true;
        };
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (!try_open(c, 2048, 3)) (void) try_open(c, 1024, 2);
        }
        if (split_share_[0] || split_share_[1])
            basalt::log::info("basalt deepseek41", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_);
    }

    void close_split_shares() override {
        if (!split_share_[0] && !split_share_[1]) return;
        sync_streams();
        for (int c = 0; c < nc_; ++c)
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(nullptr, {});
        split_share_[0].reset();
        split_share_[1].reset();
    }

    bool left_rows() const override { return left_rows_; }

    // The first ratio-1 layer when it is the last to own compressed rows and no Engram sits past it, else -1.
    int skip_layer() const {
        if (!m_.tiers().prompt_skip) return -1;
        int yl = -1;
        for (int il = 0; il < g_.n_layers && yl < 0; ++il)
            if (g_.compress_ratio[(size_t) il] == 1) yl = il;
        if (yl <= 0) return -1;
        for (int il = yl; il < g_.n_layers; ++il)
            if (g_.compress_ratio[(size_t) il] != 1) return -1;
        for (int l : m_.pack().engram.layers)
            if (l >= yl) return -1;
        return yl;
    }

    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0, std::span<uint8_t> wire = {},
                  const stage_handoff::Layout* layout = nullptr) {
        if (pos0 == 0) {
            cancel_ahead();
            hist.clear();
            for (int c = 0; c < nc_; ++c) op_[c]->reset();
        }
        if ((int64_t) hist.size() != pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        for (int off = 0; off < n; off += cap_) {
            const int T = std::min(cap_, n - off);
            err_.clear();
            const int rem = n - off - T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (tokens) {
                if (rem > 0) {
                    next_ptr = tokens + off + T;
                    next_T = std::min(cap_, rem);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            }
            stage_handoff::Window window;
            if (layout) {
                const auto slice = layout->window(wire, off, T);
                if (!slice) {
                    err = "deepseek41: invalid prompt subrange";
                    return false;
                }
                window = *slice;
            }
            if (!chunk(tokens ? tokens + off : nullptr, embd ? embd + (size_t) off * g_.n_embd : nullptr, T, pos0 + off,
                       off, hist, next_ptr, next_T, window)) {
                sync_streams();   // the layer ticks queued so far still point at this object
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            if (progress) progress(off + T);
            if (stop && stop()) {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                break;
            }
        }
        return true;
    }

private:
    // The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
    // holds the reader's pointer into it.
    struct EngramReads {
        int64_t pos0 = -1;
        int T = 0;
        uint64_t hash = 0;
        int set = -1;
        std::vector<ngram::PleReader::Ticket> tickets;
        std::vector<uint8_t> open;
    };

    static uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0,
                                       const std::vector<int32_t>& hist) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix((uint64_t) pos0);
        mix((uint64_t) T);
        const int np = n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            const int32_t p = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
            mix((uint32_t) p);
        }
        for (int t = 0; t < T; ++t) mix((uint32_t) tokens[t]);
        return h;
    }

    /// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
    /// wait at the layer that reads the rows.
    struct EngramTiming {
        double io = 0, dequant = 0, host = 0, wait = 0;
    };

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Reads into the set `other` does not hold.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        finish_reads(r);
        r.pos0 = pos0;
        r.T = T;
        r.hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        r.set = other.set == 0 ? 1 : 0;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 1);
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            std::vector<int32_t> ids((size_t) T * n_cols);
            engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
            std::vector<uint32_t> rows(ids.begin(), ids.end());
            r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
        }
    }

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32`)
    // crosses as its own bytes and is dequantized there; any other expands on the CPU into two pinned pieces, a piece's
    // slot refilled only once its own copy is done. The layer's stream waits on stage_ready where it reads the rows;
    // the work waits on stage_free, the previous user of rows_all.
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t) {
        Card& cd = cd_[(size_t) card];
        core::OnDevice here(dev_[(size_t) card]);
        const size_t nr = (size_t) T * (size_t) n_cols;
        const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;   // rows one host piece holds
        float* const base = host_->engram_rows;
        const auto io0 = std::chrono::steady_clock::now();
        if (cur.open[k]) {
            cur.open[k] = 0;
            if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
        }
        t.io += ms_since(io0, std::chrono::steady_clock::now());
        const size_t raw_bytes = nr * en.row_bytes;
        DS_CUDA(cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0));
        if (cd.stage_raw) {
            if (!nr || raw_bytes > cd.stage_raw_bytes) return fail("deepseek41: invalid Engram stage size");
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        if (!base || !piece) return fail("deepseek41: missing host Engram staging");
        for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
            const size_t np = std::min(piece, nr - p0);
            float* const rows_f = base + (q & 1) * piece * 256;
            const auto slot0 = std::chrono::steady_clock::now();
            DS_CUDA(cudaEventSynchronize(cd.stage_host[q & 1]));
            auto dequant = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    engram_row_f32(en.type, en.row_values, raw(cur, k) + (p0 + r) * en.row_bytes, rows_f + r * 256);
            };
            const auto dq0 = std::chrono::steady_clock::now();
            {
                std::vector<std::thread> th;
                const size_t step = np / kEngramThreads + 1;
                for (size_t r0 = step; r0 < np; r0 += step) th.emplace_back(dequant, r0, std::min(np, r0 + step));
                dequant(0, std::min(np, step));
                for (std::thread& th0 : th) th0.join();
            }
            const auto dq1 = std::chrono::steady_clock::now();
            t.dequant += ms_since(dq0, dq1);
            DS_CUDA(cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float), cudaMemcpyHostToDevice,
                                    cd.stage_st));
            DS_CUDA(cudaEventRecord(cd.stage_host[q & 1], cd.stage_st));
            t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
        }
        DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
        return true;
    }

    struct Tick {
        const std::function<void(int)>* fn = nullptr;
        int tokens = 0;
    };
    static void CUDART_CB tick(void* p) {
        const Tick* t = (const Tick*) p;
        if (t->fn && *t->fn) (*t->fn)(t->tokens);
    }
    std::vector<Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    static constexpr size_t kEngramThreads = 8;

    // One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
    struct Card {
        std::unique_ptr<PrefillFfn> ffn;
        std::vector<void*> allocs;
        bool batch_open = false;   // this card's ops hold this read's batched attention
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
              *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
              *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
        int32_t* ids = nullptr;
        uint8_t* q8 = nullptr;
        cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
        cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
        uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
        size_t stage_raw_bytes = 0;
        cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
        cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
        std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait
    };

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        cudaStreamSynchronize(st_[0]);
        if (nc_ > 1) cudaStreamSynchronize(st_[1]);
    }

    // The chunk's rows and the last FFN's pre-mix cross to card 1, which runs layer `xcut_` on from here: over the
    // peer link where the cards reach each other's memory, or on one device (--diag-gpu-same) as a plain
    // device-to-device copy behind card 0's stream, or through pinned staging when neither works. Card 0's part is
    // whole before the copy starts; the chunk syncs both streams at its end, so the staging is free again next chunk.
    bool hand_off(int T, float*& pre_prev) {
        const auto [xb, czb] = hc_handoff_bytes((size_t) T, (size_t) g_.n_embd);
        Card& a = cd_[0];
        Card& b = cd_[1];
        const int pf = hc_handoff_mix_slot(xcut_);   // the parity of the layer whose FFN mix card 0 last wrote
        float* const ca = a.coef_f[pf];
        float* const cb = b.coef_f[pf];
        if (peer_ || dev_[0] == dev_[1]) {
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaEventRecord(ev_link_, st_[0]));   // card 0's part, queued to here
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaStreamWaitEvent(st_[1], ev_link_, 0));
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));   // card 1's part of the chunk starts here
            for (int q = 0; q < 2; ++q) {
                const float* src = q ? ca : a.x;
                float* dst = q ? cb : b.x;
                const size_t bytes = q ? czb : xb;
                if (peer_)
                    DS_CUDA(cudaMemcpyPeerAsync(dst, dev_[1], src, dev_[0], bytes, st_[1]));
                else
                    DS_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_[1]));
            }
        } else {   // no link: out to pinned staging, drained, then in on card 1's stream
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaMemcpyAsync(h_x_, a.x, xb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaMemcpyAsync(h_c_, ca, czb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaStreamSynchronize(st_[0]));   // the staging is whole before card 1 reads it
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));
            DS_CUDA(cudaMemcpyAsync(b.x, h_x_, xb, cudaMemcpyHostToDevice, st_[1]));
            DS_CUDA(cudaMemcpyAsync(cb, h_c_, czb, cudaMemcpyHostToDevice, st_[1]));
        }
        pre_prev = cb;   // card 1 reads its own copy of the mix
        return true;
    }

    // `embd` set: the chunk is input embeddings, not tokens (picture rows).
    // `next` and `next_T`: the chunk after this one, whose Engram reads start now.
    bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T, const stage_handoff::Window& wire) {
        const size_t n = (size_t) g_.n_embd;
        const bool network = !wire.residuals.empty();
        const int first = network ? m_.tier_lo() : 0;
        const int end = network ? first + m_.tier_layers() : g_.n_layers;
        const auto deltas = wire.deltas;
        std::string err;
        const std::vector<int32_t> dead((size_t) (embd ? T : 0), -1);
        const int32_t* tokens = embd ? dead.data() : tokens_in;
        const size_t hist_before = hist.size();
        struct HistRollback {
            std::vector<int32_t>& h;
            size_t before;
            bool commit = false;
            ~HistRollback() {
                if (!commit) h.resize(before);
            }
        } rollback{hist, hist_before, false};

        // Rear begins with the residual streams and the PRE mix produced by the last front FFN.
        float* pre_prev = nullptr;
        if (first) {
            pre_prev = cd_[0].coef_f[hc_handoff_mix_slot(first)];
            if (!deltas.empty() && !op_[0]->stage_cache_rows(pos0, T, deltas, true, st_[0], err)) return fail(err);
            DS_CUDA(cudaMemcpyAsync(cd_[0].x, wire.residuals.data(), wire.residuals.size(), cudaMemcpyHostToDevice, st_[0]));
            DS_CUDA(cudaMemcpyAsync(pre_prev, wire.previous_mix.data(), wire.previous_mix.size(), cudaMemcpyHostToDevice, st_[0]));
        } else {
            core::OnDevice here(dev_[0]);
            // cur already has space for T compact rows. It is first used by attention after x is expanded.
            float* const input = cd_[0].cur;
            if (embd) {
                DS_CUDA(cudaMemcpyAsync(input, embd, (size_t) T * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
            } else {
                if (host_->embed.empty()) return fail("deepseek41: rear stage requires a prompt handoff");
                float* const emb = host_->embed.data();
                for (int t0 = 0; t0 < T; t0 += prefillp::kEmbedRows) {
                    const int nt = std::min(prefillp::kEmbedRows, T - t0);
                    for (int i = 0; i < nt; ++i)
                        if (!m_.embedding_row(tokens[t0 + i], emb + (size_t) i * n, err)) return fail(err);
                    DS_CUDA(cudaMemcpyAsync(input + (size_t) t0 * n, emb, (size_t) nt * n * sizeof(float),
                                            cudaMemcpyHostToDevice, st_[0]));
                    // Only a refill reuses this host storage. The chunk drains its stream on exit.
                    if (t0 + nt < T) DS_CUDA(cudaStreamSynchronize(st_[0]));
                }
            }
            if (!expand_prompt_embeddings(input, cd_[0].x, T, (int) n, st_[0]))
                return fail("deepseek41: cannot expand prompt embeddings");
        }
        hist.insert(hist.end(), tokens, tokens + T);

        // Engram rows for every Engram layer: this chunk's were requested a chunk ago, so their SSD reads overlapped it
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        EngramReads cur;
        struct Close {
            PrefillImpl* s;
            EngramReads* r;
            ~Close() { s->finish_reads(*r); }
        } close_reads{this, &cur};
        if (first) {
            // Only the front owns the hash and the reader. The selected IQ4_NL blocks are already in layer order.
            cur.set = 0;
            cur.open.assign(en.layers.size(), 0);
            if (wire.layers != en.layers.size()) return fail("invalid prompt Engram layer count");
            for (size_t k = 0; k < en.layers.size(); ++k) {
                const size_t bytes = (size_t) T * n_cols * en.row_bytes;
                if (bytes != wire.engram[k].size() || bytes > host_->engram_layer) return fail("invalid prompt Engram payload");
                std::memcpy(raw(cur, k), wire.engram[k].data(), bytes);
            }
        } else if (!en.layers.empty() && !embd) {
            const uint64_t cur_hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
            if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
                cur = std::move(ahead_);
                ahead_ = EngramReads{};
            } else {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                issue_reads(cur, ahead_, tokens, T, pos0, hist);
            }
            if (next && next_T > 0) issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
        }

        // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
        const int yl = skip_layer();
        const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
        const int n_run = cut == T ? yl + 1 : end;
        const int ffn_end = prefillp::stage_ffn_end(first, end, g_.n_layers, !dump_dir_.empty());
        {
            std::vector<int> layer_tokens((size_t) (cut == T ? yl : ffn_end));
            for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
            // the FFNs take their card's layers in its order: card 0's entries are layer 0 up, card 1's the cut up
            const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
            if (cd_[0].ffn && n0 >= (size_t) first)
                cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + first, layer_tokens.begin() + (ptrdiff_t) n0));
            if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
                cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
        }

        EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
        // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
        // Picture rows (`embd != nullptr`) skip Engram completely, so none are staged or timed.
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
        std::vector<uint8_t> staged(en.layers.size(), 0);
        const auto next_unstaged = [&]() {
            for (size_t i : eng_order)
                if (!staged[i]) return i;
            return en.layers.size();
        };
        const auto stage_one = [&](size_t k) -> bool {
            if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing)) return false;
            staged[k] = 1;
            return true;
        };
        // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
        // once the staged one has been used, or its copies would land under the layer still reading them.
        bool held[2] = {false, false};
        const auto stage_ahead = [&](int il) -> bool {
            const size_t nk = next_unstaged();
            if (nk >= en.layers.size() || en.layers[nk] == il) return true;
            const int c = m_.card_of(en.layers[nk]);
            if (held[c] || (cur.open[nk] && !m_.engram_reader().ready(cur.tickets[nk]))) return true;
            if (!stage_one(nk)) return false;
            held[c] = true;
            return true;
        };
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        const int K = g_.n_used;

        // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
        // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
        ticks_.resize((size_t) n_run);
        for (int il = first; il < n_run; ++il) {
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            if (nc_ > 1 && il == xcut_ && !hand_off(T, pre_prev)) return false;   // the layers from here run on card 1
            // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
            // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
            if (!embd && !stage_ahead(il)) return false;
            bool original_input = il == 0 && card == 0;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il || embd) continue;   // picture rows get no Engram contribution
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                cudaEventRecord(cd.wait_ev[2 * k], st);
                DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                const int in = n_cols * 256;
                if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nc = std::min(8, T - t0);
                    dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                             (int) (5 * n), nc, st);
                }
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T, ea, cd.x, st);
                original_input = false;
                DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
                held[card] = false;
                if (!stage_ahead(il)) return false;
            }

            // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
            const int r0 = yl > 0 && il > yl ? cut : 0;
            const int r1 = yl > 0 && il >= yl ? cut : 0;
            const int Ta = T - r0, Tf = T - r1;
            if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
            // Attention consumes pre_prev. The current mixes are read only by hc_post and the FFN.
            if (il < ffn_end)
                hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                                wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r0 * n, st);
            } else {
                // cur still holds the uploaded embeddings unless this layer changed stream zero.
                if (!original_input)
                    DS_CUDA(cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, kHcMult * n * sizeof(float),
                                              n * sizeof(float), (size_t) T, cudaMemcpyDeviceToDevice, st));
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
            if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n, cd.attn + (size_t) r1 * n, (int) n, st, err))
                return fail(err);
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (Tf > 0 && il < ffn_end) {
                dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
                hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x2 + (size_t) r1 * 4 * n, st);

                // FFN sublayer
                float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
                hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
                hc_pre_rms_norm(cd.x2 + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r1 * n, st);
                // picture rows select experts with the image bias
                const float* bias = embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
                if (!bias) bias = wf(il, "exp_probs_b.bias");
                const float* nx = cd.normed + (size_t) r1 * n;
                if (Tf >= 256 && n % 32 == 0) {
                    kernels::f32_rows_dot(nx, wf(il, "ffn_gate_inp.weight"), cd.rlogits, Tf, g_.n_expert, (int64_t) n, st);
                    router_select(cd.rlogits, bias, Tf, ra, cd.ids, cd.rw, st);
                } else {
                    router(nx, wf(il, "ffn_gate_inp.weight"), bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st);
                }
                if (cd.ffn) {
                    if (!cd.ffn->experts(il, Tf, nx, cd.ids, cd.rw, cd.sh, cd.moe, st, err)) return fail(err);
                } else {
                    if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                    if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
                }
                dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
                dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
                add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
                hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
                dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
            if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
                ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
                cudaLaunchHostFunc(st, &PrefillImpl::tick, &ticks_[(size_t) il]);
            }
        }
        if (network && !first) {
            DS_CUDA(cudaMemcpyAsync(wire.residuals.data(), cd_[0].x, wire.residuals.size(), cudaMemcpyDeviceToHost, st_[0]));
            DS_CUDA(cudaMemcpyAsync(wire.previous_mix.data(), pre_prev, wire.previous_mix.size(), cudaMemcpyDeviceToHost, st_[0]));
            size_t out = 0;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] < end) continue;
                const size_t bytes = (size_t) T * n_cols * en.row_bytes;
                if (out >= wire.layers || bytes != wire.engram[out].size() || bytes > host_->engram_layer || !cur.open[k])
                    return fail("invalid front prompt Engram rows");
                cur.open[k] = 0;
                if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
                std::memcpy(wire.engram[out++].data(), raw(cur, k), bytes);
            }
            if (out != wire.layers) return fail("missing front prompt Engram rows");
            if (!deltas.empty() && !op_[0]->stage_cache_rows(pos0, T, deltas, true, st_[0], err)) return fail(err);
        }
        DS_CUDA(cudaStreamSynchronize(st_[0]));
        if (nc_ > 1) DS_CUDA(cudaStreamSynchronize(st_[1]));
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
            const int c = m_.card_of(en.layers[i]);
            core::OnDevice there(dev_[(size_t) c]);
            timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
        }
        if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
        {
            float attn_ms = 0, ffn_ms = 0, all_ms = 0;
            for (int il = first; il < n_run; ++il) {
                attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
                ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
            }
            // the whole is each card's span, end to end; events only time across one card's timeline
            const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
            all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
            // the first layer also carries the one-time tier load; the rest scale to a whole pass
            float rest_ms = all_ms;
            if (last0 > first) rest_ms = elapsed_ms(ev_[(size_t) first * 3 + 2], ev_[(size_t) last0 * 3 + 2]);
            if (nc_ > 1 && n_run > xcut_) {
                const float t = elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
                all_ms += t;
                rest_ms += t;
            }
            const int ran = n_run - first;
            const float pass_ms = ran > 1 ? rest_ms * (float) ran / (float) (ran - 1) : all_ms;
            char far_note[48] = "";   // not `far`: a macro on Windows
            if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
            basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                         "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                         T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                         timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
        }
        rollback.commit = true;
        return true;
    }

    // dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
        if (dump_dir_.empty()) return;
        core::OnDevice here(dev_[card]);
        std::vector<float> h((size_t) T * width);
        cudaStreamSynchronize(st_[card]);
        basalt::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t) {
            const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." +
                                     std::to_string(pos0 + t) + ".bin";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
                std::fclose(f);
            }
        }
    }

    DsModel& m_;
    const Geometry& g_;
    int cap_;
    int nc_ = 1;      // the cards the run divides its layers over
    int xcut_ = 0;    // the first layer card 1 runs
    bool peer_ = false;   // the cards can copy to each other's memory directly
    LayerOps* op_[2] = {nullptr, nullptr};
    cudaStream_t st_[2] = {nullptr, nullptr};
    int dev_[2] = {0, 0};
    Card cd_[2];
    std::unique_ptr<prefill::PeerShare> split_share_[2];   // [0]: card 0->1, [1]: card 1->0 temporary prompt helpers
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_ = nullptr;   // card 0's part, queued to the hand-off (recorded on card 0)
    cudaEvent_t ev_in_ = nullptr;     // card 1's part: its span's start (recorded and timed on card 1)
    float* h_x_ = nullptr;   // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[2] = { &ops, &ops };
    void* st[2] = { stream, stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
