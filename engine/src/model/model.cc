// model.cc — the Muse Glimmer 1.5 engine on this rank (contract: model.h): weights, buffers, caches (core/cache), the
// step's host inputs and scheduling (eager base; derived: the decode path's step graph with prefetches and parts,
// prefill lanes + SP at world 2), the speculative target with the DFlash-2 drafter, the vision rows, the memory bounds.
// Starting points: Mistral 5 Nano's model.cc (world 1 | 2, the memory form of DeepSeek-V4.1 1.0.2: warm-up graphs,
// post-load check, hard floor; vision rows; taps) and Ergo's (the positional / ring caches of a window + global GQA, a
// core/drafter drafter's caches, hooks and context rows, commit by history only).
//
// Decided here (S3, 12-19):
//   · caches: G layers' KV rows by position (pos kind, split 1 — the heads are split, not the positions: each rank holds
//     its KV heads of every position), one page a slot (PageView pages 1); S layers' rings of kAttnRing (2112) rows
//     (ring kind); the drafter's 5 rings of ring_rows() (2176) rows (ring kind). Row bytes attn_row_bytes(kvh, fmt):
//     G layers by [model] kv_dtype — fp8 (default, 12-26) world 1 512 B, world 2 256 B (nvfp4 288 / 144, bf16 1,024 /
//     512) —, S layers bf16
//     (1,024 / 512 B; the drafter's rings bf16 too: model/dflash.h). Nothing rolls back: commit moves the history
//     (Ergo's rule).
//   · lm_head logits: W4A16 fp32 sums, then the official path on each rank's part (SGLang: the head's bf16 value, its
//     bf16 × 0.196, the soft cap in fp32 — glue logit_softcap), then the all-gather (world 2) — the drafter's head hook
//     takes the raw fp32 sums of the same Lin (its candidates' values rounded to bf16 by the drafter, dsk cand_merge).
//   · o_proj / down partials bf16 → bf16 all-reduce (the reference's --tp 2 rounding: tools/ref/mg15_ref.py).
//   · the drafter's context rows: every row of a decode-kind step, a prompt chunk's last ring_rows() rows a sequence
//     (the ring keeps the newest: earlier rows are never read), from the taps (h after layers 1, 13, 25, 37, 49).
//   · memory: step graphs at most graph_cap (LRU; none below the hard floor), the warm-up's graphs counted and the rest
//     reserved by the post-load check, the drafter's graphs (≤ 32, core/drafter) at the warm-up's size each; every
//     workspace, ring and the drafter's buffers made at start; taps (tests) only beyond that.
#include "model/model.h"

#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "core/iface.h"
#include "core/log.h"
#include "core/mem.h"
#include "core/stage.h"
#include "kernels/gemm/mx8pf.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
constexpr long kSlack = 64;  // positions mapped past a reservation (core/cache.h)
constexpr int kDraftGraphCap = 32;  // core/drafter.cc: the draft graphs a drafter keeps (LRU)
template <class T>
T* dmalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
bool readable(const std::string& f) { return !f.empty() && ::access(f.c_str(), R_OK) == 0; }
std::string dir_of(const std::string& f) {
  const size_t s = f.rfind('/');
  return s == std::string::npos ? "." : f.substr(0, s);
}
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < 1 || c_.max_rows > kMaxRows)
    qlog::fail("model", "config: %d slots, ctx %ld, %d rows (≤ %d), %d logit rows", c_.slots, c_.ctx, c_.max_rows,
               kMaxRows, c_.logit_rows);
  if (c_.world != 1 && c_.world != 2) qlog::fail("model", "world %d (2: the pair, 1: one GPU)", c_.world);
  if (c_.kv_fmt != kAttnKvFp8 && c_.kv_fmt != kAttnKvNvfp4 && c_.kv_fmt != kAttnKvBf16)
    qlog::fail("model", "kv format %d", c_.kv_fmt);
  const int W = c_.world;
  kvh_ = kKvHeads / W, qcols_ = attn_qcols(kvh_), qkvg_ = 2 * qcols_ + 2 * kAttnHd * kvh_;
  ffn_r_ = kFfn / W, vocab_r_ = kVocab / W, row_kv_ = attn_row_bytes(kvh_, c_.kv_fmt);
  row_ring_ = attn_row_bytes(kvh_, kAttnKvBf16);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  const double mem0 = mem_available_gib(false);
  CUDA_CHECK(cudaSetDevice(0));
  {
    int lo = 0, hi = 0;  // compute one priority below the comm stream's (Ergo)
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_, cudaStreamNonBlocking, hi < lo ? hi + 1 : lo));
  }
  qlog::info("model", "rank %d · world %d · KV G %s · S bf16 · patches: %s", c_.rank, W,
             kv_name(c_.kv_fmt), patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank, W);
  {  // (world 2: the pair's bootstrap and transport; world 1: no bootstrap, the collectives pass through)
    Topo t;
    t.world = W, t.rank = c_.rank, t.head_ip = c_.head_ip, t.port = c_.port;
    std::string err;
    if (W > 1 && !c_.links.empty() && !parse_links(c_.links, t, &err)) qlog::fail("model", "links: %s", err.c_str());
    comm_ = std::make_unique<Comm>(t);
  }
  pc_ = std::make_unique<CommP>(*comm_);
  W_ = load_model(*w_);  // (the form by the table: the NVFP4 checkpoint or a FITQ 2.0 pack — model/load.h)
  if (!W_.fitq && fitq_act() != "a16")
    qlog::info("model", "rank %d · server.fitq_act %s: not used (the NVFP4 checkpoint has no FITQ linears)", c_.rank,
               fitq_act().c_str());
  if (!c_.ablit.empty()) load_ablit(W_, c_.ablit);  // [model] ablit (off: nothing loaded, every boundary as always)
  emb_g_ = dmalloc<float>(1);  // the embedding's global scale gs (muse: the gather's e4m3 / gs — kernels/glue)
  CUDA_CHECK(cudaMemcpy(emb_g_, &W_.embed.g, 4, cudaMemcpyHostToDevice));
  {
    float f[kAttnFreqs];
    attn_inv_freq(f);  // (muse's host-built table: kernels/attn)
    inv_freq_ = dmalloc<float>(kAttnFreqs);
    CUDA_CHECK(cudaMemcpy(inv_freq_, f, sizeof f, cudaMemcpyHostToDevice));
  }
  if (c_.draft) draft_load();

  // ---- workspaces (load time, whatever the patch state): the FFN's activations are quantized into the step's own
  // buffers (gemm_act_quant_nv4) — the format library's workspace holds nothing for them (glim-s2a §8)
  const int MR = c_.max_rows, R = MR + kRowSlack;
  gws_ = gemm_ws_alloc(0, 0, 0);
  // decode-kind rows a step at most: a verify of every slot (logit rows), each sequence ≤ kAttnSpecRows
  dec_rows_ = std::min({MR, std::max(c_.logit_rows, kAttnSpecRows), c_.slots * kAttnSpecRows});
  if (W_.fitq) {  // the FITQ form: one workspace for the step stream at the largest call on it (Mistral 5 Flash's
                  // model.cc: every trunk linear and the fused groups at the step's rows, the head at hp_rows_ — a
                  // workspace is scratch, its size changes no call; the A8 operand lives there), then the A8 prompt
                  // decode cache (server.fitq_act a8 / a8_prefill; common fitq_impl.cuh dcache_get: entries appended
                  // in call order, every one dropped when the next does not fit) sized for two whole layers' linears
                  // the cache takes (fitq_dcache_bytes: K ≥ 3072 — q / k / v / gate + gate / up / down —, o too under
                  // P1410's K ≥ 2048, +2 × 13.6 MB at TP2; the prefill lanes take a layer's calls in turn,
                  // P713's wave may run one layer behind) — one layer's set alone (≈ 228 MB at TP2) overflowed a cache
                  // of the larger sublayer's set (≈ 199 MB): every layer cleared it, the later lanes decoded again.
                  // Cached and direct A8 GEMMs give the same bits (common test_fitqd force 11)
    hp_rows_ = std::max({c_.logit_rows, c_.slots * kDflBlock, 128});
    size_t b = fitq_ws_bytes(W_.head8, hp_rows_), dc = 0, all = 0;
    for (const LayerW& B : W_.L) {
      const FitqLin* g4[4] = {&B.f.q, &B.f.k, &B.f.v, &B.f.g};
      const FitqLin* g2[2] = {&B.f.gate, &B.f.up};
      b = std::max({b, fitq_ws_bytes_n(g4, 4, R), fitq_ws_bytes_n(g2, 2, R), fitq_ws_bytes_glu(B.f.gate, R)});  // (P1412)
      for (const FitqLin* x : {&B.f.q, &B.f.k, &B.f.v, &B.f.g, &B.f.o, &B.f.gate, &B.f.up, &B.f.down})
        b = std::max(b, fitq_ws_bytes(*x, R));
      auto sz = [](std::initializer_list<const FitqLin*> v) {
        size_t n = 0;
        for (const FitqLin* x : v) n += fitq_dcache_bytes(*x);  // (K ≥ 3072; ≥ 2048 under P1410: o too)
        return n;
      };
      dc = std::max(dc, 2 * sz({&B.f.q, &B.f.k, &B.f.v, &B.f.g, &B.f.o, &B.f.gate, &B.f.up, &B.f.down}));
      for (const FitqLin* x : {&B.f.q, &B.f.k, &B.f.v, &B.f.g, &B.f.o, &B.f.gate, &B.f.up, &B.f.down})
        all += (fitq_dcache_bytes(*x) + 255) & ~size_t(255);  // (P4795: an entry's bytes as the cache rounds them)
    }
    fws_bytes_ = b;
    fws_ = dmalloc<uint8_t>(b);
    fitq_init();
    if (!(fitq_model().a8 || fitq_model().a8_pf)) dc = 0;
    // P4795 fitq_dc_all (set at load): every layer's prompt linears at once — entries never dropped, so each linear is
    // decoded at the first prompt chunk after load and read from the cache by every later chunk (TP2 11.7 GiB a rank)
    dc_all_ = dc && patch::on(patch::fitq_dc_all);
    if (dc_all_) dc = all;
    if (dc) dc += size_t(16) << 10;  // (each entry rounded up to 256 bytes)
    fitq_dcache_init(dc, s_);
    qlog::info("model", "rank %d · FITQ workspace %.1f MiB · A8 prompt decode cache %.1f MiB · server.fitq_act %s",
               c_.rank, b / double(1 << 20), dc / double(1 << 20), fitq_act().c_str());
  }

  // ---- caches
  if (patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank, W);
  k_glob_ = cache_->pos_kind("kv.glob", size_t(row_kv_), kLayers / 4);
  k_ring_ = cache_->ring_kind("kv.ring", size_t(row_ring_), kLayers - kLayers / 4, kAttnRing);
  if (dfl_) k_dfl_ = cache_->ring_kind("dfl.ring", dfl_->d.row_bytes(), kDflLayers, dfl_->d.ring_rows());
  ws_attn_ = cache_->workspace("attn.dec", attn_ws_bytes(dec_rows_, kvh_), 1);
  ws_kvw_ = cache_->workspace("attn.kvw", size_t(row_ring_), R);  // (prefill-kind S rows)
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on every rank;
                // kv_pool_init sizes it by the free memory (the server)
    const auto f = all_ranks(*comm_, float(mem_available_gib(false)), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 16;
    if (double(want) * 2 / 1024 > *std::min_element(f.begin(), f.end()) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 16;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  {  // G layers: one page a slot (its rows contiguous: PageView pages 1, page_rows = the slot stride's rows)
    const int G = kLayers / 4;
    std::vector<const uint8_t*> t(size_t(G) * c_.slots);
    for (int l = 0; l < G; l++) {
      const PosView v = cache_->pos(k_glob_, l);
      glob_stride_ = v.stride;
      for (int s = 0; s < c_.slots; s++) t[size_t(l) * c_.slots + s] = v.base + size_t(v.stride) * s;
    }
    if (c_.slots == 1) glob_stride_ = (c_.ctx + kSlack) * row_kv_;  // (one slot: the rows a slot maps)
    glob_tbl_ = dmalloc<const uint8_t*>(t.size());
    CUDA_CHECK(cudaMemcpy(glob_tbl_, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice));
  }
  {  // P813 tree_commit's moves: every layer's cache view (the views are fixed from here, as the drafter's rings)
    std::vector<AttnKv> v(kLayers);
    for (int l = 0; l < kLayers; l++) v[l] = attn_kv(l);
    d_kvl_ = dmalloc<AttnKv>(kLayers);
    CUDA_CHECK(cudaMemcpy(d_kvl_, v.data(), v.size() * sizeof(AttnKv), cudaMemcpyHostToDevice));
  }
  if (dfl_) {
    dsk::Cache v[kDflLayers];
    for (int l = 0; l < kDflLayers; l++) {
      const RingView r = cache_->ring(k_dfl_, l);
      v[l] = dsk::Cache{r.base, r.stride, r.rows};
    }
    dfl_->d.caches(v);
  }
  d_vrows_ = dmalloc<int>(R), d_vmap_ = dmalloc<int>(R);
  hist_.assign(c_.slots, 0);
  alloc_buffers();
  if (Vision::present(*w_)) {  // (TP2: rank 0 — the table's own:0; world 1: here) its call buffers in step activations
                               // free between steps (nothing reads them after a step: the drafter's context rows are in
                               // its rings, the logits in LOG)
    Bufs& b = *b_;
    Vision::Init vi;
    vi.w = w_.get(), vi.s = s_, vi.stage_rows = MR;
    vi.donors = {{b.QKVG, size_t(R) * qkvg_ * 2}, {b.E, size_t(R) * kHidden * 2}, {b.PART, size_t(R) * kHidden * 2},
                 {b.Z, size_t(R) * kHidden * 2}, {b.Y, size_t(R) * qcols_ * 2}};
    vis_ = std::make_unique<Vision>(vi);
  }
  weights_done(w_);  // (the shards' pages dropped: GB10's device memory comes out of the same pool)
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 3, 230});  // P350 windows (MiB): after the attention's all-reduce, after the FFN's
  cache_->streams({s_});
  CUDA_CHECK(cudaDeviceSynchronize());
  qlog::ok("model", "rank %d ready · world %d · weights %.2f GiB · %d slots × %ld positions · %d rows a step · %d logit "
           "rows · %d decode-kind rows · KV G %s (%d B a row) · S bf16 (%d B) · KV pool %zu chunks · vision %s · "
           "DFlash-2 %s · %s · MemAvailable %.2f → %.2f GiB", c_.rank, W, W_.bytes / double(1 << 30), c_.slots, c_.ctx, MR,
           c_.logit_rows, dec_rows_, kv_name(c_.kv_fmt), row_kv_, row_ring_,
           cache_->total_chunks(),
           vis_ ? "here" : "rank 0", dfl_ ? "on" : "off", W_.fitq ? W_.form.c_str() : "NVFP4 checkpoint", mem0,
           mem_available_gib(false));
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
  dfl_.reset();
  vis_.reset();
  cache_.reset();
  pool_.reset();
  si_.destroy();
  tin_.destroy();
  free_model(W_);
  gemm_ws_free(gws_);
  for (void* p : {(void*)emb_g_, (void*)inv_freq_, (void*)glob_tbl_, (void*)d_vrows_, (void*)d_vmap_,
                  (void*)d_tap_rows_, (void*)fws_, (void*)d_kvl_})
    if (p) cudaFree(p);
  if (b_) {
    Bufs& b = *b_;
    for (void* p : {(void*)b.CS, (void*)b.E, (void*)b.H, (void*)b.X, (void*)b.QKVG, (void*)b.Y, (void*)b.PART,
                    (void*)b.FQ, (void*)b.FQS, (void*)b.XQ, (void*)b.XQS, (void*)b.HQ, (void*)b.HS, (void*)b.Z, (void*)b.TAP, (void*)b.HR,
                    (void*)b.LOGP, (void*)b.LOG, (void*)b.FG, (void*)b.FU, (void*)b.FA})
      if (p) cudaFree(p);
  }
  for (auto& [n, t] : taps_) cudaFree(t.d);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
}

void Engine::alloc_buffers() {
  b_ = std::make_unique<Bufs>();
  Bufs& b = *b_;
  const size_t R = size_t(c_.max_rows) + kRowSlack, LR = c_.logit_rows, H = kHidden;
  auto mk = [this](auto*& p, size_t n) {
    p = dmalloc<std::remove_reference_t<decltype(*p)>>(n);
    buf_bytes_ += std::max<size_t>(n, 1) * sizeof(*p);
  };
  b.TAP = nullptr, b.LOGP = nullptr;
  b.FG = b.FU = nullptr, b.FA = nullptr;
  mk(b.CS, R * kAttnFreqs), mk(b.E, R * H), mk(b.H, R * H), mk(b.X, R * H), mk(b.QKVG, R * qkvg_);
  if (W_.fitq) {  // the FITQ form: gate / up fp32 rows, SwiGLU bf16 rows (no NVFP4 / MXFP8 bytes)
    mk(b.Y, R * qcols_), mk(b.PART, R * H), mk(b.Z, R * H);
    b.FQ = b.FQS = b.HQ = b.HS = b.XQ = b.XQS = nullptr;
    mk(b.FG, R * ffn_r_), mk(b.FU, R * ffn_r_), mk(b.FA, R * ffn_r_), mk(b.XF, R * H);
  } else {
    mk(b.Y, R * qcols_), mk(b.PART, R * H), mk(b.FQ, R * kFq), mk(b.FQS, R * kFqs);
    mk(b.HQ, R * (ffn_r_ / 2)), mk(b.HS, R * (ffn_r_ / 16)), mk(b.Z, R * H);
    b.XQ = b.XQS = nullptr;
    if (patch::on(patch::proj_mx8)) mk(b.XQ, R * H), mk(b.XQS, R * (H / 32));  // P4734 (qkvg's k = H ≥ o's k)
  }
  if (dfl_) mk(b.TAP, R * kTapsW);
  mk(b.HR, LR * H);
  if (c_.world > 1) mk(b.LOGP, LR * vocab_r_);  // (world 1: the head writes LOG itself)
  mk(b.LOG, LR * kVocab);
  LOG_ = b.LOG;
  // the step's inputs: the decode-size arrays first (a graph step copies one prefix: ids, pos, slots, starts, logit
  // rows, context rows, P813's cache positions and chain starts), then the prefill-size ones
  const size_t S = c_.slots, D = std::min<size_t>(kGraphRows, R), CR = sizeof(dsk::CtxRow);
  // (+ P2994's G parts and their key sources, decode-size too)
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, LR * 4, D * CR, D * 4, (D + 1) * 4, (D + 1) * 4, (D + 1) * 4, R * 4,
            R * 4, R * 4, kMaxLanes * 2 * 4, R * CR});
  d_ss_ = reinterpret_cast<int*>(si_.at(3));
  d_lr_ = reinterpret_cast<int*>(si_.at(4));
  d_wpos_ = reinterpret_cast<int*>(si_.at(6));
  d_ass_ = reinterpret_cast<int*>(si_.at(7));
  d_gss_ = reinterpret_cast<int*>(si_.at(8));
  d_gsrc_ = reinterpret_cast<int*>(si_.at(9));
  d_lss_ = reinterpret_cast<int*>(si_.at(13));
  // P813 tree_commit's inputs: the kept rows' tap rows [D], the cache moves [D][3]
  tin_.init({D * 4, D * 12});
  qlog::info("model", "rank %d · step buffers %.2f GiB (%zu rows, %zu logit rows)", c_.rank,
             buf_bytes_ / double(1 << 30), R, LR);
}

const bf16* Engine::hidden() const { return b_->XF ? b_->XF : b_->X; }
uint8_t* Engine::x8(int r0) const { return reinterpret_cast<uint8_t*>(b_->X) + size_t(r0) * ld8(); }

// ---- the drafter (model/dflash.h: the checkpoint's DFlash-2 assistant on core/drafter.h) ------------------------------
// Its folder: init's draft_dir, else the folder of MG15_DFLASH2 (the launcher's mount of server/model.py EXTRA_FILES),
// else /draft (the dev tools' MODELS_DRAFT mount), else beside the checkpoint. Every rank must have it (each reads the
// whole file and cuts its part): decided with all ranks, else the engine runs without a drafter. Hooks: the target's
// NVFP4 embedding rows raw (this rank's vocabulary rows + the bf16 all-reduce at world 2: exact) and this rank's
// vocabulary part of the head's raw logits (fp32, no soft cap) — the drafter runs on the steps' stream between steps.
void Engine::draft_load() {
  std::string dir = c_.draft_dir;
  if (dir.empty()) {
    const char* f = std::getenv(PLUS_ENV("DFLASH2"));
    if (f && *f) dir = dir_of(f);
    else if (readable("/draft/model.safetensors")) dir = "/draft";
    else dir = c_.model_dir + "/../Muse-Glimmer-1.5-30B-NVFP4-assistant";
  }
  const std::string file = dir + "/model.safetensors";
  const bool have = readable(file) && readable(dir + "/config.json");
  const auto all = all_ranks(*comm_, have ? 1.f : 0.f, s_);
  if (*std::min_element(all.begin(), all.end()) < 0.5) {
    qlog::warn("dflash", "rank %d · DFlash-2 asked but %s on %s — plain decoding", c_.rank,
               have ? "another rank lacks its files" : (dir + "/{model.safetensors,config.json} not readable").c_str(),
               have ? "a rank" : "this rank");
    return;
  }
  dfl_ = std::make_unique<Dflash2>();
  Dflash2::Init in;
  in.file = file, in.rank = c_.rank, in.world = c_.world, in.comm = pc_.get(), in.slots = c_.slots;
  in.ctx_rows = kDflCtxRows;  // (its rings' K / V bf16 whatever kv_dtype: muse's DFlash-2 KV, model/dflash.h)
  // P3390 dfl_block32: a 32-row block — only when init's logit rows hold every slot's 32 verify rows (the server's
  // DRAFTS 31: server/model.py), else the checkpoint's 16; not beside P3370's factor (its rows by the 16-row block)
  in.block = patch::on(patch::dfl_block32) && c_.logit_rows >= c_.slots * kDflBlockMax ? kDflBlockMax : kDflBlock;
  if (in.block != kDflBlock && patch::on(patch::dfl_lrhead)) qlog::fail("dflash", "P3390 dfl_block32 with P3370 dfl_lrhead");
  dsk::Hooks hk;
  hk.embed = [this](const int* tok, int B, bf16* out, cudaStream_t s) {
    if (W_.fitq) {  // the FITQ form: the int8row rows raw (no embed_norm), the same all-reduce
      EmbW8 e8;
      e8.q = W_.emb8.q, e8.scales = W_.emb8.scales, e8.v0 = W_.emb8.row0, e8.nv = W_.emb8.rows;
      embed_gather8(tok, B, e8, out, kHidden, true, s);
      if (c_.world > 1) pc_->all_reduce(out, size_t(B) * kHidden, false, s, false);
      return;
    }
    EmbW e;
    e.codes = W_.embed.codes, e.scales = W_.embed.scales, e.g = emb_g_, e.v0 = W_.embed.row0, e.nv = W_.embed.rows;
    embed_gather(tok, B, e, out, kHidden, true, s);
    if (c_.world > 1) pc_->all_reduce(out, size_t(B) * kHidden, false, s, false);
  };
  hk.head = [this](const bf16* h, int M, float* out, cudaStream_t s) { draft_head(h, M, out, s); };
  dfl_->load(in, hk, s_);
  lr_attach_env();  // P3352's test hook (model/lrhead.cc); the server's factor comes later (draft_lr)
  CUDA_CHECK(cudaStreamSynchronize(s_));
  {  // its file was read whole (dsk::st_source, 1.9 GB): its pages out of the page cache, as weights_done does for the
     // shards — cached pages past the low watermark cost MemAvailable, which sizes the KV pool (P125)
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
  }
  qlog::ok("dflash", "rank %d · DFlash-2 %s · weights %.2f GiB (linears %.2f · convs %.2f · selector %.2f) · buffers "
           "%.3f GiB · ring %d rows × %zu B · KV bf16 · context %s", c_.rank, dir.c_str(), dfl_->d.weight_gib(),
           dfl_->d.part_gib(0), dfl_->d.part_gib(1), dfl_->d.part_gib(2), dfl_->d.buffer_gib(), dfl_->d.ring_rows(),
           dfl_->d.row_bytes(), dfl_->d.ctx_by_layer() ? "by layer" : "fused");
}

dsk::Switches Engine::sw() const {
  dsk::Switches w;
  w.graph = patch::on(patch::draft_graph), w.pdl = patch::on(patch::dsp_pdl);
  w.agree = patch::on(patch::draft_agree) && c_.world > 1, w.ctx_pin = patch::on(patch::dsp_ctx_pin);
  w.lengths = patch::on(patch::spec_adapt);  // (the round's verify rows: model/dfl_len.h — every draft kept here)
  w.greedy = patch::on(patch::spec_greedy), w.adapt = false;
  // P813: side candidates from the call's lattice (core/tree.h tree_side) — with the lengths hook only (its tree_rows
  // picks the rows)
  w.tree = patch::on(patch::spec_tree) && w.lengths ? kTreeSide : 0;
  return w;
}

// P3390 dfl_block32: a draft call takes the 32-row block when a greedy sequence's recent rounds emit ≥ kLongBlockAt
// tokens (Tortoise's rule: an average of accepted tokens ≥ 12 → the 24-token chain) — each slot's rounds from its
// positions between calls (a round's tokens = this call's anchor − the last one's; a jump: a new request, back to 0),
// averaged e ← (e + tokens) / 2. Drawn sequences verify ≤ 15 drafts (model/dfl_len.h), so they never ask for it. Host
// only, from the calls' positions (every rank the same). Only the drafts change: a greedy reply's tokens are the same.
bool Engine::long_block(const std::vector<SpecSeq*>& q) {
  if (dblock() <= kDflBlock) return false;
  // (a call of one sequence only: at B 4 the 32-row block's drafts and verify rows cost more than its tokens —
  // TP2 greedy code 545.2 → 490.9 tok/s, draft 10.2 → 14.5 ms, verify rows 43.5 → 55.9; session28 glim g2-tp2.log)
  if (dlast_.size() != size_t(c_.slots)) dlast_.assign(size_t(c_.slots), -1), dema_.assign(size_t(c_.slots), 0.f);
  bool on = false;
  for (const SpecSeq* s : q) {
    if (s->slot < 0 || s->slot >= c_.slots) continue;
    int& lp = dlast_[size_t(s->slot)];
    float& e = dema_[size_t(s->slot)];
    const int d = s->pos - lp;
    e = lp >= 0 && d > 0 && d <= kDflBlockMax + 1 ? 0.5f * (e + float(d)) : 0.f;
    lp = s->pos;
    on |= !(s->temp > 0.f) && e >= kLongBlockAt;
  }
  return on && q.size() == 1;
}

void Engine::set_cost(const DflCost& c) {
  cost_ = c;
  // P813's table: draft_init's, with no rows past what a chain round of B sequences can verify (16 · B: the measured
  // widths — past them the table is its last segment extended, and the verify's cost steps there, e.g. TP1 FITQ B 4
  // 16 → 20 rows +22.7 ms, are not in it)
  tcost_ = tcost32_ = TreeCost{};
  if (!c.on()) return;
  tcost_.rmax = c.rmax, tcost_.ms = c.ms;
  tcost32_ = tcost_;
  const int W = c.rmax + 1, nb = int(c.ms.size()) / W;
  for (int B = 1; B <= nb; B++) {
    for (int R = B * kDflBlock + 1; R < W; R++) tcost_.ms[size_t(B - 1) * W + R] = INFINITY;
    // P4061: B 1 to 32 rows (server/model.py's B 1 widths measured to 32, 01-01), the others as tcost_
    for (int R = (B == 1 ? 32 : B * kDflBlock) + 1; R < W; R++) tcost32_.ms[size_t(B - 1) * W + R] = INFINITY;
  }
}

// P813's side rows of a sequence: the layout's chains (rows each the child of the row before) must each start below a
// row of the sequence's first chain — a chain's keys below its first position are read at their positions
// (AttnRows::wpos), which only the first chain's rows hold. A side node whose row starts a chain under a parent outside
// the first chain (a side node's second side child) is dropped with its subtree (rare: best-first values of a side
// node's second child are small); the rest is its own layout's tree. The walk rows (kw: the drafts after the spine,
// nodes k + 1 … k + kw ≤ |drafts|) extend the first chain: never dropped here.
static void tree_chains_ok(const SpecSeq& q, int k, int kw, std::vector<int>& use) {
  const int K = int(q.drafts.size());  // (tree_layout's nodes: side candidate i is node K + 1 + i)
  for (int it = 0; it < kTreeRows && !use.empty(); it++) {
    const TreeLayout L = tree_layout(q.last, q.drafts, k, q.side, use, kw);
    int f = 1;  // the first chain's rows
    while (f < L.rows() && L.par[f] == f - 1) f++;
    int bad = -1;
    for (int r = f; r < L.rows() && bad < 0; r++)
      if (L.par[r] != r - 1 && L.par[r] >= f) bad = L.node[r] - K - 1;
    // the side rows the layout kept (it drops a node whose parent is not kept), the bad one out (walk rows: not side)
    std::vector<int> nu;
    for (int r = k + 1; r < L.rows(); r++)
      if (L.node[r] > K && L.node[r] - K - 1 != bad) nu.push_back(L.node[r] - K - 1);
    std::sort(nu.begin(), nu.end());
    const bool done = bad < 0 && nu.size() == use.size();
    use = nu;
    if (done) return;
  }
}

// the verify rows of each sequence of a round (SpecTarget::lengths; model/dfl_len.h): host fp32 on the drafts' q
// probabilities, which every rank holds alike (P3110 draft_agree: rank 0's), and draft_init's table — the same lengths
// on every rank. P813: the spine stays the chain rule's; core/tree.h tree_rows (TreeRowSeq::spine_fixed) adds side rows
// (the drafter's side candidates — every rank's the same: rank 0's lattice under draft_agree) and walk rows (the drafts
// after the spine) while each raises the round's tokens per ms → q->side_use, q->spine_walk
std::vector<int> Engine::spec_lengths(const std::vector<SpecSeq*>& q) const {
  std::vector<DflLenSeq> v(q.size());
  for (size_t b = 0; b < q.size(); b++) {
    v[b].qp = q[b]->qp.data(), v[b].drafts = int(std::min(q[b]->drafts.size(), q[b]->qp.size()));
    v[b].cap = q[b]->cap, v[b].prob = q[b]->temp > 0.f;
    if (q[b]->qp.empty() && !q[b]->drafts.empty())  // (spec_round_copy: copied tokens — the drafter's drafts carry qp)
      v[b].copy = true, v[b].drafts = int(q[b]->drafts.size());
  }
  const bool th = patch::on(patch::spec_adapt) && spec, thg = th && patch::on(patch::spec_greedy);
  const std::vector<int> n = dfl_lengths(v, cost_, th ? spec->rule.th : nullptr, thg ? spec->rule.thg : nullptr);
  for (SpecSeq* s : q) s->side_use.clear(), s->spine_walk = 0;
  // P813 with the table: a round the table holds (its B) without a P168 copy (a shared round's copies may pass 16 rows
  // a sequence: past the tree's table); else the chain rule alone, as without the patch
  bool copies = false;
  for (const SpecSeq* s : q) copies |= s->qp.empty() && !s->drafts.empty();
  if (!(patch::on(patch::spec_tree) && patch::on(patch::spec_adapt) && tcost_.on() && spec && !copies &&
        q.size() * size_t(tcost_.rmax + 1) <= tcost_.ms.size() && long(q.size()) <= tcost_.rmax))
    return n;
  std::vector<TreeRowSeq> t(q.size());
  std::vector<char> on(q.size(), 0);
  const bool long_tree = patch::on(patch::tree_long) && q.size() == 1;  // (P4060: a lone sequence's round — as measured)
  for (size_t b = 0; b < q.size(); b++) {
    SpecSeq& s = *q[b];
    TreeRowSeq& r = t[b];
    r.qp = s.qp.data(), r.rate = cost_.rate, r.cap = s.cap, r.prob = s.temp > 0.f, r.side_scale = kTreeSideScale;
    r.spine_fixed = n[b];
    // tree rows: a drafted sequence's own drafts (whole: the side nodes' spine parents index them) and side candidates,
    // below kTreeMaxPos, its drafts verified by this round (core/spec: the source kept, drawn at this temperature),
    // without penalties or P808 masks (core/spec: those verify their chain)
    const Spec::QDraw& w = spec->qd.at(size_t(s.slot));
    on[b] = s.qp.size() == s.drafts.size() && s.drafts.size() <= size_t(kDflLenMax) && s.src_ok &&
            !(w.prob && !(w.t == s.temp)) && (long_tree || s.pos + kMaxSeqRows < kTreeMaxPos) && !s.penal() &&
            !spec->gm_on(s.slot);
    // (not a tree: its chain only — no walk rows past it; a drawn sequence's walk within its first kDflProbMax drafts:
    // P3390's 16th … 31st drawn drafts are not verified — the 16-row block's rows)
    r.drafts = on[b] ? int(std::min(s.drafts.size(), size_t(r.prob ? kDflProbMax : kDflLenMax))) : n[b];
    r.side = on[b] && !s.side.tok.empty() ? &s.side : nullptr;
  }
  // P4061: a lone greedy sequence's round to 32 rows (its chain too under P3390's 32-row block); a drawn one, and every
  // round of more sequences, to 16 · B as before
  const bool r32 = patch::on(patch::tree_rows32) && q.size() == 1 && !(q[0]->temp > 0.f);
  const std::vector<TreeRowPick> pk = tree_rows(t, r32 ? tcost32_ : tcost_);
  for (size_t b = 0; b < q.size(); b++) {
    if (!on[b]) continue;
    q[b]->spine_walk = pk[b].walk, q[b]->side_use = pk[b].side;
    if (!q[b]->side_use.empty()) tree_chains_ok(*q[b], n[b], pk[b].walk, q[b]->side_use);
  }
  return n;
}

// ---- the step ---------------------------------------------------------------------------------------------------
int Engine::mx8_rows() const {
  return !patch::on(patch::proj_mx8) ? 1 << 30 : patch::on(patch::proj_mx8_small) ? kMx8PfSmallRows : kMx8PfMinRows;
}

const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows, bool prefill,
                          bool verify, const SpecTree* tree) {
  const int B = int(slot.size()), M = int(ids.size()), S = c_.slots;
  if (B < 1 || B > S || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos.size()) != M)
    qlog::fail("step", "%d sequences, %d rows, %zu starts, %zu positions", B, M, ss.size(), pos.size());
  if (M > c_.max_rows || (!prefill && M > dec_rows_) || (verify && prefill))
    qlog::fail("step", "%d rows (%s%s; decode-kind ≤ %d)", M, prefill ? "prefill" : "decode", verify ? ", verify" : "",
               dec_rows_);
  const int D = std::min<int>(kGraphRows, c_.max_rows + kRowSlack);  // (the decode-size input arrays' rows)
  if (tree && (!verify || M > D || int(tree->par.size()) != M || int(tree->depth.size()) != M))
    qlog::fail("step", "tree verify: %d rows (≤ %d), verify %d, %zu parents, %zu depths", M, D, verify,
               tree->par.size(), tree->depth.size());
  std::vector<char> seen(S, 0);
  std::vector<long> end(B);
  std::vector<int> rslot(M), wpos, ass;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (!prefill && n > kAttnSpecRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows", b, sl, n);
    seen[sl] = 1;
    const int p0 = pos[ss[b]];
    if (p0 != hist_[sl]) qlog::fail("step", "slot %d: first position %d, history %ld", sl, p0, hist_[sl]);
    for (int j = 0; j < n; j++) {
      // (P813: a row at its depth's position, its parent an earlier row of its sequence one shallower)
      const int r = ss[b] + j, pr = tree ? tree->par[r] : r - 1;
      const bool ok = !tree ? pos[r] == p0 + j
                            : pos[r] == p0 + tree->depth[r] && (j ? pr >= ss[b] && pr < r &&
                                                                     tree->depth[r] == tree->depth[pr] + 1
                                                                  : tree->depth[r] == 0 && pr < 0);
      if (!ok) qlog::fail("step", "slot %d: positions not %s", sl, tree ? "the rows' depths" : "consecutive");
      rslot[r] = sl;
    }
    if (p0 + n > c_.ctx) qlog::fail("step", "slot %d: position %d past the context %ld", sl, p0 + n - 1, c_.ctx);
    end[b] = p0 + n;  // (P813: each row's K / V at its index position — rows ss[b] … at p0 …, as a chain's)
    if (tree) {  // the attention's chains: a row starts one unless its parent is the row before it; every later chain
                 // under a row of the first one (attn.h AttnRows::wpos — spec_lengths' tree_chains_ok)
      int f = 1;
      while (f < n && tree->par[ss[b] + f] == ss[b] + f - 1) f++;
      ass.push_back(ss[b]);
      for (int j = 0; j < n; j++) wpos.push_back(p0 + j);
      for (int j = f; j < n; j++) {
        const int pr = tree->par[ss[b] + j];
        if (pr == ss[b] + j - 1) continue;
        if (pr >= ss[b] + f) qlog::fail("step", "slot %d: tree row %d under row %d outside the first chain", sl, j,
                                        pr - ss[b]);
        ass.push_back(ss[b] + j);
      }
    }
  }
  tree_ = tree != nullptr;
  if (tree_) {  // padded with empty chains to M: the attention's launches hold M only (the graph's key)
    ba_ = int(ass.size()), bpad_ = M;
    ass.resize(size_t(bpad_) + 1, M);
  }
  // P2994 attn_dec_own: the G layers' decode-kind chunks follow each row's own position — every sequence (a tree step:
  // every chain) cut where attn_dec_tpc of its rows' positions steps, each part's key source its chain's first row
  // (AttnRows::src); taken by a tree step (its G view always the parts) or a plain step with a cut (the G layers then
  // as a tree step's chains: wpos = the positions — prep's kvw copy, no P2900 early loads)
  own_ = false;
  std::vector<int> gss, gsrc;
  if (!prefill && patch::on(patch::attn_dec_own)) {
    const std::vector<int>& cs = tree_ ? ass : ss;
    const int nc = tree_ ? ba_ : B;
    bool cut = false;
    for (int c = 0; c < nc; c++) {
      const int a = cs[size_t(c)], e = cs[size_t(c) + 1];
      gss.push_back(a), gsrc.push_back(a);
      for (int r = a + 1; r < e; r++)
        if (attn_dec_tpc(pos[size_t(r)]) != attn_dec_tpc(pos[size_t(r) - 1])) gss.push_back(r), gsrc.push_back(a), cut = true;
    }
    own_ = tree_ || cut;
    if (own_) {
      gss.resize(size_t(M) + 1, M), gsrc.resize(size_t(M) + 1, 0);  // (padded to M: empty parts)
      if (!tree_) wpos = pos;
    } else {
      gss.clear(), gsrc.clear();
    }
  }
  for (int r : vrows_)  // vision: given rows in prompt steps, rows of this step
    if (!prefill || r < 0 || r >= M) qlog::fail("step", "given embedding row %d (M %d, prefill %d)", r, M, prefill);
  std::vector<int> lr;
  if (all_logits) {
    for (int m = 0; m < M; m++) lr.push_back(m);
  } else if (!rows.empty()) {
    for (int r : rows)
      if (r < 0 || r >= M) qlog::fail("step", "logit row %d of %d", r, M);
    lr = rows;
  } else {
    for (int b = 0; b < B; b++) lr.push_back(ss[b + 1] - 1);
  }
  if (int(lr.size()) > c_.logit_rows) qlog::fail("step", "%zu logit rows > %d", lr.size(), c_.logit_rows);
  cache_->reserve(slot, end, s_);  // (KvFull before anything changed)
  M_ = M, B_ = B, R_ = int(lr.size()), prefill_ = prefill, verify_ = verify;
  lslot_.resize(lr.size()), lpos_.resize(lr.size());  // (server.checkpoint_resend: last_save's row)
  for (size_t r = 0; r < lr.size(); r++) lslot_[r] = rslot[size_t(lr[r])], lpos_[r] = pos[size_t(lr[r])];
  vpart_ = verify && spec && spec->part_only;  // P812: the round's accept from the parts (target() part)
  // P4795 off at run time with the whole-model cache made at load (a test's off arm): a prompt step starts from an empty
  // cache — every linear decoded once a step, as the two-layer cache does (stream order keeps earlier readers safe)
  if (dc_all_ && prefill && !patch::on(patch::fitq_dc_all)) fitq_dcache_clear();
  // P4735 qkvg_inq (with P4734's copies): a prompt step of ≥ mx8_rows() rows, no taps (they read x as bf16) — the
  // FFN boundaries hand layers 1 … 51 their q ‖ k ‖ v ‖ gate activation as MXFP8 in X's rows (layer.cc)
  xq_ = prefill && M >= mx8_rows() && tap_rows_.empty() && b_->XQ && !W_.L.empty() && W_.L[0].qkvg8.w &&
        patch::on(patch::qkvg_inq);
  // P4739 (the FITQ form, A8 prompt chunks): a prompt step of ≥ 512 rows (every call of it — a lane's ≥ 512 rows — past
  // the A8 GEMM's 64), no taps (they read x as bf16)
  aq_ = W_.fitq && prefill && M >= 512 && tap_rows_.empty() && (fitq_model().a8 || fitq_model().a8_pf) &&
        patch::on(patch::fitq_a8in);
  x8_ = aq_ && patch::on(patch::fitq_x8);  // (P4797)
  if (W_.fitq) prog_.set_row(b_->bX, ld8());
  // (P813: the largest logical position — the attention's; the rows' index positions only place K / V)
  pmax_ = tree_ ? *std::max_element(pos.begin(), pos.end()) : int(*std::max_element(end.begin(), end.end()) - 1);
  // the drafter's context rows: a decode-kind step's every row (one piece); a prefill-kind step's last ring_rows()
  // rows of each sequence (a piece each); none in a P813 tree step (side rows share positions: tree_commit writes the
  // kept rows')
  std::vector<dsk::CtxRow> meta;
  segs_.clear();
  if (dfl_ && !tree_) {
    const int tail = dfl_->d.ring_rows();
    std::vector<int> sp, ssl;
    for (int b = 0; b < B; b++) {
      const int n = ss[b + 1] - ss[b], t = prefill ? std::min(n, tail) : n, r0 = ss[b + 1] - t;
      // (contiguous pieces merged: a decode-kind step — and a prompt step whose sequences are all within the tail — is
      // one piece of every row, so a graph keyed by M bakes the same call)
      if (!segs_.empty() && segs_.back().row + segs_.back().n == r0 && segs_.back().n + t <= kDflCtxRows)
        segs_.back().n += t;
      else
        segs_.push_back(Seg{r0, int(sp.size()), t});
      for (int m = r0; m < ss[b + 1]; m++) sp.push_back(pos[m]), ssl.push_back(rslot[m]);
    }
    meta = dsk::Drafter::ctx_meta(sp, ssl);
  }
  // inputs: the decode-size row arrays for M ≤ kGraphRows, else the prefill-size ones
  const bool small = M <= D;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 10));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 11));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 12));
  d_meta_ = reinterpret_cast<dsk::CtxRow*>(si_.at(small ? 5 : 14));
  // the scheduling: decode path (graph parts, prefetch), prefill lanes (world 2), else the eager table
  enum { kEager, kDec, kLanes } mode = kEager;
  PMode pm;
  std::vector<int> lss;
  lanes_.clear();
  if (tap_rows_.empty() && !sync_mode() && !nv_) {
    const int gr = patch::on(patch::conc_rows256) ? kGraphRows : 128;  // (P4730)
    if (decode_path(M, !prefill, 64, patch::on(patch::conc_rows), std::min(c_.logit_rows, gr)) && M <= gr) {
      mode = kDec;
      pm.l2pf = patch::on(patch::l2pf) && (c_.world > 1 || patch::on(patch::l2pf_solo));  // (P4890: world 1's points)
      if (pm.l2pf) prog_.l2().configure(std::getenv(PLUS_ENV("L2PF")));  // "attn,ffn MiB[,delay µs[,GB/s]]"
      if (patch::on(patch::graph_split)) pm.cuts = prog_.auto_cuts(2, 3.0);
    } else if (c_.world > 1 && prefill && B == 1 && M >= (patch::on(patch::pf_lanes1k) ? 1024 : 2048) &&
               patch::on(patch::pf_lanes)) {
      // (P4731: from 1,024 rows — P146's 1,024-row last step, a fill of 1,024 … 2,047 rows; two lanes below 4096)
      // (world 1: no collectives to hide — the eager table; Ergo's rule: four lanes from 4096 rows, two below)
      const char* e = std::getenv(PLUS_ENV("PF_LANES"));
      const int want = std::clamp(e && *e ? std::atoi(e) : (M >= 4096 ? 4 : 2), 2, kMaxLanes);
      lanes_.plan(M, want, 64);
      lanes_.odd_last = true;  // (P261: the last lane's rows need not split evenly; kRowSlack rows past the step)
      // P4739's A8 step (aq_): every call takes ≥ 65 rows (layer.cc's q ‖ k ‖ v ‖ gate / gate ‖ up on the operand in X —
      // common fitq's prompt GEMM, pf_n: M > kDecMaxM 64). Lanes::plan leaves a last lane of the step's rest past
      // want lanes: 1 … 3 rows at M = 256j + 1 … 3 (≥ 4096, four lanes of M / 4) or 1 row at M = 128j + 1 (two lanes) —
      // e.g. a served fill of 6,401 rows (8,192 + 6,401 + 1,024 of a 15,617-token prompt, P146's point 1,024 before its
      // end) — whose calls the A8 GEMM does not take ('the A8 operand in X not taken (1 rows)', SparkModelBench P6 c4,
      // A–B 01-02). Such a lane joins the one before it: its rows run the prompt GEMM like every other prompt row
      // (lanes are the sub-steps a later chunk would be — a row's bits do not depend on its lane), the last lane odd
      // as Lanes::odd_last already allows. Other steps' lanes unchanged
      if (aq_ && lanes_.n() >= 3 && lanes_.rows(lanes_.n() - 1) <= 64) lanes_.b.erase(lanes_.b.end() - 2);
      if (lanes_.n() >= 2) {
        mode = kLanes, pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);
        if (patch::on(patch::pf_wave)) {  // (P713: the wavefront order — lane k XX_PF_WAVE segments, default 1, behind k − 1)
          const char* w = std::getenv(PLUS_ENV("PF_WAVE"));
          pm.wave = std::clamp(w && *w ? std::atoi(w) : 1, 1, 4);
        }
        for (int k = 0; k < lanes_.n(); k++) lss.push_back(0), lss.push_back(lanes_.rows(k));
      } else {
        lanes_.clear();
      }
    }
  }
  const StepInputs::Up up[] = {{d_ids_, ids.data(), size_t(M) * 4},
                               {d_pos_, pos.data(), size_t(M) * 4},
                               {d_rslot_, rslot.data(), size_t(M) * 4},
                               {d_ss_, ss.data(), size_t(B + 1) * 4},
                               {d_lr_, lr.data(), lr.size() * 4},
                               {d_meta_, meta.data(), meta.size() * sizeof(dsk::CtxRow)},
                               {d_wpos_, wpos.data(), wpos.size() * 4},
                               {d_ass_, ass.data(), ass.size() * 4},
                               {d_gss_, gss.data(), gss.size() * 4},
                               {d_gsrc_, gsrc.data(), gsrc.size() * 4},
                               {d_lss_, lss.data(), lss.size() * 4}};
  const bool graph = mode == kDec && patch::on(patch::step_graph);
  if (graph) si_.send_pinned(up, 10, size_t(si_.at(10) - si_.base()), s_);
  else si_.send(up, int(sizeof up / sizeof up[0]), s_);
  if (nv_) {  // vision: the given rows, and per step row its row of E (itself) or −1
    std::vector<int> vm(M, -1);
    for (int r : vrows_) vm[r] = r;
    CUDA_CHECK(cudaMemcpyAsync(d_vrows_, vrows_.data(), size_t(nv_) * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d_vmap_, vm.data(), size_t(M) * 4, cudaMemcpyHostToDevice, s_));
  }
  for (auto& [n, t] : taps_) t.fresh = false;  // (stale taps: not returned)
  chk_begin(s_);
  const auto& P = prog_.plan(M, pm);
  if (graph) {
    // (+ attention's long-context bit: the G layers' decode form follows the step's largest position — glim-u2; and
    // P2931's halves from kAttnSplitPos — glspeed4)
    // (+ the FITQ kernel switches a process may flip — P1420 / P1421 / P1422: a variant's own graphs)
    // (+ P2993 attn_dec_tree on a tree step: a variant's own graphs; P2994: the G layers' parts view)
    const long fq = long(patch::on(patch::fitq_dkw)) | long(patch::on(patch::fitq_wseq)) << 1 |
                    long(patch::on(patch::fitq_gluw)) << 2 | long(tree_ && patch::on(patch::attn_dec_tree)) << 3 |
                    long(own_) << 4;
    prog_.run(P, &graphs_, {long(prefill), M, B, R_, long(attn_dec_long(pmax_, kvh_, c_.kv_fmt)),
                            long(attn_dec_split(pmax_, kvh_)), long(vpart_), long(tree_), fq},
              patch::on(patch::graph_cache) ? size_t(c_.graph_cap) : size_t(32));
  } else {
    prog_.exec(P);
  }
  if (tl_ && !tl_->idle()) {  // *opt* logit_bias / tok_lp (kernels/lp/tok_lp.h): before anything draws from the rows
    std::vector<int> rs(lr.size());  // (logit row r: step row lr[r] — a P813 tree verify's rows too, in their order)
    for (size_t r = 0; r < lr.size(); r++) rs[r] = rslot[size_t(lr[r])];
    const bool part = vpart_ && c_.world > 1;  // (P812: LOGP's part rows; else LOG's full rows, the parts gathered)
    tl_->tail(part ? b_->LOGP : b_->LOG, part ? vocab_r_ : kVocab, R_, rs.data(), part, s_);
  }
  if (nv_) CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host vectors of the vision rows)
  const auto cnt = prog_.count(P);
  char bf[256];
  std::snprintf(bf, sizeof bf, "M %d · %s · %d parts · %d runs · %d collectives (%d async)%s", M,
                mode == kDec ? (graph ? "decode path, graph" : "decode path") : mode == kLanes ? "lanes" : "eager",
                cnt.parts, cnt.runs, cnt.colls, cnt.async, tree_ ? " · tree" : "");
  info_ = bf;
  if (std::getenv(PLUS_ENV("PLAN_DESC"))) desc_ = prog_.describe(P);
  nv_ = 0, vemb_ = nullptr, vrows_.clear();
  if (verify) {  // commit() keeps a prefix of each sequence's rows (histories only); tree_commit its path
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0), vss_.assign(ss.begin(), ss.end() - 1);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b];
  } else {
    for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
  }
  return b_->LOG;
}

void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];  // every cache row is positional: the rejected rows are rewritten later
  }
}

// P813: the tree step wrote row i of a sequence at position p0 + i and no drafter context rows. The kept path's row
// path[j] (depth j: its K / V rotated at p0 + j) → position p0 + j in every layer's cache (attn_kv_move, in path order),
// then the drafter's context rows of the kept rows from their taps (gathered past the step's rows in TAP: one ctx call,
// each row the bits a decode-kind step's ctx op gives it — core/drafter.cc ctx_dev's row-wise kernels)
void Engine::tree_commit(const std::vector<int>& slots, const std::vector<int>& keep,
                         const std::vector<std::vector<int>>& path) {
  if (slots.size() != keep.size() || path.size() != slots.size())
    qlog::fail("commit", "tree: %zu slots, %zu counts, %zu paths", slots.size(), keep.size(), path.size());
  std::vector<int> taps, mv, sp, ssl;
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    const std::vector<int>& pt = path[i];
    if (keep[i] < 1 || keep[i] > vn_[b] || int(pt.size()) != keep[i] || pt[0] != 0)
      qlog::fail("commit", "slot %d keeps %d of %d rows (path of %zu)", slots[i], keep[i], vn_[b], pt.size());
    const int p0 = vp0_[b];
    for (int j = 0; j < keep[i]; j++) {
      if (j && (pt[j] <= pt[j - 1] || pt[j] >= vn_[b])) qlog::fail("commit", "slot %d: path row %d", slots[i], pt[j]);
      if (pt[j] != j) mv.insert(mv.end(), {slots[i], p0 + pt[j], p0 + j});
      taps.push_back(vss_[b] + pt[j]), sp.push_back(p0 + j), ssl.push_back(slots[i]);
    }
    hist_[slots[i]] = p0 + keep[i];
  }
  const int nm = int(mv.size() / 3), K = int(taps.size());
  const int D = std::min<int>(kGraphRows, c_.max_rows + kRowSlack);
  if (K > D || (dfl_ && M_ + K > c_.max_rows + kRowSlack))
    qlog::fail("commit", "tree: %d kept rows (≤ %d, TAP rows %d + %d)", K, D, M_, K);
  int* d_taps = reinterpret_cast<int*>(tin_.at(0));
  int* d_mv = reinterpret_cast<int*>(tin_.at(1));
  const StepInputs::Up up[] = {{d_taps, taps.data(), taps.size() * 4}, {d_mv, mv.data(), mv.size() * 4}};
  tin_.send_pinned(up, 2, size_t(tin_.at(1) - tin_.base()) + mv.size() * 4, s_);
  attn_kv_move(d_kvl_, kLayers, kvh_, d_mv, nm, s_);
  if (dfl_) {
    bf16* g = b_->TAP + size_t(M_) * kTapsW;  // (TAP's rows past the step's: free until the next step)
    gather_rows(b_->TAP, long(kTapsW) * 2, d_taps, K, g, long(kTapsW) * 2, kTapsW * 2, s_);
    dfl_->d.ctx(g, sp, ssl, s_, sw());
  }
}

void Engine::reset(int slot) {
  if (slot < 0 || slot >= c_.slots) qlog::fail("reset", "slot %d", slot);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  cache_->reset(slot, s_);
  hist_[slot] = 0;
  vslots_.clear();
  if (tl_) tl_->clear(slot);  // (logit_bias / tok_lp: reset clears them)
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int slot, long n) {
  if (slot < 0 || slot >= c_.slots || n < 0 || n > hist_[slot]) qlog::fail("history", "slot %d to %ld", slot, n);
  hist_[slot] = n;
  vslots_.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(ids, pos, sl, ss, true, {}, false, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    for (size_t b = 0; b < q.size(); b++) sl[b] = q[b]->slot;
    commit(sl, keep);
  };
  if (dfl_) {
    t.draft = [this](const std::vector<SpecSeq*>& q) {
      dsk::Switches w = sw();
      w.block16 = !long_block(q);  // (P3390: a load block of 32 — else not read)
      dfl_->d.draft(q, spec, c_.ctx, s_, w);
    };
    t.lengths = [this](const std::vector<SpecSeq*>& q) { return spec_lengths(q); };
    // P813 (whatever the patch now: the drafter fills SpecSeq::side only while it is on — sw() — so a round without
    // side rows calls verify / commit as before)
    t.tree_verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                           const std::vector<int>& ss, const SpecTree& tr) {
      return step(ids, pos, sl, ss, true, {}, false, true, &tr);
    };
    t.tree_commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                           const std::vector<int>& keep, const std::vector<std::vector<int>>& path) {
      std::vector<int> sl(q.size());
      for (size_t b = 0; b < q.size(); b++) sl[b] = q[b]->slot;
      tree_commit(sl, keep, path);
    };
  }
  if (patch::on(patch::dist_sample) && c_.world > 1) {  // P812: the accept from this rank's part (the head's LOGP)
    t.part = [this]() { return SpecTarget::Part{b_->LOGP, vocab_r_, c_.rank * vocab_r_, vocab_r_}; };
    t.full = [this]() -> const float* {
      const long hw = long(vocab_r_) * 4;
      const AgPiece pp{b_->LOGP, b_->LOG, hw, 2 * hw, 0, hw, int(hw)};
      comm_->all_gather_rows(&pp, 1, R_, s_);
      return b_->LOG;
    };
    t.xchg = [this](const void* a, void* b, size_t n) {
      comm_->all_gather_f32(static_cast<const float*>(a), static_cast<float*>(b), n / 4, s_);
    };
  }
  if (comm_ && comm_->world() > 1) {  // P816 spec_agree (common core/spec round): rank 0's verify counts and verified
    // drafts on every rank — the round's n ints all-gathered on the main stream (4 bytes a value, the rank order), rank
    // 0's part back; the buffer grows to the largest round (every rank alike: the same n at the same call)
    t.agree = [this](int* v, int n) {
      const int W = comm_->world();
      const size_t need = size_t(W + 1) * size_t(n) * 4;
      if (need > agree_cap_) {
        CUDA_CHECK(cudaStreamSynchronize(s_));
        if (agree_buf_) CUDA_CHECK(cudaFree(agree_buf_));
        CUDA_CHECK(cudaMalloc(&agree_buf_, need));
        agree_cap_ = need;
      }
      int* send = agree_buf_ + size_t(W) * n;
      CUDA_CHECK(cudaMemcpyAsync(send, v, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
      comm_->all_gather_f32(reinterpret_cast<const float*>(send), reinterpret_cast<float*>(agree_buf_), size_t(n), s_);
      CUDA_CHECK(cudaMemcpyAsync(v, agree_buf_, size_t(n) * 4, cudaMemcpyDeviceToHost, s_));  // (rank 0's part)
      CUDA_CHECK(cudaStreamSynchronize(s_));
    };
  }
  return t;
}

long Engine::ckpt_restore(int slot, int id) {
  const long q = cache_->ckpt_restore(slot, id, hist_.at(slot), s_);
  if (q < 0) return q;
  hist_[slot] = q;
  vslots_.clear();
  return q;
}
// server.checkpoint_resend (model.h): the state after a prompt's LAST step + that step's logit row of its last row
bool Engine::last_save(int slot, int id) {
  last_.erase(id);
  if (slot < 0 || slot >= c_.slots) qlog::fail("ckpt", "last_save: slot %d", slot);
  const long L = hist_.at(slot);
  int r = -1;  // (the slot's logit row of the last step at L − 1: only right after a prompt step that ended at L)
  if (prefill_ && !verify_ && !tree_)
    for (size_t i = 0; i < lslot_.size(); i++)
      if (lslot_[i] == slot && lpos_[i] == L - 1) r = int(i);
  if (L < 1 || r < 0 || (tl_ && !tl_->idle())) {  // (a tail ran: the rows hold bias entries — not the head's own)
    cache_->ckpt_drop(id);
    return false;
  }
  if (!cache_->ckpt_save(slot, id, L, s_)) return false;
  std::vector<float> lg(kVocab);
  CUDA_CHECK(cudaMemcpyAsync(lg.data(), LOG_ + size_t(r) * kVocab, size_t(kVocab) * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  last_[id] = {L, std::move(lg)};
  return true;
}

long Engine::last_load(int slot, int id) {
  const auto it = last_.find(id);
  if (slot < 0 || slot >= c_.slots || it == last_.end() || cache_->ckpt_pos(id) != it->second.first ||
      cache_->ckpt_slot(id) != slot)
    return -1;
  const long L = it->second.first;
  const long q = ckpt_restore(slot, id);
  if (q < 0) return q;
  if (q != L) qlog::fail("ckpt", "last_load: buffer %d restored at %ld, saved at %ld", id, q, L);
  // logit row 0: the LAST step's row as its head and gather left it, then the step's tail (step(): before anything
  // draws from the rows) — the cold read's row whatever entries the slot gets later
  CUDA_CHECK(cudaMemcpyAsync(LOG_, it->second.second.data(), size_t(kVocab) * 4, cudaMemcpyHostToDevice, s_));
  R_ = 1;
  lslot_.assign(1, slot), lpos_.assign(1, int(L - 1));
  if (tl_ && !tl_->idle()) tl_->tail(LOG_, kVocab, 1, &slot, false, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return L;
}

void Engine::disk_placed(int dst, long q) {
  if (dst < 0 || dst >= c_.slots || hist_.at(dst)) qlog::fail("prefix", "placed: slot %d holds %ld positions", dst, long(hist_.at(dst)));
  hist_[dst] = q;
}
long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (hist_.at(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, hist_[dst]);
  const long q = cache_->ckpt_share(dst, id, hist_.at(src), s_);
  if (q >= 0) hist_[dst] = q;
  return q;
}

// ---- memory (DeepSeek-V4.1 1.0.2 / Mistral 5 Nano's form) -------------------------------------------------------------
std::vector<double> Engine::mem_free() {
  auto f = PLUS_NS::mem_free(*comm_, s_);
  if (c_.mem_hard_gib > 0) {  // below the hard floor on any rank: no new step graphs (every rank: the same values)
    const bool hold = *std::min_element(f.begin(), f.end()) < c_.mem_hard_gib;
    if (hold != graphs_.holding())
      qlog::warn("graphs", "rank%d · %s (server.memory_hard_floor_gib %.1f)", c_.rank,
                 hold ? "below the hard floor: no new step graphs, new shapes run eagerly" : "above the hard floor: "
                 "step graphs captured again", c_.mem_hard_gib);
    graphs_.hold(hold);
  }
  if (graphs_.made() >= graphs_said_ + 16) {  // every 16 captures: the cache's count against its cap
    graphs_said_ = graphs_.made();
    qlog::info("graphs", "rank%d · %zu step graphs kept (cap %d) · %ld captured · %ld let go", c_.rank, graphs_.held(),
               patch::on(patch::graph_cache) ? c_.graph_cap : 32, graphs_.made(), graphs_.made() - long(graphs_.held()));
  }
  return f;
}

double Engine::mem_reclaim(const std::function<void()>& also) {
  // the step graphs outside the warm-up set and every draft graph let go (captured again at their next use: the same
  // kernels, the same bits), the binding's also, then the heap's free pages (malloc_trim)
  return PLUS_NS::mem_reclaim([this] {
    if (warm_pinned_) graphs_.drop_unpinned();
    else graphs_.clear();
    if (dfl_) dfl_->d.drop_graphs();
  }, [&] {
    if (also) also();
    malloc_trim(0);
  });
}

// the serving decode / verify shapes the warm-up runs (eager, then the graph captured and launched): B = 1, 4 and every
// slot, one row a sequence (plain decoding) and the drafter's full verify (16 rows a sequence), and a lone request's
// P168 copy rounds past it (B 1 × 32 and × 64 rows: copy widths 8 → 16 → 32 → 64 rows up to decode.copy_rows) — within
// the decode path's rows; the rest of the shapes up to graph_cap are reserved at the warm-up's size a graph (post-load
// check)
void Engine::warm() {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  // prompt_lp's tile (kernels/lp: [128][this rank's vocabulary part] fp32) now, before the pool takes the room left
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);
  int steps = 0;
  double took[2] = {0, 0};
  std::vector<int> Bs{1};
  for (int b : {4, c_.slots})
    if (b > Bs.back() && b <= c_.slots) Bs.push_back(b);
  for (int B : Bs) {
    std::vector<int> Ns{1};
    if (dfl_) Ns.push_back(dblock());
    if (dfl_ && B == 1) Ns.insert(Ns.end(), {kMaxSeqRows / 2, kMaxSeqRows});  // (copy rounds: one request alone)
    for (int rows : Ns) {
      const bool ver = rows > 1;
      if (B * rows > std::min(c_.logit_rows, kGraphRows) || B * rows > dec_rows_) continue;
      for (int rep = 0; rep < 2; rep++) {
        std::vector<int> ids, pos, slot, ss{0};
        for (int b = 0; b < B; b++) {
          for (int j = 0; j < rows; j++) ids.push_back(1000 + 7 * b + j), pos.push_back(j);
          slot.push_back(b), ss.push_back(ss.back() + rows);
        }
        const double a = mem_available_gib();
        step(ids, pos, slot, ss, ver, {}, false, ver);
        for (int b = 0; b < B; b++) reset(b);
        took[rep] += a - mem_available_gib();
        steps++;
      }
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  warm_graphs_ = graphs_.held(), warm_graph_gib_ = std::max(0.0, took[1]), graphs_said_ = graphs_.made();
  qlog::ok("engine", "rank%d · warm-up · %d decode / verify steps · %.1f s · MemAvailable %.1f → %.1f GiB (eager runs "
           "%.2f · %zu graphs, %zu nodes %.2f)", c_.rank, steps,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, mem_available_gib(), took[0],
           graphs_.held(), graphs_.nodes(), took[1]);
}

void Engine::warm_end(double rounds_gib, long draft_made) {
  const size_t n0 = warm_graphs_;
  graphs_.pin();
  warm_graphs_ = graphs_.held();  // (the serving rounds' steps may have captured shapes the warm-up loop had not)
  if (n0 > 0) warm_graph_gib_ *= double(warm_graphs_) / double(n0);  // (the same size a graph)
  warm_draft_graphs_ = size_t(std::max(0L, draft_made));
  draft_graph_gib_ = draft_made > 0 ? std::max(0.0, rounds_gib) / double(draft_made) : 0.0;
  // the sizes as the rank that read the most (the same graphs on every rank)
  const auto g = all_ranks(*comm_, float(warm_graph_gib_), s_);
  const auto d = all_ranks(*comm_, float(draft_graph_gib_), s_);
  warm_graph_gib_ = *std::max_element(g.begin(), g.end()), draft_graph_gib_ = *std::max_element(d.begin(), d.end());
  warm_pinned_ = true;
  graphs_said_ = graphs_.made();
}

double Engine::draft_budget_gib() const {  // every draft graph up to the drafter's cap (mem_reclaim drops them all)
  if (dfl_ && patch::on(patch::draft_graph)) return double(kDraftGraphCap) * draft_graph_gib_;
  return 0.0;
}

double Engine::graph_budget_gib() const {  // (core/post_load.h; no graphs or no warm-up: 0)
  return PLUS_NS::graph_budget_gib(patch::on(patch::step_graph), patch::on(patch::graph_cache) ? c_.graph_cap : 32,
                                   long(warm_graphs_), warm_graph_gib_);
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  const size_t n = PLUS_NS::kv_pool_init(*comm_, *cache_, pool_.get(), reserve_gib, max_gib, c_.ctx, s_);
  // the post-load check (the server's hard floor): what this rank still takes after start — its step graphs up to the
  // cap at the warm-up's measured size each, the draft graphs, rank 0's HTTP process, a dip (cfg.extra)
  std::vector<std::pair<std::string, double>> takes{
      {"step graphs " + std::to_string(warm_graphs_) + " → " +
           std::to_string(patch::on(patch::graph_cache) ? c_.graph_cap : 32), graph_budget_gib()}};
  if (dfl_ && warm_pinned_) takes.push_back({"draft graphs → " + std::to_string(kDraftGraphCap), draft_budget_gib()});
  takes.push_back({"rank 0 server", c_.rank == 0 ? c_.mem_rank0_gib : 0.0});
  takes.push_back({"dip", c_.mem_dip_gib});
  post_load_check(*comm_, c_.mem_hard_gib, takes, s_);
  return n;
}

// ---- vision -----------------------------------------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows, const bf16* emb) {
  if (rows.size() > size_t(c_.max_rows)) qlog::fail("step", "%zu given embedding rows > %d", rows.size(), c_.max_rows);
  if (emb && vis_ && rows.size() > size_t(vis_->stage_rows()))
    qlog::fail("step", "%zu given embedding rows > %d staging rows", rows.size(), vis_->stage_rows());
  vrows_ = rows, nv_ = int(rows.size()), vemb_ = emb;
}

// ---- taps (tests) -------------------------------------------------------------------------------------------------------
void Engine::set_taps(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (int r : rows)
    if (r < 0 || r >= c_.max_rows) qlog::fail("taps", "row %d", r);
  tap_rows_ = rows;
  if (rows.empty()) return;
  if (int(rows.size()) > tap_cap_) {
    if (d_tap_rows_) CUDA_CHECK(cudaFree(d_tap_rows_));
    tap_cap_ = std::max<int>(int(rows.size()), 256);
    d_tap_rows_ = dmalloc<int>(tap_cap_);
  }
  CUDA_CHECK(cudaMemcpy(d_tap_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
}

void Engine::tap(const std::string& k, const void* src, size_t row, std::vector<long> shape, int dtype, cudaStream_t s,
                 size_t ld) {
  const size_t n = tap_rows_.size();
  Tap& t = taps_[k];
  if (t.row != row || t.cap < n) {
    if (t.d) CUDA_CHECK(cudaFree(t.d));
    t.cap = std::max<size_t>(n, 64), t.row = row;
    CUDA_CHECK(cudaMalloc(&t.d, t.cap * row));
  }
  t.shape = shape, t.dtype = dtype, t.fresh = true;
  gather_rows(src, long(ld ? ld : row), d_tap_rows_, int(n), t.d, long(row), int(row), s);
}

std::vector<Engine::TapOut> Engine::taps() {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const long n = long(tap_rows_.size());
  std::vector<TapOut> v;
  for (auto& [name, t] : taps_) {
    if (!t.fresh) continue;
    std::vector<long> sh{n};
    sh.insert(sh.end(), t.shape.begin(), t.shape.end());
    v.push_back(TapOut{name, t.d, sh, t.dtype});
  }
  return v;
}

}  // namespace PLUS_NS
