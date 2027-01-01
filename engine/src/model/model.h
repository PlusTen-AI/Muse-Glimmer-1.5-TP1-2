// model.h — Muse Glimmer 1.5 30B (NVFP4) on this rank, the target model on the frame (core/program + core/cache +
// core/spec): world 1 (one GB10: every tensor whole) or world 2 (TP2: heads, FFN columns and the vocabulary split —
// tools/tensor_table.py --world 1|2). Math: docs/model.md (SGLang PR #59492 @871b8b40 the numerics; vLLM PR #75696,
// transformers muse_glimmer the structure). Load: model/load.h. This file: the engine's API; layer.h: the step's buffers;
// layer.cc: the op table; model.cc: the step, caches, speculative target, drafter, vision, memory.
//
// The forward (per step: rows m < M of B sequences, each sequence's rows consecutive positions from its slot's history;
// 52 layers [S S S G] × 13 — S: sliding window 2048 + RoPE, G: global NoPE; the residual h one bf16 stream):
//   pre    the step's RoPE table (attn_rope) · the NVFP4 embedding (this rank's vocabulary rows, 0 elsewhere → bf16
//          all-reduce at world 2: one rank's row + zeros, exact; media rows: the vision tower's rows on the tower's rank,
//          zeros on the other) → h = bf16(rms(e)) (weightless embed_norm; media rows as they are) → x = layer 0's
//          input_layernorm
//   layer  q ‖ k ‖ v ‖ gate = one W4A16 Lin (this rank's heads) → attention (kernels/attn: qk-norm, RoPE on S, the KV
//          row: S bf16, G by kv_dtype, window / global softmax, σ(gate)) → o_proj W4A16 (this rank's K columns: a
//          partial → bf16 all-reduce at world 2) → boundary (post-attention norm (1 + w, ε 1e-8), + h, pre-FFN norm → x)
//          → gate ‖ up W4A4 (x quantized NVFP4 with the weight's G; SwiGLU quantized for down in the epilogue: kEpiGluQ)
//          → down W4A4 (this rank's K columns: a partial → bf16 all-reduce) → boundary (post-FFN norm, + h, the next
//          input_layernorm — or the final norm after layer 51 → x = the head's input; after layers 1 / 13 / 25 / 37 / 49
//          the new h also into the drafter's taps)
//   post   the drafter's context rows from the taps (DFlash-2: fc → hidden_norm → each draft layer's K / V into its ring)
//          · the head: the logit rows of x → lm_head W4A16 (this rank's vocabulary rows, fp32) → × 0.196 → 20·tanh(·/20)
//          → all-gather of the vocabulary halves at world 2 → [R][202048] fp32 on every rank
// All-reduces bf16 (two ranks: order-free). Every kernel deterministic and batch-invariant; a step's kind (prompt chunk
// vs decode / verify) is the caller's flag (iface kinds: PROMPT / LAST / INJECT prefill-kind, DECODE / VERIFY decode-kind),
// never inferred from M. Prefill-kind and decode-kind attention differ in the last bits (one pass vs chunk partials).
// Caches (core/cache): G layers' KV rows by position (pos kind, one page a slot), S layers' rings of kAttnRing rows (ring
// kind), the drafter's rings (ring kind) — every row positional: a rejected verify row is rewritten before it is read,
// nothing rolls back (commit moves the history only).
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/attn/attn.h"
#include "kernels/gemm/gemm.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/lp/lp.h"
#include "kernels/lp/tok_lp.h"
#include "model/dfl_len.h"
#include "model/dflash.h"
#include "model/load.h"
#include "model/vision.h"

namespace PLUS_NS {

// rows of one sequence in a verify step at most: a P168 copy round's (server decode.copy_rows ≤ 64 — the last token + 63
// copied; DeepSeek-V4.1's kSpecRows, ERNIE's 64 beside a 16-row drafter); a DFlash-2 round verifies ≤ kDflBlock (16) of
// them. Every cache already holds one such step past its window (the S layers' rings kAttnWindow + 64, the drafter's
// window + block + 64: core/drafter.h ring_rows), the attention takes kAttnSpecRows a sequence — no state grows with it
constexpr int kMaxSeqRows = kAttnSpecRows;
static_assert(kMaxSeqRows == 64 && kDflBlock <= kMaxSeqRows && kAttnRing >= kAttnWindow + kMaxSeqRows,
              "server/model.py VERIFY_ROWS names this value (64)");
constexpr int kGraphRows = 256;    // decode-path steps (P201 graphs, P530 concurrent rows; 128 with P4730 off)
// P813 spec_tree: a sequence's round verifies side rows only below this position. A tree step reads the KV of each of
// its chains (attn.h AttnRows::wpos) — the G layers' rows once a chain; the round-cost table (draft_init, measured at
// 8K) holds one read a sequence. From here a chain's G rows (13 · position · row bytes: TP1 512, TP2 256 B fp8) pass ~1 %
// of a round's ms [estimate: bytes at 273 GB/s against the 8K rounds, TP1 ~95, TP2 ~50 ms] — the table no longer
// prices a side row, so the rounds stay chains there
constexpr long kTreeMaxPos = 32768;
constexpr float kLongBlockAt = 12.f;  // P3390: a greedy slot's average tokens a round that asks for the 32-row block
// P4060 tree_long (default on): no such bound — P2993's tree groups read the keys below the tree's first position once for every
// chain of a row tile (the reason above gone: a side chain no longer reads the G rows again), so a tree round's cost past
// 32K is its chain's plus its rows' own tiles; tree rounds at every position (P2994's own-position cut at each chain)
// P813: a side node's value factor in the rows rule (core/tree.h TreeRowSeq::side_scale): the measured acceptance of
// DFlash-2 side rows over their conf (0.35–0.39 on Glimmer's prose / code lattices, g54-tree 12-28 replay)
constexpr float kTreeSideScale = 0.37f;
constexpr int kTreeSide = 48;      // side candidates a sequence the drafter ranks (core/drafter.h Switches::tree)
constexpr int kRowSlack = 64;      // activation rows past max_rows (P261 Lanes::odd_last: the last rank's part of an odd
                                   // last lane runs past the step)
constexpr int kMaxLanes = 8;
constexpr int kTapsW = kDflTaps * kHidden;  // the drafter's taps a row: [5][6656] bf16

struct EngineCfg {
  std::string model_dir, table;
  int world = 2;  // 2: the pair (TP2), 1: one GPU (the table's --world 1)
  int rank = 0;
  std::string head_ip;
  int port = 29611;
  std::string links;      // this rank's rails (iface cfg.links; core/transport.h parse_links)
  int slots = 4;          // sequences with resident caches
  long ctx = 32768;       // positions a slot holds at most
  int max_rows = 8192;    // rows a step (the prefill chunk)
  int logit_rows = 64;    // rows a step may return logits for (decode / verify: slots × 16)
  bool draft = false;     // make the DFlash-2 drafter (init's cfg.draft and P3301 dflash2; its files readable)
  std::string draft_dir;  // its folder (cfg.extra draft_dir; empty: MG15_DFLASH2's folder, /draft, beside the checkpoint)
  int kv_fmt = kAttnKvFp8;  // [model] kv_dtype: the G layers' KV, kAttnKvFp8 (default, 12-26) | kAttnKvNvfp4 |
                            // kAttnKvBf16 (the S layers' and the drafter's: bf16 always)
  // step graphs kept with P531 graph_cache (least recently used out; serve.model.toml [model] graph_cap)
  int graph_cap = 128;
  // [model] ablit (cfg.extra ablit): OpenUncensored's edit file as this rank sees it — empty: off (the forward as
  // always); else model/load.h load_ablit and the boundaries' a − s·v·(vᵀa) (kernels/glue post_add_norm)
  std::string ablit;
  // the server's memory floors (cfg.extra): the hard floor (below it: no new step graphs; the post-load check), rank
  // 0's HTTP process growth, a dip
  double mem_hard_gib = 0, mem_rank0_gib = 0, mem_dip_gib = 0;
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // One step. ids / pos [M] (positions consecutive per sequence, the first at the slot's history), slot [B],
  // seq_start [B + 1] (host). prefill: the step's kind (prefill-kind kernels) — false for decode-kind rows (decode,
  // verify; each sequence ≤ kAttnSpecRows rows). Logit rows: every row (all_logits), else `rows` (step rows, any order)
  // if not empty, else the last row of each sequence. Returns device fp32 [R][kVocab] on every rank (valid until the
  // next step). verify: a decode-kind step whose rows commit() may cut (histories only).
  // tree (P813 spec_tree, a verify only; null: positions consecutive): the round's tree rows (core/spec.h
  // SpecTarget::tree_verify) — pos[r] = p0 + depth, each row's K / V at p0 + (r − seq_start[b]); commit with
  // tree_commit
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows, bool prefill,
                    bool verify = false, const SpecTree* tree = nullptr);
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return LOG_; }
  // the last decode-kind step: keep[b] of its rows of sequence b (≥ 1)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  // P813: the last tree verify's kept rows — path[b] (rows of sequence b, increasing, path[b][0] = 0, keep[b] of them):
  // row path[b][j] → position p0 + j (every layer's K / V moved where path[b][j] ≠ j, the drafter's context rows of
  // the kept rows), the histories
  void tree_commit(const std::vector<int>& slots, const std::vector<int>& keep,
                   const std::vector<std::vector<int>>& path);
  void reset(int slot);
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: back to n positions (rows past n are rewritten by the next steps)
  // the round loop's target (core/spec.h): reserve / verify / commit, the DFlash-2 drafts and the verify lengths
  // (model/dfl_len.h: the 12-13 drafter rule over draft_init's round-cost table)
  SpecTarget target();
  bool drafter() const { return dfl_ != nullptr; }
  int drafts() const { return dfl_ ? dfl_->d.drafts() : 0; }
  int dblock() const { return dfl_ ? dfl_->d.drafts() + 1 : kDflBlock; }  // a draft forward's block (P3390: 16 or 32)
  Dflash2* dflash() { return dfl_.get(); }
  void set_cost(const DflCost& c);  // draft_init's round-cost table (empty: per-sequence rule)
  dsk::Switches sw() const;         // P751 / P3108 / P3110 / P3109 / P684 / P809 / P813
  Spec* spec = nullptr;  // the binding's round loop

  // P146 prefix checkpoints (core/cache.h: the rings are ring kinds — their rows below q copied)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id) {
    last_.erase(id);
    return cache_->ckpt_save(slot, id, hist_.at(slot), s_);
  }
  // server.checkpoint_last (the binding's ckpt_save_at): right after a prompt's last step that read past q, the slot's
  // state at q — the rings' rows a later step from q reads are the ones a step ending at q leaves (each ring keeps
  // kAttnRing − kAttnWindow = 64 rows beyond its window, the drafter's more: a row past q lands in the slot of position
  // q − ring rows, outside every later window). More rows past q than that: false, the buffer emptied
  bool ckpt_save_at(int slot, int id, long q) {
    last_.erase(id);
    const long h = hist_.at(slot);
    if (q < 1 || q > h || h - q > kAttnRing - kAttnWindow) {
      cache_->ckpt_drop(id);
      return false;
    }
    return cache_->ckpt_save(slot, id, q, s_);
  }
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  // [prefix] (tests/bind/disk_bind.h): a reset slot whose caches a disk load filled up to q — its history, as ckpt_share
  void disk_placed(int dst, long q);
  void ckpt_drop(int id) { last_.erase(id), cache_->ckpt_drop(id); }
  // server.checkpoint_resend (the binding's *opt* last_save / last_load, docs/iface.md §1.2; Mistral 5 Flash's form):
  // last_save right after a LAST step that ended slot's prompt at L (the step's logit row of its last row, no
  // spec_begin yet) — its state at L (every cache and ring as the step left them: the drafter's context rows of the
  // prompt are in, DFlash-2 holds no other row) into buffer id, and that logit row (fp32 [kVocab], as the head and its
  // gather left it) on the host beside it → false: buffer id empty (no such row, or a logit tail ran on the step's
  // rows: logit_bias / tok_lp entries change them in place). last_load: buffer id restored into slot (ckpt_restore),
  // the row put back as logit row 0 and the step's tail on it — spec_begin(slot, …, lrow 0) draws the first token and
  // drafts of the cold read → L, or −1 (nothing changed)
  bool last_save(int slot, int id);
  long last_load(int slot, int id);
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }

  // vision (model/vision.h): the tower on the rank that holds it (null on the other); set_input_embeds: the next
  // step's rows whose input is the given row, emb device bf16 [rows][6656] on the tower's rank (the staging rows), null
  // on the other (zeros: the embedding's all-reduce gives the rows exactly). The next step() only (a prompt step: eager,
  // no lanes, never a graph). The rows replace h after embed_norm (no norm on them: TF :885, VL :1878).
  Vision* vision() { return vis_.get(); }
  void set_input_embeds(const std::vector<int>& rows, const bf16* emb);

  // ---- memory (DeepSeek-V4.1 / Mistral 5 Nano's form) --------------------------------------------------------------
  size_t kv_pool_init(double reserve_gib, double max_gib);  // P125: the pool after the warm-up, then the post-load check
  void warm();                       // the serving decode / verify shapes' eager runs and graph captures
  void warm_end(double rounds_gib, long draft_made);  // the warm-up's graphs: the kept set (model.h of Nano)
  std::vector<double> mem_free();    // MemAvailable GiB of every rank (a collective); below the hard floor: no new graphs
  double mem_reclaim(const std::function<void()>& also = {});
  // P3352's factor at the first start (server/lrbuild.py; model/lrhead.cc): attached on every rank or none (a
  // collective; tag: lr_b.bin's sha256, 24 bits — ranks with different factors are logged) → "" or why not; the draft
  // states' dump on (prefix, ring rows) / off ("": written to <prefix>.r<rank>.bin, the ring freed), its rows so far
  std::string draft_lr(const std::string& dir, long tag);
  void draft_gdump(const std::string& prefix, int cap);
  long draft_gdump_rows();
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  size_t weight_bytes() const { return W_.bytes; }

  Comm& comm() { return *comm_; }
  int world() const { return c_.world; }
  int rank() const { return c_.rank; }
  cudaStream_t stream() const { return s_; }
  Caches& caches() { return *cache_; }
  const EngineCfg& cfg() const { return c_; }
  const bf16* hidden() const;  // the last step's final-norm rows [M][6656] (the head's input)
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it (every prompt step computes every row's
  // final-norm row: no prompt_lp_next)
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  // *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; kernels/lp/tok_lp.h, model/lp.cc): the slots' bias
  // entries and kept raw rows on every step's logit rows (step(), after the head and its gather — P812's verify parts
  // when it kept them), the drawn tokens' records over the kept rows of the last step (a collective)
  TokLp& tok_lp();
  LpOut tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top);
  std::string plan_info(bool full) const { return info_ + (full ? "\n" + desc_ : std::string()); }
  std::string table() const { return prog_.table(); }

  // ---- tests ------------------------------------------------------------------------------------------------------
  // taps (eager steps only): rows of the step (empty: off) → after each step the reference's keys
  // (tools/ref/mg15_ref.py): embed_raw, embed, L<l>.a / .y / .h1 / .m / .z / .h, hN — every row's [6656] bf16
  void set_taps(const std::vector<int>& rows);
  struct TapOut {
    std::string name;
    const void* d;
    std::vector<long> shape;  // [rows, …]
    int dtype;                // 0 bf16, 1 fp32
  };
  std::vector<TapOut> taps();

  struct Bufs;  // layer.h
  // (layer.cc's op lambdas) ld: the source's row stride in bytes, 0 = row_bytes
  void tap(const std::string& name, const void* src, size_t row_bytes, std::vector<long> shape, int dtype,
           cudaStream_t s, size_t ld = 0);
  bool tapping(const PCtx& c) const { return !tap_rows_.empty() && c.lane < 0 && c.sid == 0; }

 private:
  EngineCfg c_;
  int kvh_ = 1, qcols_ = 2048, qkvg_ = 4352, ffn_r_ = kFfn / 2, vocab_r_ = kVocab / 2;
  int row_kv_ = 256, row_ring_ = 512;  // bytes of a G layer's KV row (kv_fmt), of an S layer's (bf16: ring, kvw)
  std::unique_ptr<Weights> w_;
  int* agree_buf_ = nullptr;  // P816 (target().agree): [world + 1][n] ints — gathered, then this rank's
  size_t agree_cap_ = 0;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  ModelW W_;
  float* inv_freq_ = nullptr;  // RoPE [64] (attn_inv_freq)
  float* emb_g_ = nullptr;     // the embedding's global scale gs on the device [1] (kernels/glue EmbW::g)
  std::unique_ptr<Vision> vis_;
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  int k_glob_ = -1, k_ring_ = -1, k_dfl_ = -1, ws_attn_ = -1, ws_kvw_ = -1;
  int dec_rows_ = 0;                   // decode-kind rows a step at most (the attention workspace)
  const uint8_t** glob_tbl_ = nullptr; // G layers' KV: device [13][slots] slot bases (PageView, one page a slot)
  long long glob_stride_ = 0;          // … bytes a slot
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  GemmWs gws_;
  std::unique_ptr<Bufs> b_;
  size_t buf_bytes_ = 0;
  float* LOG_ = nullptr;
  std::unique_ptr<Lp> lp_;  // prompt_lp's pass (made by warm() before the pool is sized, else at its first call)
  std::unique_ptr<TokLp> tl_;  // logit_bias / tok_lp (made at the first call: nothing on the device until a slot asks)
  // the drafter
  std::unique_ptr<Dflash2> dfl_;
  DflCost cost_;
  TreeCost tcost_;  // P813: cost_'s table for core/tree.h tree_rows — R past a B's measured 16·B rows: +inf
  std::vector<int> dlast_;    // P3390: each slot's last draft anchor
  std::vector<float> dema_;   // P3390: each slot's average tokens a round
  bool long_block(const std::vector<SpecSeq*>& q);  // P3390: this call's block 32 (model.cc)
  TreeCost tcost32_;  // P4061 tree_rows32: the same with a lone sequence's rows to 32 (B 1's widths measured to 32)
  // P813 tree verify steps (step(…, tree)): the attention's view — the step's sequences as chains (d_ass_ [Ba_ + 1]
  // row starts, padded with empty chains to bpad_ — a function of M: the graph keys on M, not the chains), each row's
  // cache position d_wpos_ [M]; tree_commit's inputs (tin_: the kept rows' tap rows, the cache moves) and every layer's
  // cache view (d_kvl_ [52] AttnKv: kernels/attn attn_kv_move)
  bool tree_ = false;
  int ba_ = 0, bpad_ = 0;
  int *d_wpos_ = nullptr, *d_ass_ = nullptr;
  // P2994 attn_dec_own (decode-kind steps): the G layers' view — the step's sequences (a tree step: its chains) cut
  // where attn_dec_tpc steps, d_gss_ [M + 1] part starts padded to M, d_gsrc_ [M + 1] each part's key source (its
  // chain's first row); own_: this step's G layers take it (a tree step with the patch on, or a plain decode-kind step
  // with a straddle — then with d_wpos_ = the positions: prep's kvw copy, no P2900 early loads; the graph keys on it)
  bool own_ = false;
  int *d_gss_ = nullptr, *d_gsrc_ = nullptr;
  std::vector<int> vss_;  // the last decode-kind step's sequences' first rows (tree_commit's tap rows)
  StepInputs tin_;
  AttnKv* d_kvl_ = nullptr;
  // the step's device inputs (StepInputs blocks)
  int *d_ids_ = nullptr, *d_pos_ = nullptr, *d_rslot_ = nullptr, *d_ss_ = nullptr, *d_lr_ = nullptr, *d_lss_ = nullptr;
  dsk::CtxRow* d_meta_ = nullptr;      // the drafter's context rows of the step (the ctx op)
  int* d_vmap_ = nullptr;              // vision: per step row its tower row's index into E (−1: none) [max_rows]
  int* d_vrows_ = nullptr;             // vision: the given rows [max_rows]
  int nv_ = 0;
  const bf16* vemb_ = nullptr;
  std::vector<int> vrows_;
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0;
  // the last step's logit rows: each one's slot and position (server.checkpoint_resend's last_save finds its row)
  std::vector<int> lslot_, lpos_;
  // server.checkpoint_resend (last_save): buffer id → (its position L, the LAST step's logit row) on the host; gone when
  // the buffer is saved over or dropped through this class (ckpt_save, ckpt_save_at, ckpt_drop)
  std::map<int, std::pair<long, std::vector<float>>> last_;
  int pmax_ = 0;  // the step's largest position (attention's long-context decode form: attn_dec_long)
  bool prefill_ = false, verify_ = false;
  bool vpart_ = false;  // P812 dist_sample: this verify keeps its head rows' vocabulary part (no gather; graph key)
  // P4734 proj_mx8's rows (mx8pf.h): a prompt step's projections take the MXFP8 copies from this many rows (P4736
  // proj_mx8_small: kMx8PfSmallRows, else kMx8PfMinRows; P4734 off: never)
  int mx8_rows() const;
  // P4739 fitq_a8in (the FITQ form): this prompt step's boundaries write X's rows as the next FITQ linears' A8 operand
  // (attn.out → gate ‖ up, ffn.out → the next q ‖ k ‖ v ‖ gate; common FitqOp8), which read it there
  bool aq_ = false;
  // P4797 fitq_x8 (with aq_): X's rows are the A8 operand rows themselves, kOp8Row bytes apart (Program::set_row: the
  // lanes' SP gathers move those bytes, not the bf16 row's) — embed.out writes layer 0's too; the final norm's rows go to
  // XF (the head's input) in every step
  bool x8_ = false;
  static constexpr long kOp8Row = (kHidden + 4 * (kHidden / 128) + 4 + 15) / 16 * 16;  // [a 6656][s 52 × 4][S 4] → 6880
  uint8_t* x8(int r0) const;  // X's row r0 as the A8 operand (aq_: stride kOp8Row under x8_, else the bf16 row's 13,312)
  long ld8() const { return x8_ ? kOp8Row : long(kHidden) * 2; }
  bool xq_ = false;  // P4735 qkvg_inq: this prompt step's FFN boundaries write X's rows as the next q ‖ k ‖ v ‖ gate's MXFP8
  std::vector<int> lmax_;
  struct Seg {  // the ctx op's pieces: taps rows [row, row + n) with meta rows [meta, meta + n)
    int row, meta, n;
  };
  std::vector<Seg> segs_;
  std::vector<long> hist_;
  std::vector<int> vslots_, vp0_, vn_;  // the last decode-kind step's sequences (commit)
  std::string info_, desc_;
  // memory: the warm-up's graphs and what they took
  size_t warm_graphs_ = 0;
  double warm_graph_gib_ = 0;
  size_t warm_draft_graphs_ = 0;
  double draft_graph_gib_ = 0;
  bool warm_pinned_ = false;
  long graphs_said_ = 0;
  // taps
  std::vector<int> tap_rows_;
  int* d_tap_rows_ = nullptr;
  int tap_cap_ = 0;
  struct Tap {
    void* d = nullptr;
    size_t row = 0, cap = 0;
    std::vector<long> shape;
    int dtype = 0;
    bool fresh = false;
  };
  std::map<std::string, Tap> taps_;

  void build_program();  // layer.cc
  // the FITQ form (model/load.h; layer.cc): its op table, its head (this rank's raw fp32 logits [M][vocab_r_] of x, at
  // most hp_rows_ rows a call), its workspace (common kernels/fitq: one for the step stream — the plans' only compute
  // stream —, the largest call's at load)
  void build_program_fitq();
  void fitq_head(const bf16* x, long ldx, int M, float* y, cudaStream_t s);
  // the drafter's head hook (model.cc draft_load; model/lrhead.cc): this rank's raw logits of the draft rows — the head
  // (fitq_head / the NVFP4 Lin), or P3352 dfl_lrhead's shortlist
  void draft_head(const bf16* h, int M, float* out, cudaStream_t s);
  // P3352 dfl_lrhead (the FITQ form; model/lrhead.cc): the factor A · (B · g) of the head (B = lr_b.bin of
  // tools/draft_lowrank.py, A = the head's logits of B's rows, made at load), its top K a row (common kernels/lrhead
  // lr_topsel), the head's own values of those columns (kernels/fitq fitq_rerank from the rows copy), −inf elsewhere
  struct LrHead {
    Lin a, a4, b;             // a [vocab_r_][R] bf16 · a4 its NVFP4 copy · b [R][6656] bf16
    bool nv4 = false;         // the scores from a4 (else a)
    uint8_t* rows = nullptr;  // fitq_rows_make of W_.head8
    half* xh = nullptr;       // [cap][6656] the draft rows rotated (fitq_rotate)
    bf16* u = nullptr;        // [cap][R]
    float* sc = nullptr;      // [cap][vocab_r_] scores
    int* idx = nullptr;       // [cap][K]
    float *full = nullptr, *sc2 = nullptr;  // (test-only MG15_PROF_LRCHK: the full head's rows, the other form's scores)
    int R = 0, K = 0, cap = 0;
  } lr_;
  // the factor's files in dir (lr_b.bin): commit false — checked only, true — read, A made, attached → "" or why not
  std::string lr_load(const std::string& dir, bool commit);
  void lr_attach_env();  // (the test hook MG15_DRAFT_LR=<dir>: lr_load at draft_load)
  void lr_check(const bf16* h, int M, const float* out, cudaStream_t s);  // (test-only, MG15_PROF_LRCHK)
  bf16* lr_gring_ = nullptr;  // draft_gdump's ring [lr_gcap_][6656] and its row count
  unsigned* lr_gcnt_ = nullptr;
  int lr_gcap_ = 0;
  std::string lr_gpath_;
  uint8_t* fws_ = nullptr;
  size_t fws_bytes_ = 0;
  bool dc_all_ = false;  // P4795 at load: the decode cache holds every layer's prompt linears (model.cc)
  int hp_rows_ = 0;
  void alloc_buffers();
  void draft_load();
  void run_step();
  double graph_budget_gib() const;
  double draft_budget_gib() const;
  std::vector<int> spec_lengths(const std::vector<SpecSeq*>& q) const;
  struct View;  // one kernel call's rows and sequence views (layer.cc)
  View view(const PCtx& c, bool glob = false) const;
  AttnRows attn_rows(const View& v, bool glob = false) const;
  AttnKv attn_kv(int layer) const;
};

}  // namespace PLUS_NS
