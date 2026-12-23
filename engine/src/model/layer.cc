// layer.cc — the Muse Glimmer 1.5 op table on core/program: per layer kind the kernel calls in the reference's order
// (docs/model.md "One forward"; the eager plan is the forward), each with what it reads and writes, its row rule, the
// collective after it and the weights it reads. The derived plans (P350 prefetch windows, P383 graph parts, P201 step
// graphs, P260 prefill lanes, P261 sequence parallel) move these calls only (core/program.h), so each is bitwise the
// eager plan. Starting points: Ergo's op table (its window + global GQA on the same attention library form, the
// DSpark drafter's taps and draft.ctx op on core/drafter, the row-wise boundaries as the SP ops) and Mistral 5 Nano's
// (world 1 | 2 from one table, the vocabulary-split embedding with the tower's rows, the head's logits gather).
//
// A program layer = a decoder layer (52). Kinds: S / G (the attention's cache: ring / positional rows) × the drafter's
// tap index (layers 1 / 13 / 25 / 37 / 49 write h into TAP at their FFN boundary) × last (layer 51: its boundary's next
// norm is the final norm — x = the head's input). Ops a layer:
//   attn.qkvg  (heads)   q ‖ k ‖ v ‖ gate of x: W4A16 (decode-kind), MXFP8 (prefill-kind: lin_forward_mx8; P4734
//                        mx8pf_forward from 513 rows, P4736 below too — the same bits)
//   attn.core  (heads, causal)  kernels/attn prep (qk-norm, RoPE on S, the KV row) + core (window / global, σ(gate))
//              + (prefill-kind S) the ring store — one op: kvw (the chunk's own S rows) is its private workspace
//   attn.o     (cols)    o_proj (as attn.qkvg: W4A16 | MXFP8) → bf16 all-reduce of PART (world 2)
//   attn.out   (rep, SP) post-attention norm + h + pre-FFN norm → x (P4733 ffn_inq, set at load: x → NVFP4 by gate ‖
//                        up's G in the same kernel — FQ / FQS, the bytes ffn.gu's quantization wrote; x not written)
//   ffn.gu     (heads)   x → NVFP4 (gate ‖ up's G; P4733: already) → gate ‖ up W4A4, SwiGLU quantized for down in the
//                        epilogue
//   ffn.down   (cols)    down W4A4 → bf16 all-reduce of Z (world 2)
//   ffn.out    (rep, SP) post-FFN norm + h + the next input_layernorm (last: the final norm) → x (+ the tap); P4735
//                        qkvg_inq (prompt steps of ≥ 513 rows — P4736: any —, not last): x written into X's rows as the next attn.qkvg's
//                        MXFP8 activation (glue post_add_norm_mx8: mx8pf_act's bytes), which reads it there (mx8pf_gemm)
// pre: attn.rope (the step's RoPE table) · embed (this rank's vocabulary rows → bf16 all-reduce; media rows) · embed.out
// (embed_norm, media rows as they are, layer 0's input_layernorm). post: draft.ctx (the drafter's context rows from the
// taps; the prompt chunk's last ring rows a sequence) · head (the logit rows of x → lm_head → soft cap → all-gather).
// World 1 (one GPU): the same table without collectives (a partial is the sum) and every head / column / vocabulary row
// on the rank.
#include <algorithm>

#include "core/log.h"
#include "kernels/gemm/mx8pf.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/vision/tower.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // P261: only the row-wise boundaries (named below)
  return o;
}
void lw(const Lin& L, std::vector<L2Range>& v) {  // an NVFP4 W4A16 Lin: codes npad · k / 2, scales npad · k / 16
  if (L.w) v.push_back(L2Range{L.w, size_t(L.npad) * L.k / 2});
  if (L.s) v.push_back(L2Range{L.s, size_t(L.npad) * L.k / 16});
}
void gw(const GemmLin& L, std::vector<L2Range>& v) {  // kGemmNv4A4: w npad · k / 2, s npad · k / 16
  if (L.w) v.push_back(L2Range{L.w, size_t(L.npad) * L.k / 2});
  if (L.s) v.push_back(L2Range{L.s, size_t(L.npad) * L.k / 16});
}
constexpr int H = kHidden;
constexpr int gindex(int l) { return l / 4; }      // G layers 3, 7, … → 0 … 12
constexpr int sindex(int l) { return l - l / 4; }  // S layers → 0 … 38
}  // namespace

struct Engine::View {
  int r0, n;
  const int* seq;  // [B + 1] row offsets relative to r0
  int B;
};
Engine::View Engine::view(const PCtx& c) const {
  if (c.lane >= 0) return View{c.r0, c.n, d_lss_ + 2 * c.lane, 1};
  return View{c.r0, c.n, d_ss_, B_};
}
AttnRows Engine::attn_rows(const View& v) const {
  AttnRows r;
  r.pos = d_pos_ + v.r0, r.slot = d_rslot_ + v.r0, r.seq = v.seq, r.M = v.n, r.B = v.B, r.est = 0;
  r.pmax = pmax_;  // the step's largest position (the step graph keys on attn_dec_long of it)
  return r;
}
AttnKv Engine::attn_kv(int l) const {
  AttnKv kv;
  kv.fmt = is_global(l) ? c_.kv_fmt : kAttnKvBf16;  // (S layers bf16; G layers [model] kv_dtype's)
  if (is_global(l)) {
    kv.pages = PageView{glob_tbl_ + size_t(gindex(l)) * c_.slots, 1, int(glob_stride_ / row_kv_), row_kv_, 1, 1, 0,
                        glob_stride_};
  } else {
    const RingView r = cache_->ring(k_ring_, sindex(l));
    kv.ring = r.base, kv.ring_stride = r.stride;
  }
  return kv;
}

void Engine::build_program() {
  Bufs& b = *b_;
  Program& p = prog_;
  const bool solo = c_.world == 1;
  const long H2 = long(H) * 2;
  // ---- buffers
  b.bCS = p.buf("CS", b.CS, kAttnFreqs * 8), b.bE = p.buf("E", b.E, H2), b.bH = p.buf("H", b.H, H2);
  b.bX = p.buf("X", b.X, H2), b.bQKVG = p.buf("QKVG", b.QKVG, long(qkvg_) * 2), b.bY = p.buf("Y", b.Y, long(qcols_) * 2);
  b.bPART = p.buf("PART", b.PART, H2);
  // (FQ / FQS: two buffers with their own row bytes — P4733 writes them in an SP op, so P261 gathers each by its rows)
  b.bFQ = p.buf("FQ", b.FQ, kFq), b.bFQS = p.buf("FQS", b.FQS, kFqs);
  b.bHQ = p.buf("HQ", b.HQ, ffn_r_ / 2 + ffn_r_ / 16);
  // P4733 ffn_inq (load time: the ops' reads and writes — what P261 gathers — follow it): the attention boundary hands
  // the FFN its input as NVFP4 (glue post_add_norm_q), ffn.gu skips its quantization
  const bool inq = patch::on(patch::ffn_inq);
  b.bZ = p.buf("Z", b.Z, H2);
  b.bTAP = b.TAP ? p.buf("TAP", b.TAP, long(kTapsW) * 2) : -1;
  b.bHEAD = p.buf("HEAD", b.HR, 0);
  b.bGLOB = p.buf("kv.glob", nullptr, 0, true, true), b.bRING = p.buf("kv.ring", nullptr, 0, true, true);

  auto gk = [this] { return prefill_ ? kGemmPrefill : kGemmDec; };
  auto ak = [this] { return prefill_ ? kAttnPrefill : kAttnDec; };
  auto LW = [this](const PCtx& c) -> const LayerW& { return W_.L[c.layer]; };
  auto R0 = [](const PCtx& c, auto* base, long row) { return base + size_t(c.r0) * row; };
  auto ar = [solo](POp& o, int buf, int window) {
    if (solo) return;  // (world 1: the partial is the sum)
    o.coll.kind = PColl::kAllReduce, o.coll.buf = buf, o.coll.window = window;
  };
  auto tl = [](const PCtx& c, const char* k) { return "L" + std::to_string(c.layer) + "." + k; };
  // prompt rows' projections (muse-inference's MXFP8 route, --nvfp4-attn-act mxfp8_prefill): P4734 proj_mx8 from
  // kMx8PfMinRows rows when the load made its copies (mx8pf.h: lin_forward_mx8's bits), else lin_forward_mx8
  auto mx8 = [this](const Lin& L, const GemmLin& G, const bf16* x, bf16* y, int M, cudaStream_t s) {
    Bufs& b = *b_;
    if (G.w && b.XQ && M >= mx8_rows())
      mx8pf_forward(G, x, L.k, y, L.n, M, b.XQ, b.XQS, gws_, s);
    else
      lin_forward_mx8(L, x, y, M, s);
  };

  // ---- attention
  POp qkvg = op("attn.qkvg", {b.bX}, {b.bQKVG}, Rows::kHeads);
  qkvg.run = [=](const PCtx& c) {
    Bufs& b = *b_;
    if (tapping(c)) tap(tl(c, "a"), b.X, H * 2, {H}, 0, c.s);
    // prefill-kind steps: muse-inference's MXFP8 route (--nvfp4-attn-act mxfp8_prefill); decode-kind: W4A16
    if (prefill_ && xq_ && c.layer > 0) {  // P4735: the previous FFN boundary wrote X's rows as this MXFP8 activation
      const uint8_t* q = reinterpret_cast<const uint8_t*>(R0(c, b.X, H));
      mx8pf_gemm(LW(c).qkvg8, q, H * 2, q + H, H * 2 / 4, R0(c, b.QKVG, qkvg_), qkvg_, c.n, gws_, c.s);
    } else if (prefill_) {
      mx8(LW(c).qkvg, LW(c).qkvg8, R0(c, b.X, H), R0(c, b.QKVG, qkvg_), c.n, c.s);
    } else {
      lin_forward(LW(c).qkvg, R0(c, b.X, H), R0(c, b.QKVG, qkvg_), c.n, c.s);
    }
  };
  qkvg.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.L[L].qkvg, v); };
  auto core = [&](bool glob) {
    const int kv = glob ? b.bGLOB : b.bRING;
    POp o = op("attn.core", {b.bQKVG, b.bCS, kv}, {b.bQKVG, b.bY, kv}, Rows::kHeads);
    o.causal = true;
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const View v = view(c);
      const AttnRows rw = attn_rows(v);
      const AttnKv kvv = attn_kv(c.layer);
      AttnW w;
      w.full = glob, w.kvh = kvh_;
      bf16* q = R0(c, b.QKVG, qkvg_);
      AttnIn in;
      in.q = q, in.ldq = qkvg_;
      in.k = q + qcols_, in.ldk = qkvg_;
      in.v = in.k + kAttnHd * kvh_, in.ldv = qkvg_;
      in.g = in.v + kAttnHd * kvh_, in.ldg = qkvg_;
      const float2* cs = R0(c, b.CS, kAttnFreqs);
      uint8_t* kvw = cache_->ws(ws_kvw_);
      attn_prep(rw, in, w, kvv, cs, q, qkvg_, kvw, ak(), c.s);
      attn_core(rw, q, qkvg_, in.g, qkvg_, w, kvv, kvw, cache_->ws(ws_attn_), R0(c, b.Y, qcols_), qcols_, ak(), c.s);
      if (prefill_ && !glob) attn_ring_store(rw, w, kvv, kvw, c.s);  // (the chunk's last 2048 rows → the ring)
    };
    return o;
  };
  POp wo = op("attn.o", {b.bY}, {b.bPART}, Rows::kCols);
  wo.run = [=](const PCtx& c) {
    Bufs& b = *b_;
    if (prefill_) mx8(LW(c).o, LW(c).o8, R0(c, b.Y, qcols_), R0(c, b.PART, H), c.n, c.s);  // (as attn.qkvg)
    else lin_forward(LW(c).o, R0(c, b.Y, qcols_), R0(c, b.PART, H), c.n, c.s);
  };
  wo.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.L[L].o, v); };
  ar(wo, b.bPART, 0);
  POp ao = op("attn.out", {b.bPART, b.bH}, inq ? std::vector<int>{b.bH, b.bFQ, b.bFQS} : std::vector<int>{b.bH, b.bX},
              Rows::kRep);
  ao.sp = true;
  ao.run = [=](const PCtx& c) {
    Bufs& b = *b_;
    const LayerW& w = LW(c);
    if (tapping(c)) tap(tl(c, "y"), b.PART, H * 2, {H}, 0, c.s);
    if (inq)  // (x itself only for the taps: a tapped step runs eagerly; [model] ablit: o_proj's edit in the same kernel)
      post_add_norm_q(R0(c, b.PART, H), H, w.n_pa, R0(c, b.H, H), H, w.n_pf, tapping(c) ? R0(c, b.X, H) : nullptr, H,
                      w.gu.gs, w.gu.rgs, w.gu.os_div, R0(c, b.FQ, kFq), kFq, R0(c, b.FQS, kFqs), kFqs, c.n, !prefill_,
                      c.s, w.ab_pa, w.ab_s_pa);
    else
      post_add_norm(R0(c, b.PART, H), H, w.n_pa, R0(c, b.H, H), H, w.n_pf, R0(c, b.X, H), H, nullptr, 0, c.n, !prefill_,
                    c.s, w.ab_pa, w.ab_s_pa);  // ([model] ablit: o_proj's edit; null when off)
    if (tapping(c)) tap(tl(c, "h1"), b.H, H * 2, {H}, 0, c.s), tap(tl(c, "m"), b.X, H * 2, {H}, 0, c.s);
  };

  // ---- FFN (W4A4: kGemmNv4A4)
  POp gu = op("ffn.gu", inq ? std::vector<int>{b.bFQ, b.bFQS} : std::vector<int>{b.bX},
              inq ? std::vector<int>{b.bHQ} : std::vector<int>{b.bFQ, b.bFQS, b.bHQ}, Rows::kHeads);
  gu.run = [=](const PCtx& c) {
    Bufs& b = *b_;
    const LayerW& w = LW(c);
    uint8_t* fq = R0(c, b.FQ, kFq);
    uint8_t* fs = R0(c, b.FQS, kFqs);
    if (!inq) gemm_act_quant_nv4(w.gu, R0(c, b.X, H), H, c.n, fq, kFq, fs, 0, c.s);  // (x by gate ‖ up's G)
    GemmOut o;
    o.L = &w.gu, o.epi = kEpiGluQ, o.q = R0(c, b.HQ, ffn_r_ / 2), o.qs = R0(c, b.HS, ffn_r_ / 16), o.ldq = ffn_r_ / 2;
    o.qnext = &w.down;  // (the SwiGLU rows quantized by down's G)
    gemm(gk(), o, gemm_aq(fq, fs, kFq), c.n, gws_, c.s);
  };
  gu.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.L[L].gu, v); };
  POp dn = op("ffn.down", {b.bHQ}, {b.bZ}, Rows::kCols);
  dn.run = [=](const PCtx& c) {
    Bufs& b = *b_;
    const LayerW& w = LW(c);
    GemmOut o;
    o.L = &w.down, o.y = R0(c, b.Z, H), o.ldy = H, o.epi = kEpiBf16;
    gemm(gk(), o, gemm_aq(R0(c, b.HQ, ffn_r_ / 2), R0(c, b.HS, ffn_r_ / 16), ffn_r_ / 2), c.n, gws_, c.s);
  };
  dn.weights = [this](int L, std::vector<L2Range>& v) { gw(W_.L[L].down, v); };
  ar(dn, b.bZ, 1);
  auto out = [&](bool last, int tap_i) {
    std::vector<int> wr{b.bH, b.bX};
    if (tap_i >= 0) wr.push_back(b.bTAP);
    POp o = op("ffn.out", {b.bZ, b.bH}, wr, Rows::kRep);
    o.sp = true;
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const LayerW& w = LW(c);
      const float* wn = last ? W_.norm : W_.L[c.layer + 1].n_in;
      if (tapping(c)) tap(tl(c, "z"), b.Z, H * 2, {H}, 0, c.s);
      bf16* tp = tap_i >= 0 ? b.TAP + size_t(tap_i) * H + size_t(c.r0) * kTapsW : nullptr;
      if (xq_ && !last) {  // P4735: x as the next q ‖ k ‖ v ‖ gate's MXFP8 activation in X's rows (e4m3 6656 · ue8m0 208)
        uint8_t* q = reinterpret_cast<uint8_t*>(R0(c, b.X, H));
        post_add_norm_mx8(R0(c, b.Z, H), H, w.n_pff, R0(c, b.H, H), H, wn, tp, kTapsW, q, H * 2, q + H, H * 2, c.n,
                          !prefill_, c.s, w.ab_pff, w.ab_s_pff);
      } else {
        post_add_norm(R0(c, b.Z, H), H, w.n_pff, R0(c, b.H, H), H, wn, R0(c, b.X, H), H, tp, kTapsW, c.n, !prefill_, c.s,
                      w.ab_pff, w.ab_s_pff);  // ([model] ablit: down_proj's edit; null when off)
      }
      if (tapping(c)) {
        tap(tl(c, "h"), b.H, H * 2, {H}, 0, c.s);
        if (last) tap("hN", b.X, H * 2, {H}, 0, c.s);
      }
    };
    return o;
  };

  // ---- layer kinds: (global, tap, last)
  std::vector<int> kinds(kLayers);
  std::vector<std::pair<std::string, int>> made;
  for (int l = 0; l < kLayers; l++) {
    const bool glob = is_global(l), last = l == kLayers - 1;
    const int ti = b.TAP ? dfl_tap_index(l) : -1;
    const std::string name = std::string(glob ? "G" : "S") + (ti >= 0 ? ".tap" + std::to_string(ti) : "") +
                             (last ? ".last" : "");
    auto it = std::find_if(made.begin(), made.end(), [&](const auto& m) { return m.first == name; });
    if (it == made.end()) {
      made.push_back({name, p.kind(name, {qkvg, core(glob), wo, ao, gu, dn, out(last, ti)})});
      it = made.end() - 1;
    }
    kinds[l] = it->second;
  }
  p.layers(kinds);

  // ---- pre: the RoPE table, the embedding (vocabulary part → all-reduce; media rows), embed_norm + layer 0's norm
  {
    std::vector<POp> pre;
    POp rope = op("attn.rope", {}, {b.bCS}, Rows::kRep);
    rope.run = [=](const PCtx& c) {
      const View v = view(c);
      attn_rope(attn_rows(v), inv_freq_, R0(c, b_->CS, kAttnFreqs), ak(), c.s);
    };
    pre.push_back(rope);
    POp em = op("embed", {}, {b.bE}, solo ? Rows::kRep : Rows::kCols);
    em.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      EmbW e;
      e.codes = W_.embed.codes, e.scales = W_.embed.scales, e.g = emb_g_, e.v0 = W_.embed.row0, e.nv = W_.embed.rows;
      embed_gather(d_ids_ + c.r0, c.n, e, R0(c, b.E, H), H, !prefill_, c.s);
      // media rows: the tower's rows on its rank, zeros on the other (world 2: the all-reduce gives the rows exactly;
      // such a step runs eagerly, no lanes: r0 = 0)
      if (nv_) vis::put_rows(b.E, H, d_vrows_, nv_, vemb_, vemb_ == nullptr, c.s);
    };
    ar(em, b.bE, 1);
    pre.push_back(em);
    POp eo = op("embed.out", {b.bE}, {b.bH, b.bX}, Rows::kRep);
    eo.sp = true;
    eo.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      if (tapping(c)) tap("embed_raw", b.E, H * 2, {H}, 0, c.s);
      embed_out(R0(c, b.E, H), H, nv_ ? d_vmap_ + c.r0 : nullptr, b.E, H, R0(c, b.H, H), H, W_.L[0].n_in,
                R0(c, b.X, H), H, c.n, !prefill_, c.s);
      if (tapping(c)) tap("embed", b.H, H * 2, {H}, 0, c.s);
    };
    pre.push_back(eo);
    p.pre(std::move(pre));
  }

  // ---- post: the drafter's context rows, the head
  {
    std::vector<POp> post;
    if (b.TAP) {  // every row of a decode-kind step (verify rows too: a rejected one is rewritten before a draft reads
                  // it); a prompt chunk's last ring_rows() rows a sequence (the only ones a later block reads)
      POp dc = op("draft.ctx", {b.bTAP}, {}, Rows::kWhole);
      dc.run = [=](const PCtx& c) {
        const bool pdl = patch::on(patch::dsp_pdl);
        for (const Seg& g : segs_)
          dfl_->d.ctx_dev(b_->TAP + size_t(g.row) * kTapsW, d_meta_ + g.meta, g.n, c.s, pdl);
      };
      post.push_back(dc);
    }
    POp hd = op("head", {b.bX}, {b.bHEAD}, Rows::kWhole);
    hd.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      float* lg = solo ? b.LOG : b.LOGP;
      gather_rows(b.X, H * 2, d_lr_, R_, b.HR, H * 2, H * 2, c.s);
      lin_forward_f32(W_.head, b.HR, lg, R_, c.s);
      logit_softcap(lg, R_, vocab_r_, c_.rank * vocab_r_, kVocab, c.s);  // (muse: bf16 head, fp32 × 0.196, softcap)
    };
    hd.weights = [this](int, std::vector<L2Range>& v) { lw(W_.head, v); };
    if (!solo) {
      hd.coll.kind = PColl::kCustom, hd.coll.reads = {b.bHEAD}, hd.coll.writes = {b.bHEAD};
      hd.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
        Bufs& b = *b_;
        const long hw = long(vocab_r_) * 4;
        const AgPiece pp{b.LOGP, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
        return pc.gather_rows(&pp, 1, R_, c.s, async);
      };
    }
    post.push_back(hd);
    p.post(std::move(post));
  }
}

}  // namespace PLUS_NS
