// attn.h — Muse Glimmer 1.5 attention on this rank, both layer kinds and both worlds: S = sliding window 2048 with
// RoPE (39 layers), G = global NoPE (13 layers: i % 4 == 3); GQA 16:1, head dim 128; per rank kvh = 2 / world KV heads
// (TP2: 1, TP1: 2) and 16·kvh q heads (heads split: rank r = q heads [16·kvh·r, +16·kvh), KV heads [kvh·r, +kvh)).
// Math: docs/model.md § One forward — SGLang PR #59492 @871b8b40 (python/sglang/srt/models/muse_glimmer.py:296-327),
// vLLM PR #75696 @9a768a06 (models/muse_glimmer.py:1513-1534), transformers muse_glimmer @6829bfa6 (:316-344). Not
// here: the projections (q ‖ k ‖ v ‖ gate and o: W4A16 kernels/linear), the norms around the block (kernels/glue).
//
// One layer, per step (rows = this step's tokens; rows of one sequence are consecutive positions, one cache slot):
//   attn_rope    once a step (pos only): cs[r][i] = (cos, sin)(pos_r · inv_freq_i), i < 64 — read by every S layer
//   attn_prep    q = bf16([RoPE](rms(q) · 3.87)), k = bf16([RoPE](rms(k))) per head (weightless qk-norm, eps 1e-5; RoPE
//                on S layers, NEOX half-split; one rounding); q → qo (bf16, may be in place); K, V (the kv_dtype's
//                form) → the cache row (S: the ring, G: the pages; a prefill-kind S layer: kvw)
//   attn_core    per q head h (KV head h / 16): o = Σ_j softmax_j(q·k_j · 128^-½) v_j over the visible keys,
//                y = bf16((o ⊘ l) · σ(g_h)) [M][16·kvh·128] (o_proj's input; head h at columns 128h …) — prefill-kind:
//                final; decode-kind: chunk partials into the workspace, then a fold launch writes y
//   attn_ring_store  prefill-kind S layers only, after the core: each sequence's last 2048 rows → the ring
//
// Rounding points (the references' bf16 branch; their own roundings differ — TF / vLLM round q to bf16 after the norm,
// again after × 3.87, and run RoPE in bf16 on bf16 cos / sin; SGLang folds 3.87 into the softmax scale — the formula is
// one, the engine rounds once):
//   norm     x = fp32(bf16 in); ss = Σx² (fixed order: 4 dims a lane by fmaf from 0, then the warp's xor tree 16, 8, 4,
//            2, 1); r = rsqrt_rn(ss·2^-7 + 1e-5); n = x·r (fp32); q: n = fl(n · fp32(3.87))
//   inv_freq fp32: torch's 1.0 / (5e5 ** (arange(0, 128, 2).float() / 128)) on the CPU (attn_inv_freq: its bit patterns,
//            transformers' / vLLM's host table; 18 of 64 entries differ from a correctly rounded pow)
//   cos/sin  fp32( cos / sin in fp64 of double(pos) · double(inv_freq_i) ) (the references: an fp32 angle, bf16 cos /
//            sin — more rounding, the same formula)
//   RoPE     S layers, pairs (i, i + 64), i < 64 (NEOX: the HF export permuted q / k rows, VL:1486-1488) of the fp32 n:
//            a = n_i, b = n_{i+64}: y_i = bf16( fl(a·c) − fl(b·s) ), y_{i+64} = bf16( fl(b·c) + fl(a·s) )
//   KV row   by the setting [model] kv_dtype (boss 12-19), both layer kinds alike:
//            "fp8" (the default; SGLang's --kv-cache-dtype fp8_e4m3): e4m3 = cvt.rn.satfinite of the bf16 k (the rounded
//            value above) and of the projection's bf16 v, unit scale — the checkpoint has no k_scale / v_scale
//            (hf_quant_config kv_cache_quant_algo null), so SGLang writes with k_scale = v_scale = 1.0 and a saturating
//            cast (mem_cache set_kv_buffer, speculative/dflash_worker_v2.py:210); |k| ≤ √128 after the weightless norm
//            "bf16" (the official default dtype): the bf16 k and v as they are
//   scores   log2 domain: s = fl(q·k · fp32(128^-½ · log2 e)), q·k a bf16 MMA chain over d = 0 … 127 (fp32) on the
//            stored values (e4m3 read back exactly in bf16), masked −inf (S: keys t − 2047 … t; G: 0 … t)
//   softmax  online over key tiles at absolute positions (ascending): m' = max(m, max s), α = ex2(m − m'),
//            p = ex2(s − m') (ex2.approx.ftz), l = l·α + Σp (fixed order), o = o·α + bf16(p)·V (bf16 MMA, fp32)
//   final    y = bf16( (o ⊘ l) · σ(g) ), σ(x) = 1 ⊘ (1 + expf(−x)) on the bf16 gate g (fp32; the references: bf16
//            σ(g) times the bf16 attention output; SGLang fused_sigmoid_mul) — decode-kind: the fold combines first
//
// Determinism / batch invariance: a row's result is a function of its own q, g and its keys only. Prefill-kind: one
// online pass over all the row's 64-key tiles (independent of the chunking: a 4096 chunk == 2 × 2048 bit for bit, with
// attn_ring_store between them on S layers). Decode-kind: a row's keys cut into chunks of `tpc` 64-key units at absolute
// unit indices, tpc from its sequence's last position in the step only (G: max(4, ⌈units / 24⌉), S: 2), one partial
// (m, l, o) a chunk (32-key tiles), folded in chunk order: M = max m_c, L = Σ l_c·ex2(m_c − M), o = Σ o_c·ex2(m_c − M),
// y = bf16((o ⊘ L) · σ(g)) — a sequence alone == the same sequence with any others in the step. Decode-kind and
// prefill-kind differ in the last bits (split vs one pass: the prefill rule).
//
// Caches (core/cache.h; one layer's view each call; a row = K[kvh][128] ‖ V[kvh][128] — e4m3 256·kvh B (the common FP8 KV
// form, Ergo's global layers') or bf16 512·kvh B (Ergo's sliding / Inkling's bf16 form), both kinds; the DFlash-2
// drafter's ring follows the same setting and forms):
//   G   paged positional rows (PageView, ratio 1, split 1)
//   S   a ring a slot (Caches::ring_kind, kAttnRing rows a slot); position p → row p mod kAttnRing. kAttnRing = 2048 +
//       kAttnSpecRows ≥ the window + the rows one decode-kind step adds, so a step's writes never land on a row a row of
//       the step still reads, and a rejected verify row is rewritten before it is read: nothing rolls back. A prefix
//       checkpoint = the G rows below q + the ring's rows below min(q, kAttnRing).
//
// The decode-kind chunk count kAttnMaxCh 24 (Inkling's; ≥ the S layers' 18): at long context a verify of 9–16 rows a
// sequence is 2 row tiles of 8 warps × 24 chunks = 48 CTAs at kvh 1 (one an SM, 48 SMs) — both row tiles of a chunk run
// in the same wave, so a chunk's KV rows come from DRAM once and from L2 for the other tile (a G layer's KV at 128K is
// 32 MiB a rank in FP8, 64 MiB bf16; L2 24 MiB): TP2 bf16 1 × 16 at 1M 1.20× the bytes floor (12-19). At kvh 2 (TP1) the
// two KV heads make it 96 items: the second row tile runs a wave later and reads its chunk from DRAM again (1M bf16
// 2.07×) — P2928 (below) is the library's decode item order with a chunk's row tiles adjacent (glim-u2).
//
// Speed patches (patches.def; the same bits as the base: tests/test_attn.py checks each, both worlds):
//   P2900 attn_dec_pre   decode-kind core with PDL: launch_dependents at entry, the cache tiles older than the step's
//                        first row requested before griddepcontrol.wait, q after it; the fold's gate rows prefetched
//   P2902 attn_kv_addr   G layers: a tile's row addresses from one page lookup instead of PageView::at a 16-B piece
//   P2910 attn_dec_tile  decode-kind core, G layers: the row tile from the step's rows a sequence (≤ 4: 4 warps, 5: 5,
//                        more: 8 warps — 8 rows = 128 (token, head) rows, 1 CTA an SM)
//   P2911 attn_pf_pvqk   prefill-kind core as the library's turns kernel (common kernels/gqa/pf_turns.cuh)
//   P2912 attn_pf_lean   with P2911: O·α skipped when a warp's α are all 1 (exact), a tile of consecutive rows loaded from
//                        one base pointer
//   P2928 attn_dec_rowin decode-kind core, G layers: the library's decode item order (core.cuh pv 64) — a sequence's
//                        items KV head, row tile, chunk (the base: KV head, chunk, row tile), so a chunk's row tiles run
//                        on neighbouring CTAs and its rows come from DRAM once when the items exceed a wave
//   P2929 attn_dec_turns decode-kind core, G layers with 8-warp row tiles (P2910): the library's decode turns kernel
//                        (common kernels/gqa/dec_turns.cuh, P2911's schedule on the decode items and 32-key tiles): two
//                        groups of 4 warps, one turn a tile, each group's softmax under the other's turn
//   P2930 attn_dec_pair  with P2929, kv_dtype fp8: two 32-key tiles a turn (128 MMAs a warp, a 64-key block, 96 KiB)
//   (P2928 / P2929 / P2930 on steps with attn_dec_long(rows.pmax, kvh, fmt): bf16 KV at kvh 1 from position 64K, the
//   other forms at every length)
// Every decode-kind launch (M ≤ 64) is PDL when P380 dec_pdl is on. All launches are graph-capturable (no host sync,
// rows from device arrays, workspaces from the caller).
#pragma once
#include "core/cache.h"
#include "core/common.h"

namespace PLUS_NS {

enum AttnKind : int { kAttnDec = 0, kAttnPrefill = 1 };  // the step kind (model): decode / verify vs prompt chunks

constexpr int kAttnHd = 128;        // head dim
constexpr int kAttnGqa = 16;        // q heads a KV head
constexpr int kAttnWindow = 2048;   // S layers: keys t − 2047 … t (SGLang sliding_window − 1 = 2047 back, VL:1504)
constexpr int kAttnSpecRows = 64;   // rows of one sequence a decode-kind step at most (the model checks it)
constexpr int kAttnRing = kAttnWindow + kAttnSpecRows;  // 2112 ring rows a slot
constexpr int kAttnTile = 64;       // keys a prefill tile / a decode chunk unit (absolute: keys 64u … 64u + 63)
constexpr int kAttnMaxCh = 24;      // decode-kind chunks a sequence at most (G: ⌈units / tpc⌉ ≤ 24; S ≤ 18)
constexpr int kAttnDecLongBf16W2 = 65536;  // bf16 KV at kvh 1 (TP2): P2928 / P2929 / P2930 from this largest position
                                          // of the step — shorter steps keep the base path (node C 12-19, run 3: the long
                                          // form 0–4 % slower at 8K–32K there, faster from 64K; every other form faster at
                                          // every length 8K … 1M)
constexpr int kAttnFreqs = kAttnHd / 2;  // 64 RoPE frequencies
constexpr float kAttnEps = 1e-5f;        // rms_norm_eps (the weightless qk-norm)
constexpr float kAttnQScale = 3.87f;     // qk_scale_factor (q after its norm)
constexpr double kAttnTheta = 5e5;       // rope_theta (S layers)

// [model] kv_dtype: a cache row's form (the GQA library's codes kFmtBf16 / kFmtFp8)
enum AttnKvFmt : int { kAttnKvBf16 = 0, kAttnKvFp8 = 1 };

// a rank's shape for kvh KV heads (1: TP2, 2: TP1)
constexpr int attn_qheads(int kvh) { return kAttnGqa * kvh; }
constexpr int attn_qcols(int kvh) { return kAttnGqa * kvh * kAttnHd; }  // q / gate / y columns (2048 · kvh)
// a KV row: K[kvh][128] ‖ V[kvh][128] — e4m3 (256·kvh B) or bf16 (512·kvh B)
constexpr int attn_row_bytes(int kvh, int fmt) { return (fmt == kAttnKvBf16 ? 4 : 2) * kvh * kAttnHd; }

// The step's rows (device arrays). Rows of sequence b are seq[b] … seq[b + 1] − 1, consecutive positions, one slot.
// A sequence whose first position is < 0 is padding (no cache writes, outputs unspecified); a sequence of no rows
// (seq[b] == seq[b + 1]) is skipped — a graph step pads B to the slots with them, so its launches hold no B.
struct AttnRows {
  const int* pos = nullptr;   // [M] absolute position
  const int* slot = nullptr;  // [M] the sequence's cache slot
  const int* seq = nullptr;   // [B + 1] first row of each sequence, seq[B] = M
  int M = 0, B = 0;
  int est = 0;                // decode-kind: rows a sequence for P2910's tile (0: ⌈M / B⌉; a padded B sets it)
  int pmax = -1;              // host: the step's largest position (−1: not given — the long-context form); decode-kind
                              // G layers take P2928 / P2929 / P2930 when attn_dec_long(pmax, kvh, fmt) — a step graph
                              // keys on it
};

// the long-context decode form of the G layers (P2928 / P2929 / P2930) for a step whose largest position is pmax (−1:
// not given → the long form), kvh KV heads, KV format fmt: every length but bf16 at kvh 1 (from kAttnDecLongBf16W2) — a
// model whose step graphs replay across positions puts this bit in the graph key
inline bool attn_dec_long(int pmax, int kvh, int fmt) {
  return pmax < 0 || pmax >= (fmt == kAttnKvBf16 && kvh == 1 ? kAttnDecLongBf16W2 : 0);
}

// The projection rows (bf16; row r of x at x + r·ldx elements): q [M][16·kvh·128], k / v [M][kvh·128], gate
// [M][16·kvh·128] (σ(g) per channel, head h at columns 128h …). With one q ‖ k ‖ v ‖ gate buffer of width
// W = 2·qcols + 2·kvh·128: q = buf, k = buf + qcols, v = k + kvh·128, g = v + kvh·128, every ld W.
struct AttnIn {
  const bf16* q = nullptr;  long ldq = 0;
  const bf16* k = nullptr;  long ldk = 0;
  const bf16* v = nullptr;  long ldv = 0;
  const bf16* g = nullptr;  long ldg = 0;
};

// A layer's kind and the rank's shape (no weights: the qk-norm is weightless).
struct AttnW {
  bool full = false;  // G layer (NoPE, all keys) vs S (RoPE, window 2048)
  int kvh = 1;        // KV heads of this rank: 1 (world 2) or 2 (world 1)
};

// A layer's cache (above): G layers `pages` (rows of attn_row_bytes(kvh, fmt)), S layers `ring` (slot s at ring +
// s·ring_stride bytes, kAttnRing rows of attn_row_bytes(kvh, fmt)); fmt = [model] kv_dtype (every layer alike).
struct AttnKv {
  PageView pages;
  uint8_t* ring = nullptr;
  long long ring_stride = 0;  // bytes (≥ kAttnRing · attn_row_bytes(kvh, fmt))
  int fmt = kAttnKvFp8;       // AttnKvFmt
};

// inv_freq (host, load time): out[i] = the references' fp32 1 / (5e5 ^ (2i / 128)), i < 64 → copy to the device once.
void attn_inv_freq(float out[kAttnFreqs]);

// Once a step, before the first S layer (reads only rows.pos): cs [M][64] float2 (cos, sin) — the step's rotary table
// every S layer of the step reads (a per-step buffer of M · 512 B). inv_freq: device [64] (attn_inv_freq).
void attn_rope(const AttnRows& rows, const float* inv_freq, float2* cs, AttnKind kind, cudaStream_t s);

// The prep, one launch: per row the q / k norms (+ RoPE on S layers from cs; cs unused on G layers), q → qo
// [M][qcols] bf16 (ldqo; may be in.q: in place), the row's K / V (kv.fmt's form):
//   kAttnDec      → the cache (G: pages; S: the ring) — each sequence ≤ kAttnSpecRows rows
//   kAttnPrefill  G: → the pages; S: → kvw [M][row bytes] (the chunk's own rows, read by attn_core; the ring is written
//                 by attn_ring_store after the core: a long chunk's rows would overwrite ring rows its first rows read)
// in.g is not read here.
void attn_prep(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const float2* cs, bf16* qo,
               long ldqo, uint8_t* kvw, AttnKind kind, cudaStream_t s);

// Workspace of a decode-kind core (fp32 chunk partials) for up to M rows a call: one per stream that runs it, reserved
// at load (Caches::workspace) whatever the patch state. Prefill-kind needs none (kvw: M × row bytes, the model's).
size_t attn_ws_bytes(int M, int kvh);

// P2910 attn_dec_tile's warps of a decode-kind core on a G layer for est rows a sequence (4 / 5 / 8; 4 with the patch
// off) — the step graph's key carries it (model.cc)
int attn_dec_warps(int est);

// The core: q = the prep's qo; g = the gate rows (the projection's, bf16); kvw the prefill-kind S rows (null
// otherwise); y [M][qcols] bf16 (ldy).
//   kAttnDec      chunk partials → ws, then the fold (a second launch, PDL) writes y
//   kAttnPrefill  y directly (P2911: the library's turns kernel)
void attn_core(const AttnRows& rows, const bf16* q, long ldq, const bf16* g, long ldg, const AttnW& w, const AttnKv& kv,
               const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s);

// Prefill-kind S layers, after attn_core: rows of position > (the sequence's last) − 2048 from kvw → the ring.
// (A prefill in lanes: prep → core → ring_store per lane, lanes in position order.)
void attn_ring_store(const AttnRows& rows, const AttnW& w, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s);

}  // namespace PLUS_NS
