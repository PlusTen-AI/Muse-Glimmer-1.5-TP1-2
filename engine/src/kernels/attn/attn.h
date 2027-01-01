// attn.h — Muse Glimmer 1.5 attention on this rank, both layer kinds and both worlds: S = sliding window 2048 with
// RoPE (39 layers), G = global NoPE (13 layers: i % 4 == 3); GQA 16:1, head dim 128; per rank kvh = 2 / world KV heads
// (TP2: 1, TP1: 2) and 16·kvh q heads (heads split: rank r = q heads [16·kvh·r, +16·kvh), KV heads [kvh·r, +kvh)).
// Math and rounding points: Meta muse-inference's SM120 NVFP4 path (@57869f06; its ExecuTorch example MU =
// examples/models/muse-glimmer @3c0b0e2a — model/model.py:338-560, source_transformations/cuda.py:787-829
// _offgraph_attention_forward; the export compiles with emulate_precision_casts, so every eager bf16 rounding of the
// model code is a real one; muse's rounding wherever a result differs). vLLM PR #75696 /
// transformers @6829bfa6 for the formulas. Not here: the projections (q ‖ k ‖ v ‖ gate and o: kernels/linear), the
// norms around the block (kernels/glue).
//
// One layer, per step (rows = this step's tokens; rows of one sequence are consecutive positions, one cache slot):
//   attn_rope    once a step (pos only): cs[r][i] = (cos, sin)(pos_r · inv_freq_i), i < 64 — read by every S layer
//   attn_prep    q = [RoPE](bf16(bf16(rms(q)) · 3.87)), k = [RoPE](bf16(rms(k))) per head (weightless qk-norm, eps 1e-5;
//                RoPE on S layers, NEOX half-split, rounded to bf16); q → qo (bf16, may be in place); K, V (the
//                layer's form: S bf16, G NVFP4 | bf16) → the cache row (S: the ring, G: the pages; a prefill-kind S
//                layer: kvw)
//   attn_core    per q head h (KV head h / 16): o = Σ_j softmax_j(q·k_j · 128^-½) v_j over the visible keys (3.87 is in
//                q), y = bf16(bf16(o ⊘ l) · bf16(σ(g_h))) [M][16·kvh·128] (o_proj's input; head h at columns 128h …) —
//                prefill-kind: final; decode-kind: chunk partials into the workspace, then a fold launch writes y
//   attn_ring_store  prefill-kind S layers only, after the core: each sequence's last 2048 rows → the ring
//
// Rounding points = muse's (MU cuda.py:800-827: q_norm / k_norm = F.rms_norm on the bf16 rows → bf16; scale_query
// (model.py:342-345) = bf16(fl(q · 3.87f)) — 43.7840518911 / √128 is 3.87f in fp32; rotate_interleaved (model.py:222-252)
// in fp32 → bf16; SDPA at its default 1/√128 (model.py:409); torch.sigmoid(og) * y on bf16 tensors):
//   norm     x = fp32(bf16 in); ss = Σx² (fixed order: 4 dims a lane by fmaf from 0, then the warp's xor tree 16, 8, 4,
//            2, 1); r = rsqrt_rn(ss·2^-7 + 1e-5); n = bf16(x·r)
//   q scale  q only: q1 = bf16(fl(n · 3.87f)) (k: n)
//   inv_freq muse's, built on the host: fp32 1 ⊘ fl32(5e5 ^ (2i / 128)) (the pow correctly rounded — torch's CPU pow at
//            muse's materialization, model.py:438-446, 1151-1157; attn_inv_freq at load, uploaded; test_attn compares
//            with torch on the node's CPU)
//   cos/sin  the angle an fp32 product fl(float(pos) · inv_freq_i) (torch.outer of the fp32 positions and inv_freq,
//            cuda.py:809), cos / sin of it in fp32 (cosf / sinf)
//   RoPE     S layers, pairs (i, i + 64), i < 64 (NEOX: the HF export permuted q / k rows, VL:1486-1488; muse's
//            re-interleaved rows, convert_hf_checkpoint.py:296-298, are the same pairs) of the bf16 x (q1 or n):
//            a = x_i, b = x_{i+64}: y_i = bf16( fl(a·c) − fl(b·s) ), y_{i+64} = bf16( fl(b·c) + fl(a·s) ) (G layers: x)
//   KV row   K = the rounded bf16 k above, V = the projection's bf16 v; by layer kind and [model] kv_dtype (the
//            layout of muse-inference's SM120 export, --kv-cache-dtype nvfp4 — source_transformations/cuda.py:848-851
//            nvfp4_kv_layer_dtypes: S layers and the DFlash-2 drafter bf16, model/dflash.h; the G layers' form by
//            kv_dtype):
//            S layers  bf16 (every setting): k and v as they are
//            G layers  "fp8" (the default, 12-26): e4m3_rn(x) of the bf16 k / v, unit scale, saturating at ±448 (the
//                      library's kFmtFp8, dev.cuh fp8x4 — SGLang's --kv-cache-dtype fp8_e4m3 with no checkpoint
//                      scales, the 1.0.x form); read back exactly (e4m3 is exact in bf16)
//                      "nvfp4": muse's NVFP4 KV (ExecuTorch backends/cuda/triton/kernels/nvfp4_kv.py
//                      @3c0b0e2a; the library's kFmtNvfp4, common kernels/gqa/dev.cuh nv4_pack / nv4_group): per head 8
//                      blocks of 16, s = e4m3_rn(min(max(fl(amax · fp32(1/6)), 0), 448)) (unit global scale),
//                      r = s > 0 ? fl(1 ⊘ s) : 0, code = e2m1_rn(fl(x · r)) (+0 codes where s = 0); K's blocks in muse's
//                      order — muse interleaves every layer's k rows (convert_hf_checkpoint.py:296-298, 519-525), so a
//                      block here is dims 8b … 8b + 7 and 64 + 8b … (GlimGqa::kNv4KHalves), V's dims 16b … 16b + 15;
//                      read back exactly (e2m1 · e4m3 is exact in bf16)
//                      "bf16": as the S layers
//   scores   log2 domain: s = fl(q·k · fp32(128^-½ · log2 e)) (the library's kC1: SDPA's default scale on the scaled q),
//            q·k a bf16 MMA chain over d = 0 … 127 (fp32) on the stored values (FP8 / NVFP4 read back exactly in bf16), masked
//            −inf (S: keys t − 2047 … t; G: 0 … t)
//   softmax  online over key tiles at absolute positions (ascending): m' = max(m, max s), α = ex2(m − m'),
//            p = ex2(s − m') (ex2.approx.ftz), l = l·α + Σp (fixed order), o = o·α + bf16(p)·V (bf16 MMA, fp32)
//   final    y = bf16( bf16(o ⊘ l) · bf16(σ(g)) ), σ(x) = 1 ⊘ (1 + expf(−x)) on the bf16 gate g (fp32, then rounded:
//            torch.sigmoid of a bf16 tensor) — muse's torch.sigmoid(og) * y, cuda.py:827 — decode-kind: the fold
//            combines first
//
// Determinism / batch invariance: a row's result is a function of its own q, g and its keys only. Prefill-kind: one
// online pass over all the row's 64-key tiles (independent of the chunking: a 4096 chunk == 2 × 2048 bit for bit, with
// attn_ring_store between them on S layers). Decode-kind: a row's keys cut into chunks of `tpc` 64-key units at absolute
// unit indices, tpc from its sequence's last position in the step only (G: max(4, ⌈units / 24⌉), S: 2), one partial
// (m, l, o) a chunk (32-key tiles), folded in chunk order: M = max m_c, L = Σ l_c·ex2(m_c − M), o = Σ o_c·ex2(m_c − M),
// y = bf16(bf16(o ⊘ L) · bf16(σ(g))) — a sequence alone == the same sequence with any others in the step. Decode-kind
// and prefill-kind differ in the last bits (split vs one pass: the prefill rule).
//
// Caches (core/cache.h; one layer's view each call): S rows bf16 K[kvh][128] ‖ V[kvh][128], 512·kvh B (Ergo's sliding /
// Inkling's bf16 form); G rows FP8 e4m3 K[kvh][128] ‖ V[kvh][128], 256·kvh B (kv_dtype "fp8", Ergo's global form), NVFP4
// 144·kvh B — K codes [kvh][64] ‖ V codes [kvh][64] ‖ the scales [kvh][K 8 ‖ V 8] (the library's record, INT4's
// geometry; "nvfp4") — or bf16 512·kvh B ("bf16"):
//   G   paged positional rows (PageView, ratio 1, split 1)
//   S   a ring a slot (Caches::ring_kind, kAttnRing rows a slot); position p → row p mod kAttnRing. kAttnRing = 2048 +
//       kAttnSpecRows ≥ the window + the rows one decode-kind step adds, so a step's writes never land on a row a row of
//       the step still reads, and a rejected verify row is rewritten before it is read: nothing rolls back. A prefix
//       checkpoint = the G rows below q + the ring's rows below min(q, kAttnRing).
//
// The decode-kind chunk count kAttnMaxCh 24 (Inkling's; ≥ the S layers' 18): at long context a verify of 9–16 rows a
// sequence is 2 row tiles of 8 warps × 24 chunks = 48 CTAs at kvh 1 (one an SM, 48 SMs) — both row tiles of a chunk run
// in the same wave, so a chunk's KV rows come from DRAM once and from L2 for the other tile (a G layer's KV at 128K is
// 32 MiB a rank in FP8, 18 MiB NVFP4, 64 MiB bf16; L2 24 MiB): TP2 bf16 1 × 16 at 1M 1.20× the bytes floor (12-19). At kvh 2 (TP1) the
// two KV heads make it 96 items: the second row tile runs a wave later and reads its chunk from DRAM again (1M bf16
// 2.07×) — P2928 (below) is the library's decode item order with a chunk's row tiles adjacent (glim-u2).
//
// Speed patches (patches.def; the same bits as the base: tests/test_attn.py checks each, both worlds):
//   P2900 attn_dec_pre   decode-kind core with PDL: launch_dependents at entry, the cache tiles older than the step's
//                        first row requested before griddepcontrol.wait, q after it; the fold's gate rows prefetched
//   P2902 attn_kv_addr   G layers: a tile's row addresses from one page lookup instead of PageView::at a 16-B piece
//   P2910 attn_dec_tile  decode-kind core, G layers: the row tile from the step's rows a sequence (≤ 4: 4 warps, 5: 5,
//                        more: 8 warps — 8 rows = 128 (token, head) rows, 1 CTA an SM)
//   P2911 attn_pf_pvqk   prefill-kind core as the library's turns kernel (common kernels/gqa/pf_turns.cuh: bf16 rows read
//                        in place, FP8 / NVFP4 rows converted under the other group's turn)
//   P2912 attn_pf_lean   with P2911: O·α skipped when a warp's α are all 1 (exact), a tile of consecutive rows loaded from
//                        one base pointer
//   P2928 attn_dec_rowin decode-kind core, G layers: the library's decode item order (core.cuh pv 64) — a sequence's
//                        items KV head, row tile, chunk (the base: KV head, chunk, row tile), so a chunk's row tiles run
//                        on neighbouring CTAs and its rows come from DRAM once when the items exceed a wave
//   P2929 attn_dec_turns decode-kind core, G layers with 8-warp row tiles (P2910): the library's decode turns kernel
//                        (common kernels/gqa/dec_turns.cuh, P2911's schedule on the decode items and 32-key tiles): two
//                        groups of 4 warps, one turn a tile, each group's softmax under the other's turn
//   P2930 attn_dec_pair  with P2929, FP8 / NVFP4 rows: two 32-key tiles a turn (128 MMAs a warp, a 64-key block, 96 / 84
//                        KiB) — the compute-bound form (FP8 rows 12-19: 5–11 % at 128K / 1M, measured; NVFP4: estimate,
//                        more so — its bytes floor is 0.47× the mma.sync floor at 16 rows a sequence); bf16 rows keep one
//                        tile a turn
//   (P2928 / P2929 / P2930 on steps with attn_dec_long(rows.pmax, kvh, fmt): bf16 KV at kvh 1 from position 64K, FP8 and
//   NVFP4 at every length — FP8's rule 12-19, NVFP4's not measured yet)
//   P4738 attn_pf_g2     G layers' prefill-kind core as kernels/attn/pf_g2.cuh (a turn one 64-step stream)
//   P4790 attn_pf_g2s    S layers' prefill-kind core on pf_g2.cuh too (PD 1)
//   P4791 attn_pf_gate   pf_g2.cuh: the CTA's gate rows into L2 near the loop's end, the out step's gate words loaded
//                        before its arithmetic (its 32 reads were serial: y may alias g)
//   P4792 attn_pf_qn     pf_g2.cuh: q's prep (norm, × 3.87, RoPE on S) in the prompt core from the projection's raw q —
//                        attn_prep of a prompt step then writes K / V only; attn_core needs the step's rotary table (cs)
//   P2993 attn_dec_tree  decode-kind core on a P813 tree verify step (AttnRows::wpos): the library's tree groups
//                        (core.cuh kDecTree, both kernels) — a tree's chains share row tiles and chunks (the base: each
//                        chain its own sequence — every side chain a whole row tile reading every chunk again); the
//                        tiles below the tree's first position once for all its rows, the rest a chain at a time; each
//                        row's partials the base's, bitwise (test_attn --tree)
// Every decode-kind launch (M ≤ 64) is PDL when P380 dec_pdl is on. All launches are graph-capturable (no host sync,
// rows from device arrays, workspaces from the caller).
#pragma once
#include "core/cache.h"
#include "core/common.h"

namespace PLUS_NS {

enum AttnKind : int { kAttnDec = 0, kAttnPrefill = 1 };  // the step kind (model): decode / verify vs prompt chunks

constexpr int kAttnHd = 128;        // head dim
constexpr int kAttnGqa = 16;        // q heads a KV head
constexpr int kAttnWindow = 2048;   // S layers: keys t − 2047 … t (muse's ring mask delta < 2048, MU model.py:685)
constexpr int kAttnSpecRows = 64;   // rows of one sequence a decode-kind step at most (the model checks it)
constexpr int kAttnRing = kAttnWindow + kAttnSpecRows;  // 2112 ring rows a slot
constexpr int kAttnTile = 64;       // keys a prefill tile / a decode chunk unit (absolute: keys 64u … 64u + 63)
constexpr int kAttnMaxCh = 24;      // decode-kind chunks a sequence at most (G: ⌈units / tpc⌉ ≤ 24; S ≤ 18)
constexpr int kAttnDecLongBf16W2 = 65536;  // bf16 KV at kvh 1 (TP2): P2928 / P2929 / P2930 from this largest position
                                          // of the step — shorter steps keep the base path (node C 12-19, run 3: the long
                                          // form 0–4 % slower at 8K–32K there, faster from 64K; every other form faster at
                                          // every length 8K … 1M)
// P2931 attn_dec_split: the G layers' decode-kind chunks at kvh 1 of ≥ kAttnSplitUnits 64-key units as two halves
// (core.cuh kDecSplitMin) — a sequence's chunks reach it from its last position kAttnSplitPos (dec_tpc: ⌈(p / 64 + 1) /
// 24⌉ ≥ 16): shorter steps keep the base chunks and kernels (no step below it has a halved chunk)
constexpr int kAttnSplitUnits = 16;
constexpr int kAttnSplitPos = 64 * kAttnMaxCh * (kAttnSplitUnits - 1);  // 23,040
// P2993 attn_dec_tree: warps of an S layer's decode-kind row tile on a tree verify step (G layers: P2910's rule)
constexpr int kAttnTreeSWarps = 4;
constexpr int kAttnFreqs = kAttnHd / 2;  // 64 RoPE frequencies
constexpr float kAttnEps = 1e-5f;        // rms_norm_eps (the weightless qk-norm)
constexpr float kAttnQScale = 3.87f;     // qk_scale_factor: muse's q_scale 43.7840518911 / √128 in fp32 (on q, prep)
constexpr double kAttnTheta = 5e5;       // rope_theta (S layers)

// a layer's cache row form (the GQA library's codes kFmtBf16 / kFmtFp8 / kFmtNvfp4): S layers bf16; G layers [model]
// kv_dtype — "fp8" (the default) | "nvfp4" | "bf16"
enum AttnKvFmt : int { kAttnKvBf16 = 0, kAttnKvFp8 = 1, kAttnKvNvfp4 = 3 };
inline const char* kv_name(int fmt) { return fmt == kAttnKvFp8 ? "fp8" : fmt == kAttnKvNvfp4 ? "nvfp4" : "bf16"; }

// a rank's shape for kvh KV heads (1: TP2, 2: TP1)
constexpr int attn_qheads(int kvh) { return kAttnGqa * kvh; }
constexpr int attn_qcols(int kvh) { return kAttnGqa * kvh * kAttnHd; }  // q / gate / y columns (2048 · kvh)
// a KV row: bf16 K[kvh][128] ‖ V[kvh][128] (512·kvh B), e4m3 (256·kvh B) or the NVFP4 record (2·kvh · (64 codes + 8
// scales) = 144·kvh B)
constexpr int attn_row_bytes(int kvh, int fmt) {
  return fmt == kAttnKvBf16 ? 4 * kvh * kAttnHd : fmt == kAttnKvFp8 ? 2 * kvh * kAttnHd : 144 * kvh;
}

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
  // P813 spec_tree (decode-kind only; null: every call as before): a tree verify step (model.cc). pos is each row's
  // logical position (its sequence's p0 + its depth: the RoPE table's and the mask's), the sequences are the tree's
  // chains (rows each the child of the row before; a chain's first position p0 + depth of its first row — its rows
  // below that are rows of its sequence's first chain, at their own positions), wpos[r] the cache position row r is
  // written at (its index position p0 + i: unique). Prep then writes every row's K / V both to the cache at wpos and to
  // kvw (row r), and the core reads each chain's keys from its first position on from kvw (rows r0 + j − p0: the chain
  // itself, in logical order — a chain verified alone reads the same bytes in the same tiles) and the cache below it;
  // no P2900 early tile loads (the cache rows below a chain's first position may be this step's)
  const int* wpos = nullptr;
  // P2994 attn_dec_own (decode-kind G layers; null: every sequence its own key source): [B] sequence b's key source —
  // the row whose position its keys in kvw start at (gqa core.cuh chain_src). model.cc cuts a sequence / chain where the
  // decode chunking's dec_tpc steps (attn_dec_tpc below) so each row's chunks follow its OWN position, as a 1-row decode
  // step's — the later part keeps the first part's row as its source (its keys: the chain's rows in kvw, the cache
  // below)
  const int* src = nullptr;
};
// the G layers' decode-kind chunk width at position p in 64-key units — gqa core.cuh dec_tpc for a non-local layer
// (kTile 64, kMaxCh kAttnMaxCh): a row's chunks, and so its fold order and bits, follow it
constexpr int attn_dec_tpc(int p) {
  return (p / kAttnTile + 1 + kAttnMaxCh - 1) / kAttnMaxCh > 4 ? (p / kAttnTile + 1 + kAttnMaxCh - 1) / kAttnMaxCh : 4;
}

// the long-context decode form of the G layers (P2928 / P2929 / P2930) for a step whose largest position is pmax (−1:
// not given → the long form), kvh KV heads, the G layers' format fmt: every length but bf16 at kvh 1 (from
// kAttnDecLongBf16W2) — a model whose step graphs replay across positions puts this bit in the graph key
inline bool attn_dec_long(int pmax, int kvh, int fmt) {
  return pmax < 0 || pmax >= (fmt == kAttnKvBf16 && kvh == 1 ? kAttnDecLongBf16W2 : 0);
}

// P2931's halves for a step whose largest position is pmax (−1: not given → on) at kvh KV heads (kvh 1 only, the patch
// on): the G layers' decode-kind core on the halves policy — a model whose step graphs replay across positions puts
// this bit in the graph key
bool attn_dec_split(int pmax, int kvh);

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
// s·ring_stride bytes, kAttnRing rows of attn_row_bytes(kvh, kAttnKvBf16)); fmt = the layer's form: S kAttnKvBf16, G
// [model] kv_dtype's (kAttnKvFp8 | kAttnKvNvfp4 | kAttnKvBf16).
struct AttnKv {
  PageView pages;
  uint8_t* ring = nullptr;
  long long ring_stride = 0;  // bytes (≥ kAttnRing · attn_row_bytes(kvh, kAttnKvBf16))
  int fmt = kAttnKvBf16;      // AttnKvFmt
};

// inv_freq (host, load time; the caller uploads it): out [64] fp32 = muse's 1 / fl32(5e5 ^ (2i / 128)) (attn.h above).
void attn_inv_freq(float out[kAttnFreqs]);

// Once a step, before the first S layer (reads only rows.pos): cs [M][64] float2 (cos, sin) — the step's rotary table
// every S layer of the step reads (a per-step buffer of M · 512 B). inv_freq: device [64] (attn_inv_freq).
void attn_rope(const AttnRows& rows, const float* inv_freq, float2* cs, AttnKind kind, cudaStream_t s);

// The prep, one launch: per row the q / k norms (+ RoPE on S layers from cs; cs unused on G layers), q → qo
// [M][qcols] bf16 (ldqo; may be in.q: in place), the row's K / V (kv.fmt's form; S layers bf16):
//   kAttnDec      → the cache (G: pages; S: the ring) — each sequence ≤ kAttnSpecRows rows; P813 (rows.wpos): the
//                 cache at wpos[r] and kvw [M][row bytes] (the same bytes)
//   kAttnPrefill  G: → the pages; S: → kvw [M][row bytes] (the chunk's own rows, read by attn_core; the ring is written
//                 by attn_ring_store after the core: a long chunk's rows would overwrite ring rows its first rows read);
//                 with P4792 no q (the core preps it)
// in.g is not read here.
void attn_prep(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const float2* cs, bf16* qo,
               long ldqo, uint8_t* kvw, AttnKind kind, cudaStream_t s);

// Workspace of a decode-kind core (fp32 chunk partials for up to M rows a call, then P2931's stash / exchange rows —
// core.cuh dec_x_bytes): one per stream that runs it, reserved at load (Caches::workspace) whatever the patch state.
// Prefill-kind needs none (kvw: M × the S rows' bytes, the model's).
size_t attn_ws_bytes(int M, int kvh);

// P2910 attn_dec_tile's warps of a decode-kind core on a G layer for est rows a sequence (4 / 5 / 8; 4 with the patch
// off) — the step graph's key carries it (model.cc)
int attn_dec_warps(int est);

// The core: q = the prep's qo (P4792 on a prompt step: the projection's q, which prep left as it was); g = the gate rows
// (the projection's, bf16); kvw the prefill-kind S rows, a P813 tree step's rows (rows.wpos: prep's kvw), null
// otherwise; y [M][qcols] bf16 (ldy); cs the step's
// rotary table (attn_rope; read by a prompt step's S layers with P4792, else unused).
//   kAttnDec      chunk partials → ws, then the fold (a second launch, PDL) writes y
//   kAttnPrefill  y directly (P2911: the library's turns kernel; P4738 / P4790: pf_g2.cuh)
void attn_core(const AttnRows& rows, const bf16* q, long ldq, const bf16* g, long ldg, const AttnW& w, const AttnKv& kv,
               const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s,
               const float2* cs = nullptr);

// Prefill-kind S layers, after attn_core: rows of position > (the sequence's last) − 2048 from kvw → the ring.
// (A prefill in lanes: prep → core → ring_store per lane, lanes in position order.)
void attn_ring_store(const AttnRows& rows, const AttnW& w, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s);

// P813 spec_tree's commit (model.cc tree_commit): moves [n][3] = (slot, from, to) positions (device), in order — every
// layer's cache row (layers: device [nl] views, a layer's ring set = S, else G pages; rows of attn_row_bytes(kvh, fmt))
// at `from` copied to `to`. A move's `from` may be a later move's `to` (a kept side row lands where an earlier one
// was): the moves run in order (each thread its 16-byte pieces of every move in turn); no move reads an earlier one's
// `to` (a path's kept rows: from = p0 + path[j] ≥ p0 + j = to, increasing).
void attn_kv_move(const AttnKv* layers, int nl, int kvh, const int* moves, int n, cudaStream_t s);

}  // namespace PLUS_NS
