// attn.cu — Muse Glimmer attention (attn.h): the step's rotary table, prep (weightless q / k norms, NEOX RoPE,
// the KV write in the layer's form), core (decode-kind chunks + fold, prefill-kind one pass), prefill ring store.
// Math and rounding points: attn.h. The core and the fold are the GQA block library's (common kernels/gqa/core.cuh,
// shared with Ergo and Inkling) with Glimmer's policy (GlimGqa<kvh>: bf16 rows on S layers, FP8, NVFP4 or bf16 on G
// layers — KF from the layer's form —, local from the call, the σ gate in the out step, no relative bias or sink); P2911 is the library's
// turns kernel (kernels/gqa/pf_turns.cuh). Started from Ergo's attn.cu (rope / prep / both row writes / ring store /
// launches, P2900 / P2902 / P2910) and Inkling's (kv_dtype as a run-time form, the gate in the policy's out step and
// fold, the fold's PRE form). P2928 sets the library's decode item order (core.cuh pv 64), P2929 runs
// the 8-warp G-layer decode-kind core as the library's decode turns kernel (kernels/gqa/dec_turns.cuh) — glim-u2 12-19.
// P4738 runs the G layers' prefill-kind core as kernels/attn/pf_g2.cuh (the turns kernel, one 64-step stream a turn),
// P4790 the S layers' too; P4791 / P4792 are pf_g2.cuh's X forms (the gate rows / out step, q's prep in the core) —
// mg15-attnpf 12-28.
// P2931 gives the G layers' decode-kind chunks at kvh 1 (TP2's rank) the library's halves (core.cuh kDecSplit: each
// chunk two halves merged — the policy GlimGqa<1, true>), a 1-sequence step of ≤ 8 rows on the decode turns kernel's
// cluster form (dec_turns.cuh CL 2: a chunk's halves on a cluster's two CTAs) — glspeed4 12-23.
// P813 spec_tree (AttnRows::wpos, g54-tree-glim 12-28): a tree verify step's rows — prep writes each row to the cache
// at its index position and to kvw, the core reads every chain's own rows from kvw through the library's kvw form (core_k
// and the decode turns kernel: keys from a sequence's first position on at kvw row r0 + j − p0, as a prompt chunk's S
// rows) — the same tiles, chunks and bytes as that chain verified alone; no P2900 early loads on those steps.
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/gqa/core.cuh"
#include "kernels/gqa/dec_turns.cuh"
#include "kernels/gqa/pf_turns.cuh"
#include "kernels/attn/pf_g2.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

int g_attn_dec_nw = 0;  // test override of P2910's warps (0: the rule; tests/bind/attn.cpp only)
int g_attn_dec_cl = 0;  // test override of P2931's cluster form (0: the rule, 1: every step, −1: never)

namespace {

using gk::bf16r;
using gk::pack_bf16x2;
using gqa::fp8x4;
using gqa::ld4;
using gqa::nv4_pack;
using gqa::l2pf;
using gqa::seq_of;

constexpr int kHd = kAttnHd;
static_assert(kAttnTile == 64 && kAttnRing % 64 == 0 && kAttnWindow == 2048, "tile / ring shapes");
// NVFP4 K rows: muse's block order (attn.h "KV row": muse-inference interleaves the k rows, its block b = our dims
// 8b … 8b + 7 and 64 + 8b …) — prep's store and the library's read-back (GlimGqa::kNv4KHalves) take the same map
constexpr bool kKHalves = true;
static_assert(gqa::kI4Codes == 64 && attn_row_bytes(1, kAttnKvNvfp4) == 2 * 64 + 16, "the library's NVFP4 record");
static_assert(attn_row_bytes(1, kAttnKvFp8) == 2 * kAttnHd, "the library's FP8 row: e4m3 K ‖ V");

__device__ __forceinline__ uint8_t* kv_row(const AttnKv& kv, bool local, int slot, int pos, int rb) {  // rb: row bytes
  if (local) return kv.ring + slot * kv.ring_stride + (long long)(pos % kAttnRing) * rb;
  return const_cast<uint8_t*>(kv.pages.at(slot, pos));
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
// sigm's value by the correctly rounded reciprocal (IEEE RN of 1 ⊘ y is one value: __frcp_rn(y) == __fdiv_rn(1, y))
__device__ __forceinline__ float sigm_r(float x) { return __frcp_rn(__fadd_rn(1.f, expf(-x))); }

// ---- the step's rotary table: one thread a (row, frequency) ----------------------------------------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) rope_k(AttnRows R, const float* inv_freq, float2* cs) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= R.M * kAttnFreqs) return;
  const int r = i / kAttnFreqs, f = i % kAttnFreqs, pos = R.pos[r];
  // muse-inference's rotary angle (MU source_transformations/cuda.py:808-811 _offgraph_attention_forward: freqs =
  // torch.outer(input_pos.float(), inv_freq), torch.cos / torch.sin of it): the fp32 product fl(float(pos) · inv_freq),
  // cos / sin of it in fp32 (cosf / sinf)
  const float ang = pos >= 0 ? __fmul_rn(float(pos), inv_freq[f]) : 0.f;
  cs[i] = make_float2(cosf(ang), sinf(ang));
}

// ---- prep: one CTA a row, 8 warps — warp w: q heads (2·KVH)·w …; warps < KVH: k head w; warps KVH … 2·KVH − 1: v head
// w − KVH. A lane holds dims 4·lane … 4·lane + 3 of a head; NEOX pairs (i, i + 64) are lanes (L, L ^ 16) at the same
// slot. muse-inference's rounding points (MU source_transformations/cuda.py:800-811, model/model.py:342-345 scale_query,
// :222-252 rotate_interleaved): the weightless RMSNorm's bf16 output; q only: × 3.87f on that fp32 value, rounded to
// bf16; RoPE (S layers): fp32 rotation of those values, rounded to bf16.
__device__ __forceinline__ void norm_rope(float x[4], const float2* csr, int lane, bool q) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(x[i], x[i], ss);
  ss = gk::warp_sum(ss);
  const float r = __frsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / kHd), kAttnEps));
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = bf16r(__fmul_rn(x[i], r));  // the qk-norm's bf16 output
  if (q) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = bf16r(__fmul_rn(x[i], kAttnQScale));  // scale_query: bf16(fl(n · 3.87f))
  }
  if (csr) {
    const bool hi = lane >= 16;  // this lane holds dims 64 + 4·(lane − 16) … (the pairs' second halves)
    const int f0 = 4 * (lane & 15);
    float p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);  // the pair partner
    const float4 c01 = *reinterpret_cast<const float4*>(csr + f0);      // (cos, sin) of f0, f0 + 1
    const float4 c23 = *reinterpret_cast<const float4*>(csr + f0 + 2);  // of f0 + 2, f0 + 3
    const float c[4] = {c01.x, c01.z, c23.x, c23.z}, sn[4] = {c01.y, c01.w, c23.y, c23.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      x[i] = hi ? __fadd_rn(__fmul_rn(x[i], c[i]), __fmul_rn(p[i], sn[i]))    // y_{i+64} = b·c + a·s
                : __fsub_rn(__fmul_rn(x[i], c[i]), __fmul_rn(p[i], sn[i]));  // y_i = a·c − b·s
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = bf16r(x[i]);
}

template <int KVH, bool PDL>
__global__ void __launch_bounds__(256) prep_k(AttnRows R, AttnIn in, AttnKv kv, const float2* cs, bf16* qo, long ldqo,
                                              uint8_t* kvw, int full, int dest, int doq) {
  constexpr int QPW = 2 * KVH, KVC = KVH * kHd;
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const bool nv = kv.fmt == kAttnKvNvfp4, f8 = kv.fmt == kAttnKvFp8;  // (G layers only: check_kv)
  const int RB = attn_row_bytes(KVH, kv.fmt);
  const float2* csr = full ? nullptr : cs + (long)r * kAttnFreqs;
  // dest: 0 = the cache (ring or pages), 1 = kvw (prefill-kind S), 2 = both (P813: the cache at R.wpos[r], kvw row r)
  uint8_t* row = dest == 1 ? kvw + (long)r * RB : kv_row(kv, !full, R.slot[r], dest == 2 ? R.wpos[r] : pos, RB);
  uint8_t* row2 = dest == 2 ? kvw + (long)r * RB : nullptr;
  // the row's bytes at byte offset o (and at row2's: P813)
  auto put = [&](int o, auto v) {
    *reinterpret_cast<decltype(v)*>(row + o) = v;
    if (row2) *reinterpret_cast<decltype(v)*>(row2 + o) = v;
  };
  // NVFP4 (the library's record): head h's codes at h·64 (K) / (KVH + h)·64 (V), this lane's 2 bytes at 2·lane; its
  // block scale bytes at 2·KVH·64 + 16·h (K 0 … 7 ‖ V 8 … 15), written by the block's first lane
  const int sc = 2 * KVH * 64;
  if (warp < KVH) {  // k head `warp`: the rounded bf16 k (fp8: its e4m3, unit scale, saturating; nvfp4: its NVFP4,
                     // muse's block order)
    float x[4];
    ld4(in.k + r * in.ldk + warp * kHd + 4 * lane, x);
    norm_rope(x, csr, lane, false);
    if (f8) {
      put(warp * kHd + 4 * lane, fp8x4(x[0], x[1], x[2], x[3]));
    } else if (nv) {
      uint32_t sb;
      const uint32_t c = nv4_pack<kKHalves>(x, lane, sb);
      put(warp * 64 + 2 * lane, uint16_t(c));
      if (lane < 16 && !(lane & 1)) put(sc + 16 * warp + (lane >> 1), uint8_t(sb));  // block (lane & 15) >> 1
    } else {
      put((warp * kHd + 4 * lane) * 2, make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3])));
    }
  } else if (warp < 2 * KVH) {  // v head `warp − KVH`: the projection's bf16 v (fp8: its e4m3; nvfp4: its NVFP4)
    const int h = warp - KVH;
    const bf16* src = in.v + r * in.ldv + h * kHd + 4 * lane;
    if (f8) {
      float x[4];
      ld4(src, x);
      put(KVC + h * kHd + 4 * lane, fp8x4(x[0], x[1], x[2], x[3]));
    } else if (nv) {
      float x[4];
      ld4(src, x);
      uint32_t sb;
      const uint32_t c = nv4_pack<false>(x, lane, sb);
      put((KVH + h) * 64 + 2 * lane, uint16_t(c));
      if (!(lane & 3)) put(sc + 16 * h + 8 + (lane >> 2), uint8_t(sb));  // block lane >> 2
    } else {
      put((KVC + h * kHd + 4 * lane) * 2, *reinterpret_cast<const uint2*>(src));
    }
  }
  if (!doq) return;  // P4792: the prompt core normalizes q itself (pf_g2.cuh, Pol::q_norm)
#pragma unroll
  for (int hh = 0; hh < QPW; ++hh) {
    const int c = (QPW * warp + hh) * kHd + 4 * lane;
    float x[4];
    ld4(in.q + r * in.ldq + c, x);
    norm_rope(x, csr, lane, true);
    *reinterpret_cast<uint2*>(qo + r * ldqo + c) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  }
}

// ---- prefill ring store: one warp a row (S layers: bf16 rows) --------------------------------------------------------
template <int KVH>
__global__ void __launch_bounds__(256) ring_store_k(AttnRows R, AttnKv kv, const uint8_t* kvw) {
  const int RB = attn_row_bytes(KVH, kAttnKvBf16);
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= R.M) return;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const int b = seq_of(R, r), pend = R.pos[R.seq[b + 1] - 1];
  if (pos <= pend - kAttnWindow) return;
  uint8_t* dst = kv_row(kv, true, R.slot[r], pos, RB);
  const uint8_t* src = kvw + (long)r * RB;
  for (int i = 16 * lane; i < RB; i += 512)  // RB 512 (kvh 1) or 1024 (kvh 2)
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}

// ---- P813 tree commit: cache rows moved within their slots, every layer (one CTA a layer) -----------------------------
__global__ void __launch_bounds__(64) kv_move_k(const AttnKv* L, int kvh, const int* mv, int n) {
  const AttnKv& kv = L[blockIdx.x];
  const bool local = kv.ring != nullptr;
  const int RB = attn_row_bytes(kvh, kv.fmt);
  for (int i = 0; i < n; i++) {  // (in order: a later move may overwrite an earlier one's source — same thread, same bytes)
    const int sl = mv[3 * i], from = mv[3 * i + 1], to = mv[3 * i + 2];
    const uint8_t* a = kv_row(kv, local, sl, from, RB);
    uint8_t* b = kv_row(kv, local, sl, to, RB);
    for (int o = 16 * threadIdx.x; o < RB; o += 16 * blockDim.x)
      *reinterpret_cast<uint4*>(b + o) = *reinterpret_cast<const uint4*>(a + o);
  }
}

// ---- core: the GQA library's skeleton (kernels/gqa/core.cuh) with Glimmer's policy ----------------------------------
struct CoreArgs {
  AttnRows R;
  const float2* cs;  // P4792: the step's rotary table (S layers; null on G layers)
  const bf16* q;
  const bf16* g;
  long ldq, ldg, ldy;
  AttnKv kv;
  const uint8_t* kvw;
  int local;
  float *po, *pml;  // decode-kind partials: o [kAttnMaxCh][M][QH][128], (m, l) [kAttnMaxCh][M][QH][2]
  float* px;        // P2931: the halves' stash / exchange rows (after pml; core.cuh dec_x_bytes)
  bf16* y;
  int pv;  // patch bits: 1 P2900 attn_dec_pre, 8 P2902 attn_kv_addr, 16 P2912 attn_pf_lean (the turns kernel),
          // 64 P2928 attn_dec_rowin (the decode item order)
};

// Glimmer's policy (KVH KV heads a rank): local layers from the call (S rows bf16, G rows FP8, NVFP4 or bf16), no
// relative bias or sink; the library's score scale kC1 = fp32(128^-½ · log2 e) (SDPA's default: 3.87 is in q);
// y = bf16(bf16(o ⊘ l) · bf16(σ(g))); TN keys a tile 64 prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs
// an SM up to 5 warps, P2910's 8 warps 1); a stage holds the K [TN] ‖ V [TN] rows of the KV head — bf16 read in place
// (Ergo's sliding layers), e4m3 converted to bf16 rows after the tile's barrier (Ergo's global layers), NVFP4 likewise
// (Inkling's INT4 record form, muse's exact read-back: dev.cuh nv4_group); stages 2 prefill-kind, 3 decode-kind (Ergo's); no L2 prefetch ahead of the
// ring (Ergo's)
// SPL (P2931, G layers at kvh 1): decode-kind chunks as the library's two halves (kDecSplit 2)
// TREE (P2993 attn_dec_tree, a P813 tree verify step): the library's decode-kind tree groups (core.cuh kDecTree)
template <int KVH, bool SPL = false, bool TREE = false>
struct GlimGqa {
  using Args = CoreArgs;
  static constexpr int kG = kAttnGqa, kKvH = KVH, kTile = kAttnTile, kMaxCh = kAttnMaxCh;
  static constexpr int kDecSplit = SPL ? 2 : 0, kDecSplitMin = kAttnSplitUnits;
  static constexpr bool kDecTree = TREE;
  static constexpr int kWindow = kAttnWindow, kRing = kAttnRing;
  static constexpr bool kLocalBf16 = false, kRel = false;
  static constexpr int kDRel = 0, kRelExtent = 0, kDecPf = 0;
  static constexpr bool kNv4KHalves = kKHalves;  // NVFP4 K rows: muse's block order (prep's store: the same map)
  static_assert(kAttnHd == 128, "the library's kC1 is 128^-½ (MU model/model.py:409 attn_scale = 1 / √head_dim)");
  static constexpr int stages(int, bool PF) { return PF ? 2 : 3; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args&) {
    return attn_row_bytes(KVH, KF);  // (AttnKvFmt = the library's row codes)
  }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    const bf16* gp = A.g + srow * A.ldg + qh * kHd;
    bf16* yp = A.y + srow * A.ldy + qh * kHd;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
      // muse (MU source_transformations/cuda.py:827 torch.sigmoid(og) * y on bf16 tensors): the attention's bf16
      // output times bf16(σ(gate)), one rounding of the product
      const float y0 = __fmul_rn(bf16r(__fdiv_rn(O[dt][2 * hr], l)), bf16r(sigm(gk::bf16_lo(gv))));
      const float y1 = __fmul_rn(bf16r(__fdiv_rn(O[dt][2 * hr + 1], l)), bf16r(sigm(gk::bf16_hi(gv))));
      *reinterpret_cast<uint32_t*>(yp + d) = pack_bf16x2(y0, y1);
    }
  }
  // P4791 (pf_g2.cuh X & 1): pf_out for both halves of a lane's rows with the 32 gate words loaded first — the same
  // arithmetic on the same words
  static __device__ __forceinline__ void pf_out2(const Args& A, float O[16][4], const float l[2], bool vA, bool vB,
                                                 int srowA, int srowB, int qhA, int qhB, int t4) {
    const bf16* gA = A.g + srowA * A.ldg + qhA * kHd;
    const bf16* gB = A.g + srowB * A.ldg + qhB * kHd;
    uint32_t gv[2][16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      gv[0][dt] = vA ? *reinterpret_cast<const uint32_t*>(gA + d) : 0u;
      gv[1][dt] = vB ? *reinterpret_cast<const uint32_t*>(gB + d) : 0u;
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      if (!(hr ? vB : vA)) continue;
      bf16* yp = A.y + (hr ? srowB : srowA) * A.ldy + (hr ? qhB : qhA) * kHd;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int d = 8 * dt + 2 * t4;
        const float y0 = __fmul_rn(bf16r(__fdiv_rn(O[dt][2 * hr], l[hr])), bf16r(sigm_r(gk::bf16_lo(gv[hr][dt]))));
        const float y1 = __fmul_rn(bf16r(__fdiv_rn(O[dt][2 * hr + 1], l[hr])), bf16r(sigm_r(gk::bf16_hi(gv[hr][dt]))));
        *reinterpret_cast<uint32_t*>(yp + d) = pack_bf16x2(y0, y1);
      }
    }
  }
  // P4792 (pf_g2.cuh X & 2): 16 q rows of step row srow (a lane 4 values of each, prep_k's layout) through prep_k's
  // norm_rope arithmetic, the 16 rows' steps interleaved: each row's Σx² (4 fmaf from 0, then the xor tree 16 … 1 —
  // gk::warp_sum's order), r, the bf16 roundings, × 3.87, the RoPE rotation (local layers: the row's (cos, sin) loaded
  // once: q_cs) — every value as norm_rope makes it
  static __device__ __forceinline__ void q_cs(const Args& A, int srow, int lane, float c[4], float sn[4]) {
    if (!A.cs) return;
    const float2* csr = A.cs + (long)srow * kAttnFreqs;
    const int f0 = 4 * (lane & 15);
    const float4 c01 = *reinterpret_cast<const float4*>(csr + f0);
    const float4 c23 = *reinterpret_cast<const float4*>(csr + f0 + 2);
    c[0] = c01.x, c[1] = c01.z, c[2] = c23.x, c[3] = c23.z, sn[0] = c01.y, sn[1] = c01.w, sn[2] = c23.y, sn[3] = c23.w;
  }
  static __device__ __forceinline__ void q_norm16(const Args& A, float (&x)[16][4], const float c[4], const float sn[4],
                                                  int lane) {
    float ss[16];
#pragma unroll
    for (int hh = 0; hh < 16; ++hh) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) v = fmaf(x[hh][i], x[hh][i], v);
      ss[hh] = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int hh = 0; hh < 16; ++hh) ss[hh] += __shfl_xor_sync(0xffffffffu, ss[hh], o);
    }
#pragma unroll
    for (int hh = 0; hh < 16; ++hh) {
      const float r = __frsqrt_rn(__fadd_rn(__fmul_rn(ss[hh], 1.f / kHd), kAttnEps));
#pragma unroll
      for (int i = 0; i < 4; ++i) x[hh][i] = bf16r(__fmul_rn(x[hh][i], r));
#pragma unroll
      for (int i = 0; i < 4; ++i) x[hh][i] = bf16r(__fmul_rn(x[hh][i], kAttnQScale));
    }
    if (A.cs) {
      const bool hi = lane >= 16;
#pragma unroll
      for (int hh = 0; hh < 16; ++hh) {
        float p[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i] = __shfl_xor_sync(0xffffffffu, x[hh][i], 16);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          x[hh][i] = hi ? __fadd_rn(__fmul_rn(x[hh][i], c[i]), __fmul_rn(p[i], sn[i]))
                        : __fsub_rn(__fmul_rn(x[hh][i], c[i]), __fmul_rn(p[i], sn[i]));
      }
    }
#pragma unroll
    for (int hh = 0; hh < 16; ++hh) {
#pragma unroll
      for (int i = 0; i < 4; ++i) x[hh][i] = bf16r(x[hh][i]);
    }
  }
  struct FoldIn {
    float gv[4];
  };
  // P2900's fold: the gate row into L2 before the wait (Inkling's)
  static __device__ __forceinline__ void fold_prefetch(const Args& A, int r, int qh, int lane) {
    if (lane < 2) l2pf(A.g + r * A.ldg + qh * kHd + lane * 64);
  }
  static __device__ __forceinline__ void fold_load(const Args& A, int r, int qh, int lane, FoldIn& in) {
    ld4(A.g + r * A.ldg + qh * kHd + lane * 4, in.gv);
  }
  // y = bf16(bf16(o ⊘ L) · bf16(σ(g))) (as pf_out)
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float, float L,
                                                  const FoldIn& in) {
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(bf16r(__fdiv_rn(o[i], L)), bf16r(sigm(in.gv[i])));
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHd + lane * 4) =
        make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
  }
};

using gqa::num_sms;
static_assert(int(kAttnKvBf16) == gqa::kFmtBf16 && int(kAttnKvFp8) == gqa::kFmtFp8 && int(kAttnKvNvfp4) == gqa::kFmtNvfp4,
              "AttnKvFmt = the library's row codes");

template <class Pol, int KVH, int KF>
void dec_kvh(const AttnRows& rows, CoreArgs& a, bool full, cudaStream_t s);

// pf_g2.cuh's X forms by run-time bits (P4791 | P4792)
template <class Pol, int KF, int PD>
void g2_x(const CoreArgs& a, int x, int grid, cudaStream_t s) {
  switch (x) {
    case 1: return gqa::pfg2::launch<Pol, KF, PD, 1>(a, grid, s);
    case 2: return gqa::pfg2::launch<Pol, KF, PD, 2>(a, grid, s);
    case 3: return gqa::pfg2::launch<Pol, KF, PD, 3>(a, grid, s);
    default: return gqa::pfg2::launch<Pol, KF, PD, 0>(a, grid, s);
  }
}

// the prompt core runs on pf_g2.cuh for this layer kind: G with P4738, S with P4790 (both with P2911)
bool pf_g2_on(bool full) {
  return patch::on(patch::attn_pf_pvqk) && patch::on(full ? patch::attn_pf_g2 : patch::attn_pf_g2s);
}
// P4792: q's prep in the prompt core (prep_k writes no q) — prep and core take the same answer
bool pf_qn_on(bool full) { return pf_g2_on(full) && patch::on(patch::attn_pf_qn); }

template <int KVH, int KF>
void core_kvh(const AttnRows& rows, CoreArgs& a, bool full, AttnKind kind, cudaStream_t s) {
  using Pol = GlimGqa<KVH>;
  const int M = rows.M, B = rows.B;
  if (kind == kAttnPrefill) {
    const int grid = ((kAttnGqa * M + 127) / 128 + B) * KVH;
    a.pv |= patch::on(patch::attn_pf_lean) ? 16 : 0;  // P2912 (in P2911's kernel)
    // P4738 attn_pf_g2 (G layers): the turns kernel with each turn one stream of 64 steps, fragments PD steps ahead —
    // PD 3 at kvh 1, 1 at kvh 2 (test_attn --pf-g2, B 12-23: the faster of 1 / 2 / 3 at each world); P4790 attn_pf_g2s
    // (S layers, bf16 rows): PD 1 (B 12-28 probe, kvh 1 8192 @0: turns 2.025, PD 1 / 2 / 3 1.944 / 1.956 / 1.967 ms)
    const int x = (patch::on(patch::attn_pf_gate) ? 1 : 0) | (pf_qn_on(full) ? 2 : 0);
    if (full && pf_g2_on(true)) {
      g2_x<Pol, KF, KVH == 1 ? 3 : 1>(a, x, grid, s);
    } else if (!full && pf_g2_on(false)) {
      if constexpr (KF == gqa::kFmtBf16) g2_x<Pol, KF, 1>(a, x, grid, s);
    } else if (patch::on(patch::attn_pf_pvqk)) gqa::pft::launch_turns<Pol, KF>(a, grid, s);  // P2911
    else gqa::launch_core<Pol, 8, 64, KF, true, false>(a, grid, s);
    return;
  }
  // P2931 attn_dec_split: the G layers' decode-kind chunks at kvh 1 of ≥ kAttnSplitUnits units as two halves, on the
  // steps whose largest position reaches kAttnSplitPos (shorter steps: no chunk that long — the base policy and
  // kernels); TP1's two KV heads give a 1-sequence step its 48 CTAs already: no halves there
  // P2993 attn_dec_tree: a P813 tree verify step's chains as the library's tree groups (one row tile and chunk set a
  // tree; the same partials, bitwise)
  const bool tree = rows.wpos && patch::on(patch::attn_dec_tree);
  if constexpr (KVH == 1) {
    if (full && attn_dec_split(rows.pmax, KVH))
      return tree ? dec_kvh<GlimGqa<1, true, true>, KVH, KF>(rows, a, full, s)
                  : dec_kvh<GlimGqa<1, true>, KVH, KF>(rows, a, full, s);
  }
  tree ? dec_kvh<GlimGqa<KVH, false, true>, KVH, KF>(rows, a, full, s) : dec_kvh<Pol, KVH, KF>(rows, a, full, s);
}

template <class Pol, int KVH, int KF>
void dec_kvh(const AttnRows& rows, CoreArgs& a, bool full, cudaStream_t s) {
  constexpr int QH = attn_qheads(KVH);
  const int M = rows.M, B = rows.B;
  // (P813 tree rows: no P2900 early tile loads — a side chain's keys below its first position are this step's rows)
  const bool pdl = p380::on(M), pre = pdl && patch::on(patch::attn_dec_pre) && !rows.wpos;
  // P2910 attn_dec_tile: the row tile from the step's rows a sequence (⌈M / B⌉, or rows.est when B is padded) — a row
  // is 16 (token, head) rows = one warp: ≤ 4 → 4 warps, 5 → 5, more → 8 (1 CTA an SM); S layers keep 4
  constexpr bool TREE = gqa::tree_of<Pol>::v;
  int nw = full ? attn_dec_warps(rows.est > 0 ? rows.est : (M + B - 1) / B) : TREE ? kAttnTreeSWarps : 4;
  if (g_attn_dec_nw) nw = g_attn_dec_nw;  // test override (test_attn: every variant at one shape)
  const int bound = ((kAttnGqa * M + 63) / 64 + B) * KVH * kAttnMaxCh;
  const int grid = std::min((nw > 5 ? 1 : 2) * num_sms(), bound);
  a.pv |= pre ? 1 : 0;
  // P2928 attn_dec_rowin (G layers): the library's decode item order row tile before chunk (pv 64) — a chunk's row
  // tiles on neighbouring CTAs, its rows read from DRAM once when the items exceed a wave (TP1's two KV heads)
  // (P2928 / P2929 / P2930: attn_dec_long — bf16 KV at kvh 1 from the step's largest position 64K, else every step)
  const bool lng = full && attn_dec_long(rows.pmax, KVH, KF);
  if (lng && patch::on(patch::attn_dec_rowin)) a.pv |= 64;
  // P2931's cluster form (with P2929): a 1-sequence step of ≤ 8 rows (one 8-warp row tile: ≤ 24 chunks, 24 CTAs of
  // 48 SMs) — each chunk's halves on a cluster's two CTAs, whatever the context or P2910's warps (the same partials
  // as every other form); FP8 / NVFP4 rows two tiles a turn with P2930
  bool cl = false;
  if constexpr (gqa::split_of<Pol>::v != 0 && !TREE) {  // (tree groups: the in-turn halves only)
    cl = (g_attn_dec_cl ? g_attn_dec_cl > 0 : B == 1 && M <= 8) && patch::on(patch::attn_dec_turns);
  }
  auto go = [&](auto w) {
    constexpr int NW = decltype(w)::value;
    pdl ? gqa::launch_core<Pol, NW, 32, KF, false, true>(a, grid, s)
        : gqa::launch_core<Pol, NW, 32, KF, false, false>(a, grid, s);
  };
  // P2929 attn_dec_turns (G layers, 8-warp row tiles): the library's decode-kind turns kernel (kernels/gqa/dec_turns.cuh);
  // P2930 attn_dec_pair: two 32-key tiles a turn — converted rows only (compute-bound: e4m3 rows 5–11 % at 128K / 1M,
  // node C 12-19; NVFP4 rows, fewer bytes still: estimate, not measured yet; bf16 rows are at the bytes floor already
  // and lost 0–5 % with it)
  if (cl) {
    if constexpr (gqa::split_of<Pol>::v != 0 && !TREE) {
      // clusters: as many as the step's jobs can use (≥ its jobs: every row tile × 24 chunks), one an SM pair at most
      const long jobs = long((kAttnGqa * M + 127) / 128 + B) * KVH * kAttnMaxCh;
      const int g2 = 2 * int(std::min<long>(jobs, num_sms() / 2));  // (≤ dec_x_bytes' clusters)
      if (KF != gqa::kFmtBf16 && patch::on(patch::attn_dec_pair))
        pdl ? gqa::dtn::launch<Pol, KF, true, 2, 2>(a, g2, s) : gqa::dtn::launch<Pol, KF, false, 2, 2>(a, g2, s);
      else
        pdl ? gqa::dtn::launch<Pol, KF, true, 1, 2>(a, g2, s) : gqa::dtn::launch<Pol, KF, false, 1, 2>(a, g2, s);
    }
  } else if (lng && nw == 8 && patch::on(patch::attn_dec_turns)) {
    if (KF != gqa::kFmtBf16 && patch::on(patch::attn_dec_pair))
      pdl ? gqa::dtn::launch<Pol, KF, true, 2>(a, grid, s) : gqa::dtn::launch<Pol, KF, false, 2>(a, grid, s);
    else
      pdl ? gqa::dtn::launch<Pol, KF, true, 1>(a, grid, s) : gqa::dtn::launch<Pol, KF, false, 1>(a, grid, s);
  } else
    nw == 8 ? go(std::integral_constant<int, 8>{}) : nw == 5 ? go(std::integral_constant<int, 5>{})
            : go(std::integral_constant<int, 4>{});
  if (pre) p380::launch(gqa::fold_k<Pol, true, true>, dim3(M, QH / 8), dim3(256), 0, s, a);
  else if (pdl) p380::launch(gqa::fold_k<Pol, true>, dim3(M, QH / 8), dim3(256), 0, s, a);
  else gqa::fold_k<Pol, false><<<dim3(M, QH / 8), 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void check_kv(int kvh, int fmt, bool full) {
  if (kvh != 1 && kvh != 2) qlog::fail("attn", "kvh %d (1: world 2, 2: world 1)", kvh);
  if (fmt != kAttnKvBf16 && !(full && (fmt == kAttnKvFp8 || fmt == kAttnKvNvfp4)))
    qlog::fail("attn", "kv fmt %d on a%s layer (S: 0 bf16; G: 0 bf16, 1 fp8, 3 nvfp4)", fmt, full ? " G" : "n S");
}

}  // namespace

// muse-inference's inv_freq (MU model/model.py:438-446 _compute_inv_freq, run on the CPU when the model's buffers are
// materialized, :1151-1157): 1.0 / (rope_theta ** (torch.arange(0, 128, 2, float32) / 128)) — the exponent an exact fp32
// quotient, torch's CPU pow of fp32 5e5 (correctly rounded here: the double pow rounded once to fp32 — 64 of 64 equal
// on torch 2.15 arm64, 12-21), then the IEEE reciprocal in fp32 (test_attn compares with the node's torch on the CPU)
void attn_inv_freq(float out[kAttnFreqs]) {
  static_assert(kAttnTheta == 5e5 && kAttnHd == 128, "θ 5e5, head dim 128");
  for (int i = 0; i < kAttnFreqs; ++i) {
    const float e = float(2 * i) / float(kAttnHd);  // exact (i / 64)
    const float p = float(std::pow(double(float(kAttnTheta)), double(e)));
    out[i] = 1.f / p;
  }
}

void attn_rope(const AttnRows& rows, const float* inv_freq, float2* cs, AttnKind kind, cudaStream_t s) {
  if (rows.M <= 0) return;
  const int grid = (rows.M * kAttnFreqs + 255) / 256;
  if (kind == kAttnDec && p380::on(rows.M)) p380::launch(rope_k<true>, dim3(grid), dim3(256), 0, s, rows, inv_freq, cs);
  else rope_k<false><<<grid, 256, 0, s>>>(rows, inv_freq, cs);
  CUDA_CHECK(cudaGetLastError());
}

void attn_prep(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const float2* cs, bf16* qo,
               long ldqo, uint8_t* kvw, AttnKind kind, cudaStream_t s) {
  if (rows.M <= 0) return;
  check_kv(w.kvh, kv.fmt, w.full);
  if (rows.wpos && kind != kAttnDec) qlog::fail("attn", "P813 tree rows (wpos) on a prefill-kind step");
  const int dest = kind == kAttnPrefill && !w.full ? 1 : rows.wpos ? 2 : 0;  // (2: P813, the cache and kvw)
  if (dest && !kvw) qlog::fail("attn", dest == 2 ? "P813 tree prep needs kvw" : "prefill-kind S prep needs kvw");
  if (!w.full && !cs) qlog::fail("attn", "S prep needs the step's rotary table");
  const bool pdl = kind == kAttnDec && p380::on(rows.M);
  const int doq = kind == kAttnPrefill && pf_qn_on(w.full) ? 0 : 1;  // P4792: the prompt core preps q
  auto go = [&](auto kc) {
    constexpr int K = decltype(kc)::value;
    if (pdl) p380::launch(prep_k<K, true>, dim3(rows.M), dim3(256), 0, s, rows, in, kv, cs, qo, ldqo, kvw, int(w.full), dest, doq);
    else prep_k<K, false><<<rows.M, 256, 0, s>>>(rows, in, kv, cs, qo, ldqo, kvw, int(w.full), dest, doq);
  };
  w.kvh == 1 ? go(std::integral_constant<int, 1>{}) : go(std::integral_constant<int, 2>{});
  CUDA_CHECK(cudaGetLastError());
}

int attn_dec_warps(int est) { return !patch::on(patch::attn_dec_tile) || est <= 4 ? 4 : est <= 5 ? 5 : 8; }

bool attn_dec_split(int pmax, int kvh) {
  return kvh == 1 && patch::on(patch::attn_dec_split) && (pmax < 0 || pmax >= kAttnSplitPos);
}

// P2931's rows beyond the partials: launches of ≤ 2·SMs CTAs of ≤ 160 threads (core_k 4 / 5 warps) or SMs of 256, the
// cluster form ≤ SMs / 2 clusters
static size_t attn_x_bytes() { return gqa::dec_x_bytes(2 * num_sms() * 160, num_sms() / 2); }

int attn_dec_cl_max(int fmt) {  // (tests: the cluster form's resident clusters, two tiles a turn)
  return fmt == kAttnKvFp8 ? gqa::dtn::max_clusters<GlimGqa<1, true>, gqa::kFmtFp8, 2>()
                           : gqa::dtn::max_clusters<GlimGqa<1, true>, gqa::kFmtNvfp4, 2>();
}

size_t attn_ws_bytes(int M, int kvh) {
  return size_t(kAttnMaxCh) * M * attn_qheads(kvh) * (kAttnHd + 2) * sizeof(float) + attn_x_bytes();
}

void attn_core(const AttnRows& rows, const bf16* q, long ldq, const bf16* g, long ldg, const AttnW& w, const AttnKv& kv,
               const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s, const float2* cs) {
  const int M = rows.M;
  if (M <= 0) return;
  check_kv(w.kvh, kv.fmt, w.full);
  if (kind == kAttnPrefill && !w.full && pf_qn_on(false) && !cs)
    qlog::fail("attn", "prefill-kind S core with P4792 needs the step's rotary table");
  CoreArgs a;
  a.R = rows, a.cs = w.full ? nullptr : cs, a.q = q, a.g = g, a.ldq = ldq, a.ldg = ldg, a.ldy = ldy;
  // kvw: a prompt step's S rows; P813 tree rows (decode-kind, rows.wpos): every row (prep's copy) — each chain's keys
  // from its first position on
  if (rows.wpos && (kind != kAttnDec || !kvw)) qlog::fail("attn", "P813 tree rows: decode-kind with kvw");
  a.kv = kv, a.kvw = (kind == kAttnPrefill && !w.full) || rows.wpos ? kvw : nullptr, a.local = !w.full, a.y = y;
  a.po = static_cast<float*>(ws);
  a.pml = a.po ? a.po + size_t(kAttnMaxCh) * M * attn_qheads(w.kvh) * kAttnHd : nullptr;
  a.px = a.pml ? a.pml + size_t(kAttnMaxCh) * M * attn_qheads(w.kvh) * 2 : nullptr;  // (16-B aligned: 24·16·130·4·M B)
  a.pv = patch::on(patch::attn_kv_addr) ? 8 : 0;
  if (kind == kAttnPrefill && !w.full && !kvw) qlog::fail("attn", "prefill-kind S core needs kvw");
  if (kind == kAttnDec && !ws) qlog::fail("attn", "decode-kind core needs its workspace");
  auto go = [&](auto kc) {  // (FP8 / NVFP4: G layers only)
    constexpr int K = decltype(kc)::value;
    switch (kv.fmt) {
      case kAttnKvFp8: return core_kvh<K, gqa::kFmtFp8>(rows, a, w.full, kind, s);
      case kAttnKvNvfp4: return core_kvh<K, gqa::kFmtNvfp4>(rows, a, w.full, kind, s);
      default: return core_kvh<K, gqa::kFmtBf16>(rows, a, w.full, kind, s);
    }
  };
  w.kvh == 1 ? go(std::integral_constant<int, 1>{}) : go(std::integral_constant<int, 2>{});
}

void attn_ring_store(const AttnRows& rows, const AttnW& w, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s) {
  if (rows.M <= 0) return;
  check_kv(w.kvh, kv.fmt, false);  // (S layers)
  if (w.kvh == 1) ring_store_k<1><<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  else ring_store_k<2><<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  CUDA_CHECK(cudaGetLastError());
}

void attn_kv_move(const AttnKv* layers, int nl, int kvh, const int* moves, int n, cudaStream_t s) {
  if (n <= 0 || nl <= 0) return;
  if (kvh != 1 && kvh != 2) qlog::fail("attn", "kv move: kvh %d", kvh);
  kv_move_k<<<nl, 64, 0, s>>>(layers, kvh, moves, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
