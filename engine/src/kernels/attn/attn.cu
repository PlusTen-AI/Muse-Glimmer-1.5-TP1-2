// attn.cu — Muse Glimmer attention (attn.h): the step's rotary table, prep (weightless q / k norms, q × 3.87, NEOX RoPE,
// the KV write in the kv_dtype's form), core (decode-kind chunks + fold, prefill-kind one pass), prefill ring store.
// Math and rounding points: attn.h. The core and the fold are the GQA block library's (common kernels/gqa/core.cuh,
// shared with Ergo and Inkling) with Glimmer's policy (GlimGqa<kvh>: e4m3 or bf16 rows — KF from kv_dtype, both layer
// kinds alike —, local from the call, the σ gate in the out step, no relative bias or sink); P2911 is the library's
// turns kernel (kernels/gqa/pf_turns.cuh). Started from Ergo's attn.cu (rope / prep / both row writes / ring store /
// launches, P2900 / P2902 / P2910) and Inkling's (kv_dtype as a run-time form, the gate in the policy's out step and
// fold, the fold's PRE form). P2928 sets the library's decode item order (core.cuh pv 64), P2929 runs
// the 8-warp G-layer decode-kind core as the library's decode turns kernel (kernels/gqa/dec_turns.cuh) — glim-u2 12-19.
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/gqa/core.cuh"
#include "kernels/gqa/dec_turns.cuh"
#include "kernels/gqa/pf_turns.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

int g_attn_dec_nw = 0;  // test override of P2910's warps (0: the rule; tests/bind/attn.cpp only)

namespace {

using gk::bf16r;
using gk::pack_bf16x2;
using gqa::fp8x4;
using gqa::ld4;
using gqa::l2pf;
using gqa::seq_of;

constexpr int kHd = kAttnHd;
static_assert(kAttnTile == 64 && kAttnRing % 64 == 0 && kAttnWindow == 2048, "tile / ring shapes");

__device__ __forceinline__ uint8_t* kv_row(const AttnKv& kv, bool local, int slot, int pos, int rb) {  // rb: row bytes
  if (local) return kv.ring + slot * kv.ring_stride + (long long)(pos % kAttnRing) * rb;
  return const_cast<uint8_t*>(kv.pages.at(slot, pos));
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// ---- the step's rotary table: one thread a (row, frequency) ----------------------------------------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) rope_k(AttnRows R, const float* inv_freq, float2* cs) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= R.M * kAttnFreqs) return;
  const int r = i / kAttnFreqs, f = i % kAttnFreqs, pos = R.pos[r];
  double sn = 0.0, cn = 1.0;
  if (pos >= 0) sincos(double(pos) * double(inv_freq[f]), &sn, &cn);
  cs[i] = make_float2(__double2float_rn(cn), __double2float_rn(sn));
}

// ---- prep: one CTA a row, 8 warps — warp w: q heads (2·KVH)·w …; warps < KVH: k head w; warps KVH … 2·KVH − 1: v head
// w − KVH. A lane holds dims 4·lane … 4·lane + 3 of a head; NEOX pairs (i, i + 64) are lanes (L, L ^ 16) at the same
// slot. The norm, × 3.87 (q) and RoPE in fp32, one bf16 rounding at the end.
__device__ __forceinline__ void norm_rope(float x[4], float scale, const float2* csr, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(x[i], x[i], ss);
  ss = gk::warp_sum(ss);
  const float r = __frsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / kHd), kAttnEps));
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __fmul_rn(x[i], r);
  if (scale != 1.f) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = __fmul_rn(x[i], scale);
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
                                              uint8_t* kvw, int full, int dest) {
  constexpr int QPW = 2 * KVH, KVC = KVH * kHd;
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const bool f8 = kv.fmt == kAttnKvFp8;
  const int RB = attn_row_bytes(KVH, kv.fmt), esz = f8 ? 1 : 2;  // row bytes, bytes an element
  const float2* csr = full ? nullptr : cs + (long)r * kAttnFreqs;
  // dest: 0 = the cache (ring or pages), 1 = kvw (prefill-kind S)
  uint8_t* row = dest ? kvw + (long)r * RB : kv_row(kv, !full, R.slot[r], pos, RB);
  if (warp < KVH) {  // k head `warp`: the rounded bf16 k (fp8: its e4m3, unit scale, saturating)
    float x[4];
    ld4(in.k + r * in.ldk + warp * kHd + 4 * lane, x);
    norm_rope(x, 1.f, csr, lane);
    uint8_t* d = row + (warp * kHd + 4 * lane) * esz;
    if (f8) *reinterpret_cast<uint32_t*>(d) = fp8x4(x[0], x[1], x[2], x[3]);
    else *reinterpret_cast<uint2*>(d) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  } else if (warp < 2 * KVH) {  // v head `warp − KVH`: the projection's bf16 v (fp8: its e4m3)
    const bf16* src = in.v + r * in.ldv + (warp - KVH) * kHd + 4 * lane;
    uint8_t* d = row + (KVC + (warp - KVH) * kHd + 4 * lane) * esz;
    if (f8) {
      float x[4];
      ld4(src, x);
      *reinterpret_cast<uint32_t*>(d) = fp8x4(x[0], x[1], x[2], x[3]);
    } else {
      *reinterpret_cast<uint2*>(d) = *reinterpret_cast<const uint2*>(src);
    }
  }
#pragma unroll
  for (int hh = 0; hh < QPW; ++hh) {
    const int c = (QPW * warp + hh) * kHd + 4 * lane;
    float x[4];
    ld4(in.q + r * in.ldq + c, x);
    norm_rope(x, kAttnQScale, csr, lane);
    *reinterpret_cast<uint2*>(qo + r * ldqo + c) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  }
}

// ---- prefill ring store: one warp a row ------------------------------------------------------------------------------
template <int KVH>
__global__ void __launch_bounds__(256) ring_store_k(AttnRows R, AttnKv kv, const uint8_t* kvw) {
  const int RB = attn_row_bytes(KVH, kv.fmt);
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= R.M) return;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const int b = seq_of(R, r), pend = R.pos[R.seq[b + 1] - 1];
  if (pos <= pend - kAttnWindow) return;
  uint8_t* dst = kv_row(kv, true, R.slot[r], pos, RB);
  const uint8_t* src = kvw + (long)r * RB;
  for (int i = 16 * lane; i < RB; i += 512)  // RB 256 (fp8, kvh 1: lanes 0–15), 512 or 1024
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}

// ---- core: the GQA library's skeleton (kernels/gqa/core.cuh) with Glimmer's policy ----------------------------------
struct CoreArgs {
  AttnRows R;
  const bf16* q;
  const bf16* g;
  long ldq, ldg, ldy;
  AttnKv kv;
  const uint8_t* kvw;
  int local;
  float *po, *pml;  // decode-kind partials: o [kAttnMaxCh][M][QH][128], (m, l) [kAttnMaxCh][M][QH][2]
  bf16* y;
  int pv;  // patch bits: 1 P2900 attn_dec_pre, 8 P2902 attn_kv_addr, 16 P2912 attn_pf_lean (the turns kernel),
          // 64 P2928 attn_dec_rowin (the decode item order)
};

// Glimmer's policy (KVH KV heads a rank): local layers from the call (both kinds' rows have the kv_dtype's form), no
// relative bias or sink; y = bf16((o ⊘ l) · σ(g)); TN keys a tile 64 prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs
// an SM up to 5 warps, P2910's 8 warps 1); a stage holds the K [TN] ‖ V [TN] rows of the KV head — bf16 read in place
// (Ergo's sliding layers), e4m3 converted to bf16 rows after the tile's barrier (Ergo's global layers); stages 2
// prefill-kind, 3 decode-kind (Ergo's); no L2 prefetch ahead of the ring (Ergo's)
template <int KVH>
struct GlimGqa {
  using Args = CoreArgs;
  static constexpr int kG = kAttnGqa, kKvH = KVH, kTile = kAttnTile, kMaxCh = kAttnMaxCh;
  static constexpr int kWindow = kAttnWindow, kRing = kAttnRing;
  static constexpr bool kLocalBf16 = false, kRel = false;
  static constexpr int kDRel = 0, kRelExtent = 0, kDecPf = 0;
  static constexpr int stages(int, bool PF) { return PF ? 2 : 3; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args&) {
    return attn_row_bytes(KVH, KF == gqa::kFmtBf16 ? kAttnKvBf16 : kAttnKvFp8);
  }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    const bf16* gp = A.g + srow * A.ldg + qh * kHd;
    bf16* yp = A.y + srow * A.ldy + qh * kHd;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int d = 8 * dt + 2 * t4;
      const uint32_t gv = *reinterpret_cast<const uint32_t*>(gp + d);
      const float y0 = __fmul_rn(__fdiv_rn(O[dt][2 * hr], l), sigm(gk::bf16_lo(gv)));
      const float y1 = __fmul_rn(__fdiv_rn(O[dt][2 * hr + 1], l), sigm(gk::bf16_hi(gv)));
      *reinterpret_cast<uint32_t*>(yp + d) = pack_bf16x2(y0, y1);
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
  // y = bf16((o ⊘ L) · σ(g))
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float, float L,
                                                  const FoldIn& in) {
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(__fdiv_rn(o[i], L), sigm(in.gv[i]));
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHd + lane * 4) =
        make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
  }
};

using gqa::num_sms;
static_assert(int(kAttnKvBf16) == gqa::kFmtBf16 && int(kAttnKvFp8) == gqa::kFmtFp8, "kv_dtype = the library's row codes");

template <int KVH, int KF>
void core_kvh(const AttnRows& rows, CoreArgs& a, bool full, AttnKind kind, cudaStream_t s) {
  using Pol = GlimGqa<KVH>;
  constexpr int QH = attn_qheads(KVH);
  const int M = rows.M, B = rows.B;
  if (kind == kAttnPrefill) {
    const int grid = ((kAttnGqa * M + 127) / 128 + B) * KVH;
    a.pv |= patch::on(patch::attn_pf_lean) ? 16 : 0;  // P2912 (in P2911's kernel)
    if (patch::on(patch::attn_pf_pvqk)) gqa::pft::launch_turns<Pol, KF>(a, grid, s);  // P2911
    else gqa::launch_core<Pol, 8, 64, KF, true, false>(a, grid, s);
    return;
  }
  const bool pdl = p380::on(M), pre = pdl && patch::on(patch::attn_dec_pre);
  // P2910 attn_dec_tile: the row tile from the step's rows a sequence (⌈M / B⌉, or rows.est when B is padded) — a row
  // is 16 (token, head) rows = one warp: ≤ 4 → 4 warps, 5 → 5, more → 8 (1 CTA an SM); S layers keep 4
  int nw = full ? attn_dec_warps(rows.est > 0 ? rows.est : (M + B - 1) / B) : 4;
  if (g_attn_dec_nw) nw = g_attn_dec_nw;  // test override (test_attn: every variant at one shape)
  const int bound = ((kAttnGqa * M + 63) / 64 + B) * KVH * kAttnMaxCh;
  const int grid = std::min((nw > 5 ? 1 : 2) * num_sms(), bound);
  a.pv |= pre ? 1 : 0;
  // P2928 attn_dec_rowin (G layers): the library's decode item order row tile before chunk (pv 64) — a chunk's row
  // tiles on neighbouring CTAs, its rows read from DRAM once when the items exceed a wave (TP1's two KV heads)
  // (P2928 / P2929 / P2930: attn_dec_long — bf16 KV at kvh 1 from the step's largest position 64K, else every step)
  const bool lng = full && attn_dec_long(rows.pmax, KVH, KF == gqa::kFmtFp8 ? kAttnKvFp8 : kAttnKvBf16);
  if (lng && patch::on(patch::attn_dec_rowin)) a.pv |= 64;
  auto go = [&](auto w) {
    constexpr int NW = decltype(w)::value;
    pdl ? gqa::launch_core<Pol, NW, 32, KF, false, true>(a, grid, s)
        : gqa::launch_core<Pol, NW, 32, KF, false, false>(a, grid, s);
  };
  // P2929 attn_dec_turns (G layers, 8-warp row tiles): the library's decode-kind turns kernel (kernels/gqa/dec_turns.cuh);
  // P2930 attn_dec_pair: two 32-key tiles a turn — e4m3 rows only (compute-bound: 5–11 % at 128K / 1M; bf16 rows are
  // at the bytes floor already and lost 0–5 % with it, node C 12-19)
  if (lng && nw == 8 && patch::on(patch::attn_dec_turns)) {
    if (KF == gqa::kFmtFp8 && patch::on(patch::attn_dec_pair))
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

void check_kv(int kvh, int fmt) {
  if (kvh != 1 && kvh != 2) qlog::fail("attn", "kvh %d (1: world 2, 2: world 1)", kvh);
  if (fmt != kAttnKvBf16 && fmt != kAttnKvFp8) qlog::fail("attn", "kv fmt %d (0 bf16, 1 fp8)", fmt);
}

}  // namespace

void attn_inv_freq(float out[kAttnFreqs]) {
  // the references' values as torch computes them on the host: 1.0 / (500000.0 ** (arange(0, 128, 2, float32) / 128))
  // (transformers _compute_default_rope_parameters / vLLM RotaryEmbedding: a vectorized fp32 pow, then an fp32
  // reciprocal; torch 2.15 arm64 CPU, 12-19) — bit patterns; a correctly rounded 5e5^(−i/64) differs in 18 entries
  // (2, 4, 8, 10, 14, 19, 22, 24, 25, 29, 32, 33, 41, 44, 47, 51, 52, 57); test_attn compares with the node's torch
  static const uint32_t kBits[kAttnFreqs] = {
      0x3f800000, 0x3f508ac1, 0x3f29e1c6, 0x3f0a6384, 0x3ee177bc, 0x3eb7ab7d, 0x3e959ee3, 0x3e73c461, 0x3e4693b0,
      0x3e21c3a0, 0x3e03c6a0, 0x3dd6b19c, 0x3daee4ad, 0x3d8e7898, 0x3d681e67, 0x3d3d1684, 0x3d1a08c8, 0x3cfaf53f,
      0x3ccc6f49, 0x3ca68939, 0x3c87a9c3, 0x3c5d06ec, 0x3c340d6d, 0x3c12ac7f, 0x3beef74f, 0x3bc2aa76, 0x3b9e9402,
      0x3b812e35, 0x3b527720, 0x3b2b72dc, 0x3b0baa41, 0x3ae38c10, 0x3ab95d21, 0x3a970023, 0x3a7603ea, 0x3a486886,
      0x3a23418d, 0x3a04fdbf, 0x39d8ac81, 0x39b08199, 0x398fc8f8, 0x396a426f, 0x393ed4f4, 0x391b7475, 0x38fd45c3,
      0x38ce51f5, 0x38a8126b, 0x3888ea0f, 0x385f10c4, 0x3835b687, 0x381406cb, 0x37f12b80, 0x37c47610, 0x37a00a69,
      0x37825f34, 0x37546808, 0x372d07a7, 0x370cf400, 0x36e5a54d, 0x36bb12c7, 0x369864a7, 0x367848c2, 0x364a41b0,
      0x3624c2ff};
  static_assert(kAttnTheta == 5e5 && kAttnHd == 128, "the table is θ 5e5, head dim 128");
  for (int i = 0; i < kAttnFreqs; ++i) std::memcpy(&out[i], &kBits[i], 4);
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
  check_kv(w.kvh, kv.fmt);
  const int dest = kind == kAttnPrefill && !w.full ? 1 : 0;
  if (dest && !kvw) qlog::fail("attn", "prefill-kind S prep needs kvw");
  if (!w.full && !cs) qlog::fail("attn", "S prep needs the step's rotary table");
  const bool pdl = kind == kAttnDec && p380::on(rows.M);
  auto go = [&](auto kc) {
    constexpr int K = decltype(kc)::value;
    if (pdl) p380::launch(prep_k<K, true>, dim3(rows.M), dim3(256), 0, s, rows, in, kv, cs, qo, ldqo, kvw, int(w.full), dest);
    else prep_k<K, false><<<rows.M, 256, 0, s>>>(rows, in, kv, cs, qo, ldqo, kvw, int(w.full), dest);
  };
  w.kvh == 1 ? go(std::integral_constant<int, 1>{}) : go(std::integral_constant<int, 2>{});
  CUDA_CHECK(cudaGetLastError());
}

int attn_dec_warps(int est) { return !patch::on(patch::attn_dec_tile) || est <= 4 ? 4 : est <= 5 ? 5 : 8; }

size_t attn_ws_bytes(int M, int kvh) {
  return size_t(kAttnMaxCh) * M * attn_qheads(kvh) * (kAttnHd + 2) * sizeof(float);
}

void attn_core(const AttnRows& rows, const bf16* q, long ldq, const bf16* g, long ldg, const AttnW& w, const AttnKv& kv,
               const uint8_t* kvw, void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s) {
  const int M = rows.M;
  if (M <= 0) return;
  check_kv(w.kvh, kv.fmt);
  CoreArgs a;
  a.R = rows, a.q = q, a.g = g, a.ldq = ldq, a.ldg = ldg, a.ldy = ldy;
  a.kv = kv, a.kvw = kind == kAttnPrefill && !w.full ? kvw : nullptr, a.local = !w.full, a.y = y;
  a.po = static_cast<float*>(ws);
  a.pml = a.po ? a.po + size_t(kAttnMaxCh) * M * attn_qheads(w.kvh) * kAttnHd : nullptr;
  a.pv = patch::on(patch::attn_kv_addr) ? 8 : 0;
  if (kind == kAttnPrefill && !w.full && !kvw) qlog::fail("attn", "prefill-kind S core needs kvw");
  if (kind == kAttnDec && !ws) qlog::fail("attn", "decode-kind core needs its workspace");
  const bool f8 = kv.fmt == kAttnKvFp8;
  if (w.kvh == 1) f8 ? core_kvh<1, gqa::kFmtFp8>(rows, a, w.full, kind, s) : core_kvh<1, gqa::kFmtBf16>(rows, a, w.full, kind, s);
  else f8 ? core_kvh<2, gqa::kFmtFp8>(rows, a, w.full, kind, s) : core_kvh<2, gqa::kFmtBf16>(rows, a, w.full, kind, s);
}

void attn_ring_store(const AttnRows& rows, const AttnW& w, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s) {
  if (rows.M <= 0) return;
  check_kv(w.kvh, kv.fmt);
  if (w.kvh == 1) ring_store_k<1><<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  else ring_store_k<2><<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
