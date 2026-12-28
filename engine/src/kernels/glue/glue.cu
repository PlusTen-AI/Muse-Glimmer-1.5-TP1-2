// glue.cu — kernels/glue/glue.h (math and rounding points there). The row kernels are Ergo's boundary form (glue.cu:
// one CTA a row, a fixed per-thread column set, the warp sums in warp order) at H 6656 = 416 threads × 16 columns; the
// NVFP4 row gather is Qwen's PLE lookup (hc.cu k_ple_lookup: one rounding of e2m1 times the block factor) with
// muse-inference's factor e4m3 / gs on the checkpoint's embedding layout; the soft cap is Inkling's (glue.cu k_softcap)
// on muse's bf16 head value.
#include "kernels/glue/glue.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/log.h"
#include "kernels/expert/fmt_fitq.cuh"      // rot128f / quant8: the FITQ A8 operand's (P4739, quant_k's functions)
#include "kernels/expert/fmt_nvfp4_a4.cuh"  // block_scale(_div) / e2m1x2: gemm_act_quant_nv4's (P4733)
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/linear/linear_mx8.cuh"  // mx8::ceil_log2 / pow2neg / e4m3x4: mx8pf_act's (P4735)
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {

namespace {

constexpr int H = kGlueH;
constexpr int NT = 416, NWARP = NT / 32, HALF = H / 2;  // threads a row, warps, the second column half's start
static_assert(H == 2 * 8 * NT && NT % 32 == 0, "416 threads × 16 columns");
static_assert(H % 16 == 0 && H / 16 == NT, "one NVFP4 block (16 columns) a thread in the gather");

// a thread's 16 columns c = 3328·p + 8·t + j → v[8p + j] (fp32 of bf16)
__device__ __forceinline__ void load16(const bf16* row, int t, float v[16]) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint4 u = *reinterpret_cast<const uint4*>(row + HALF * p + 8 * t);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) v[8 * p + 2 * k] = gk::bf16_lo(w[k]), v[8 * p + 2 * k + 1] = gk::bf16_hi(w[k]);
  }
}
__device__ __forceinline__ void store16(bf16* row, int t, const float v[16]) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uint4 u;
    u.x = gk::pack_bf16x2(v[8 * p], v[8 * p + 1]), u.y = gk::pack_bf16x2(v[8 * p + 2], v[8 * p + 3]);
    u.z = gk::pack_bf16x2(v[8 * p + 4], v[8 * p + 5]), u.w = gk::pack_bf16x2(v[8 * p + 6], v[8 * p + 7]);
    *reinterpret_cast<uint4*>(row + HALF * p + 8 * t) = u;
  }
}
__device__ __forceinline__ void loadw(const float* w, int t, float v[16]) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float4 a = *reinterpret_cast<const float4*>(w + HALF * p + 8 * t);
    const float4 b = *reinterpret_cast<const float4*>(w + HALF * p + 8 * t + 4);
    v[8 * p] = a.x, v[8 * p + 1] = a.y, v[8 * p + 2] = a.z, v[8 * p + 3] = a.w;
    v[8 * p + 4] = b.x, v[8 * p + 5] = b.y, v[8 * p + 6] = b.z, v[8 * p + 7] = b.w;
  }
}
// r = rsqrt_rn(fl(Σ v² ⊘ 6656) + eps) of the row (every thread gets the same value); red [NWARP] shared, reused
__device__ __forceinline__ float row_rstd(const float v[16], float eps, float* red) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
  ss = gk::warp_sum(ss);
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NWARP; ++w) tot = __fadd_rn(tot, red[w]);
  __syncthreads();  // red is reused by the row's next sum
  return __frsqrt_rn(__fadd_rn(__fdiv_rn(tot, float(H)), eps));
}
// d = Σ_c a_c · v_c of the row in row_rstd's order (thread fmaf over its 16 columns from 0, the xor tree, the warps
// in order; every thread gets the same value) — the ablit edit's vᵀa
__device__ __forceinline__ float row_dot(const float a[16], const float v[16], float* red) {
  float d = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) d = fmaf(a[i], v[i], d);
  d = gk::warp_sum(d);
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) red[warp] = d;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NWARP; ++w) tot = __fadd_rn(tot, red[w]);
  __syncthreads();  // red is reused by the row's next sum
  return tot;
}
// the ablit edit on the row's a (thread t's 16 columns): a ← a − s·v·(vᵀa): k = fl(s · d), a_c = fma(−k, v_c, a_c) — one
// function for bnd_k and bndq_k (the same arithmetic)
__device__ __forceinline__ void ab_edit(float av[16], const float* ab_v, float ab_s, int t, float* red) {
  float vv[16];
  loadw(ab_v, t, vv);
  const float k = __fmul_rn(ab_s, row_dot(av, vv, red));
#pragma unroll
  for (int i = 0; i < 16; ++i) av[i] = __fmaf_rn(-k, vv[i], av[i]);
}
// x = bf16(v · r · w) (the products in fp32, one rounding)
__device__ __forceinline__ void norm_out(const float v[16], float r, const float* w, int t, bf16* x) {
  float wv[16], y[16];
  loadw(w, t, wv);
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = __fmul_rn(__fmul_rn(v[i], r), wv[i]);
  store16(x, t, y);
}

// AB: the ablit edit (glue.h) on a before the post norm; without it the boundary as it always was
template <bool PDL, bool AB>
__global__ void __launch_bounds__(NT) bnd_k(const bf16* a, long lda, const float* w_post, bf16* h, long ldh,
                                            const float* w_next, bf16* x, long ldx, bf16* tap, long ldt,
                                            const float* ab_v, float ab_s) {
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  const int m = blockIdx.x, t = threadIdx.x;
  float av[16], hv[16], wp[16];
  load16(a + m * lda, t, av);
  if constexpr (AB) ab_edit(av, ab_v, ab_s, t, red);
  const float ra = row_rstd(av, kGluePostEps, red);
  loadw(w_post, t, wp);
  load16(h + m * ldh, t, hv);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float z = gk::bf16r(__fmul_rn(__fmul_rn(av[i], ra), wp[i]));  // the post norm, rounded (bf16 branch)
    hv[i] = gk::bf16r(__fadd_rn(hv[i], z));                              // the residual add, rounded (bf16 stream)
  }
  store16(h + m * ldh, t, hv);
  if (tap) store16(tap + m * ldt, t, hv);
  const float rh = row_rstd(hv, kGlueEps, red);
  norm_out(hv, rh, w_next, t, x + m * ldx);
}

// P4739 (the FITQ form): bnd_k's arithmetic, then x — as bnd_k stores it, bf16 — as the next FITQ linears' A8 operand
// (common fitq_dense.h FitqOp8) instead of x: the row in shared memory, a warp a 128-block (blocks warp, warp + 13, …)
// through fmt_fitq.cuh rot128f / quant8 (common quant_k's functions on the same bf16 values and σ_in: the same a and s
// bits), S by 32 chains j (lane j: fmaf over the blocks j, j + 32, … from +0) and the xor butterfly 1 … 16 (quant_k's
// order). The packed row at q + m · ldq: [a 6656 int8][s 52 fp32][S fp32]. AB: bnd_k's ablit edit first.
template <bool PDL, bool AB>
__global__ void __launch_bounds__(NT) bnda_k(const bf16* a, long lda, const float* w_post, bf16* h, long ldh,
                                             const float* w_next, bf16* tap, long ldt, const half* sin, uint8_t* q,
                                             long ldq, const float* ab_v, float ab_s) {
  constexpr int NKB = H / 128;
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  __shared__ __align__(16) bf16 xs[H];
  __shared__ float sb[NKB];
  __shared__ int sab[NKB];
  const int m = blockIdx.x, t = threadIdx.x;
  float av[16], hv[16], wp[16];
  load16(a + m * lda, t, av);
  if constexpr (AB) ab_edit(av, ab_v, ab_s, t, red);
  const float ra = row_rstd(av, kGluePostEps, red);
  loadw(w_post, t, wp);
  load16(h + m * ldh, t, hv);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float z = gk::bf16r(__fmul_rn(__fmul_rn(av[i], ra), wp[i]));  // (bnd_k's)
    hv[i] = gk::bf16r(__fadd_rn(hv[i], z));
  }
  store16(h + m * ldh, t, hv);
  if (tap) store16(tap + m * ldt, t, hv);
  const float rh = row_rstd(hv, kGlueEps, red);
  norm_out(hv, rh, w_next, t, xs);  // (bnd_k's x, into shared memory)
  __syncthreads();
  const int warp = t >> 5, lane = t & 31;
  uint8_t* qr = q + m * ldq;
  for (int kb = warp; kb < NKB; kb += NWARP) {
    float v[4];
    fitq::rot128f(xs, sin, kb * 128, lane, v);
    float sc;
    int sa;
    const uint32_t b = fitq::quant8(v, sc, sa);
    *reinterpret_cast<uint32_t*>(qr + kb * 128 + 4 * lane) = b;
    if (lane == 0) sb[kb] = sc, sab[kb] = sa, reinterpret_cast<float*>(qr + H)[kb] = sc;
  }
  __syncthreads();
  if (warp == 0) {
    float ch = 0.f;
    for (int kb = lane; kb < NKB; kb += 32) ch = __fmaf_rn(sb[kb], float(sab[kb]), ch);
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) ch = __fadd_rn(ch, __shfl_xor_sync(~0u, ch, d));
    if (lane == 0) reinterpret_cast<float*>(qr + H)[NKB] = ch;
  }
}

// P4733: bnd_k's arithmetic, then x (as stored: bf16) to NVFP4 — thread t's 8 columns of half p (c = 3328·p + 8·t + j)
// are k 0…7 (t even) or 8…15 (t odd) of the 16-column block 208·p + t/2: the pair's amax by one shuffle (fmaxf: exact,
// any order), each thread its 4 code bytes (gemm_nv4.cuh q16's q0 / q1), the even one the scale byte. AB: bnd_k's ablit
// edit first (ab_edit, the same function). div: the weight's GemmLin::os_div (q16's: block_scale_div, +0 codes where
// the scale is 0)
template <bool PDL, bool AB>
__global__ void __launch_bounds__(NT) bndq_k(const bf16* a, long lda, const float* w_post, bf16* h, long ldh,
                                             const float* w_next, bf16* x, long ldx, float gs, float rgs, int div,
                                             uint8_t* q, long ldq, uint8_t* qs, long ldqs, const float* ab_v,
                                             float ab_s) {
  namespace F4 = expert::nvfp4a4;
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  const int m = blockIdx.x, t = threadIdx.x;
  float av[16], hv[16], wp[16];
  load16(a + m * lda, t, av);
  if constexpr (AB) ab_edit(av, ab_v, ab_s, t, red);
  const float ra = row_rstd(av, kGluePostEps, red);
  loadw(w_post, t, wp);
  load16(h + m * ldh, t, hv);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float z = gk::bf16r(__fmul_rn(__fmul_rn(av[i], ra), wp[i]));  // (bnd_k's)
    hv[i] = gk::bf16r(__fadd_rn(hv[i], z));
  }
  store16(h + m * ldh, t, hv);
  const float rh = row_rstd(hv, kGlueEps, red);
  float wv[16], y[16];
  loadw(w_next, t, wv);
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = gk::bf16r(__fmul_rn(__fmul_rn(hv[i], rh), wv[i]));  // x as norm_out stores it
  if (x) store16(x + m * ldx, t, y);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(y[8 * p + j]));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
    float os;
    const uint32_t sb = div ? F4::block_scale_div(am, gs, os) : F4::block_scale(am, gs, rgs, os);
    uint32_t c = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) c |= F4::e2m1x2(y[8 * p + 2 * j], y[8 * p + 2 * j + 1], os) << (8 * j);
    if (div && sb == 0) c = 0;
    const int blk = (HALF / 16) * p + (t >> 1);
    *reinterpret_cast<uint32_t*>(q + m * ldq + 8 * blk + 4 * (t & 1)) = c;
    if (!(t & 1)) qs[m * ldqs + blk] = uint8_t(sb);
  }
}

// P4735: bnd_k's arithmetic, then x (as stored: bf16) to the next q ‖ k ‖ v ‖ gate's MXFP8 activation — mx8pf_act's
// bytes (linear_mx8.cuh mx8::xload / xput): thread t's 8 columns of half p (c = 3328·p + 8·t + j) are k 8·(t & 3) … +7 of
// the 32-column block 104·p + t / 4; the block's amax over its 4 threads by two shuffles (fmaxf: exact in any order, a
// NaN counts 0 as in xload), e = ceil_log2(fl(amax / 448)), each thread its 8 bytes e4m3(x · 2^-e) as word t & 3 of the
// block (k 6, 4, 2, 0, 7, 5, 3, 1 of its 8: xput's slot order), the first one the ue8m0 byte. AB: bnd_k's ablit edit
template <bool PDL, bool AB>
__global__ void __launch_bounds__(NT) bndm_k(const bf16* a, long lda, const float* w_post, bf16* h, long ldh,
                                             const float* w_next, bf16* tap, long ldt, uint8_t* q, long ldq,
                                             uint8_t* qs, long ldqs, const float* ab_v, float ab_s) {
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  const int m = blockIdx.x, t = threadIdx.x;
  float av[16], hv[16], wp[16];
  load16(a + m * lda, t, av);
  if constexpr (AB) ab_edit(av, ab_v, ab_s, t, red);
  const float ra = row_rstd(av, kGluePostEps, red);
  loadw(w_post, t, wp);
  load16(h + m * ldh, t, hv);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float z = gk::bf16r(__fmul_rn(__fmul_rn(av[i], ra), wp[i]));  // (bnd_k's)
    hv[i] = gk::bf16r(__fadd_rn(hv[i], z));
  }
  store16(h + m * ldh, t, hv);
  if (tap) store16(tap + m * ldt, t, hv);
  const float rh = row_rstd(hv, kGlueEps, red);
  float wv[16], y[16];
  loadw(w_next, t, wv);
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = gk::bf16r(__fmul_rn(__fmul_rn(hv[i], rh), wv[i]));  // x as norm_out stores it
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float* v = y + 8 * p;
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
    const int e = mx8::ceil_log2(__fdiv_rn(am, 448.f));
    const float mm = mx8::pow2neg(e);
    uint2 o;
    o.x = mx8::e4m3x4(__fmul_rn(v[6], mm), __fmul_rn(v[4], mm), __fmul_rn(v[2], mm), __fmul_rn(v[0], mm));
    o.y = mx8::e4m3x4(__fmul_rn(v[7], mm), __fmul_rn(v[5], mm), __fmul_rn(v[3], mm), __fmul_rn(v[1], mm));
    const int blk = (HALF / 32) * p + (t >> 2);
    *reinterpret_cast<uint2*>(q + m * ldq + 32 * blk + 8 * (t & 3)) = o;
    if (!(t & 3)) qs[m * ldqs + blk] = uint8_t(e + 127);
  }
}

template <bool PDL>
__global__ void __launch_bounds__(NT) norm_k(const bf16* hin, long ldh, const float* w, bf16* x, long ldx) {
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  const int m = blockIdx.x, t = threadIdx.x;
  float hv[16];
  load16(hin + m * ldh, t, hv);
  const float r = row_rstd(hv, kGlueEps, red);
  norm_out(hv, r, w, t, x + m * ldx);
}

template <bool PDL>
__global__ void __launch_bounds__(NT) embed_out_k(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv,
                                                  bf16* h, long ldh, const float* w_in, bf16* x, long ldx) {
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  const int m = blockIdx.x, t = threadIdx.x;
  const int vr = vrow ? vrow[m] : -1;  // uniform in the CTA
  float hv[16];
  if (vr >= 0) {
    load16(vis + (long)vr * ldv, t, hv);  // a media row: the tower's row as is
  } else {
    load16(e + m * lde, t, hv);
    const float r = row_rstd(hv, kGlueEps, red);  // embed_norm (weightless)
#pragma unroll
    for (int i = 0; i < 16; ++i) hv[i] = gk::bf16r(__fmul_rn(hv[i], r));
  }
  store16(h + m * ldh, t, hv);
  const float r = row_rstd(hv, kGlueEps, red);
  norm_out(hv, r, w_in, t, x + m * ldx);
}

// P4797: embed_out_k's h, then x (norm_out's bf16, in shared memory) to layer 0's q ‖ k ‖ v ‖ gate A8 operand row —
// bnda_k's tail as it is (rot128f / quant8 a 128-block a warp, S by 32 chains over the blocks and the xor butterfly)
template <bool PDL>
__global__ void __launch_bounds__(NT) embed_a8_k(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv,
                                                 bf16* h, long ldh, const float* w_in, const half* sin, uint8_t* q,
                                                 long ldq) {
  constexpr int NKB = H / 128;
  if constexpr (PDL) p380::enter();
  __shared__ float red[NWARP];
  __shared__ __align__(16) bf16 xs[H];
  __shared__ float sb[NKB];
  __shared__ int sab[NKB];
  const int m = blockIdx.x, t = threadIdx.x;
  const int vr = vrow ? vrow[m] : -1;  // uniform in the CTA
  float hv[16];
  if (vr >= 0) {
    load16(vis + (long)vr * ldv, t, hv);  // a media row: the tower's row as is
  } else {
    load16(e + m * lde, t, hv);
    const float r = row_rstd(hv, kGlueEps, red);  // embed_norm (weightless)
#pragma unroll
    for (int i = 0; i < 16; ++i) hv[i] = gk::bf16r(__fmul_rn(hv[i], r));
  }
  store16(h + m * ldh, t, hv);
  const float r = row_rstd(hv, kGlueEps, red);
  norm_out(hv, r, w_in, t, xs);  // (embed_out_k's x, into shared memory)
  __syncthreads();
  const int warp = t >> 5, lane = t & 31;
  uint8_t* qr = q + m * ldq;
  for (int kb = warp; kb < NKB; kb += NWARP) {
    float v[4];
    fitq::rot128f(xs, sin, kb * 128, lane, v);
    float sc;
    int sa;
    const uint32_t b = fitq::quant8(v, sc, sa);
    *reinterpret_cast<uint32_t*>(qr + kb * 128 + 4 * lane) = b;
    if (lane == 0) sb[kb] = sc, sab[kb] = sa, reinterpret_cast<float*>(qr + H)[kb] = sc;
  }
  __syncthreads();
  if (warp == 0) {
    float ch = 0.f;
    for (int kb = lane; kb < NKB; kb += 32) ch = __fmaf_rn(sb[kb], float(sab[kb]), ch);
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) ch = __fadd_rn(ch, __shfl_xor_sync(~0u, ch, d));
    if (lane == 0) reinterpret_cast<float*>(qr + H)[NKB] = ch;
  }
}

// one CTA a row, thread t = the 16-column block t: 8 code bytes, 1 scale byte
template <bool PDL>
__global__ void __launch_bounds__(NT) gather_k(const int* tok, EmbW w, bf16* e, long lde) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, t = threadIdx.x, rr = tok[m] - w.v0;
  uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
  if (rr >= 0 && rr < w.nv) {
    const uint2 c = *reinterpret_cast<const uint2*>(w.codes + (long)rr * (H / 2) + 8 * t);
    const float sc = __fdiv_rn(e4m3_to_float(w.scales[(long)rr * (H / 16) + t]), *w.g);  // c = fl(e4m3 / gs)
    const uint32_t cw[2] = {c.x, c.y};
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};  // e2m1 magnitudes (code bits 0–2; bit 3 the sign)
    float f[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t q = (cw[k >> 3] >> (4 * (k & 7))) & 15u;  // byte k/2, low nibble = the even column
      const float v = (q & 8u) ? -mag[q & 7u] : mag[q & 7u];
      f[k] = __fmul_rn(v, sc);
    }
    o0 = make_uint4(gk::pack_bf16x2(f[0], f[1]), gk::pack_bf16x2(f[2], f[3]), gk::pack_bf16x2(f[4], f[5]),
                    gk::pack_bf16x2(f[6], f[7]));
    o1 = make_uint4(gk::pack_bf16x2(f[8], f[9]), gk::pack_bf16x2(f[10], f[11]), gk::pack_bf16x2(f[12], f[13]),
                    gk::pack_bf16x2(f[14], f[15]));
  }
  uint4* dst = reinterpret_cast<uint4*>(e + m * lde + 16 * t);
  dst[0] = o0, dst[1] = o1;
}

// the FITQ form's int8row gather (glue.h embed_gather8): thread t its 16 columns 16t … 16t + 15 (as gather_k)
template <bool PDL>
__global__ void __launch_bounds__(NT) gather8_k(const int* tok, EmbW8 w, bf16* e, long lde) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, t = threadIdx.x, rr = tok[m] - w.v0;
  uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
  if (rr >= 0 && rr < w.nv) {
    const uint4 c = *reinterpret_cast<const uint4*>(w.q + (long)rr * H + 16 * t);
    const float sc = __half2float(static_cast<const __half*>(w.scales)[rr]);
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
    float f[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) f[k] = __fmul_rn(sc, float(int((cw[k >> 2] >> (8 * (k & 3))) & 255u) - 128));
    o0 = make_uint4(gk::pack_bf16x2(f[0], f[1]), gk::pack_bf16x2(f[2], f[3]), gk::pack_bf16x2(f[4], f[5]),
                    gk::pack_bf16x2(f[6], f[7]));
    o1 = make_uint4(gk::pack_bf16x2(f[8], f[9]), gk::pack_bf16x2(f[10], f[11]), gk::pack_bf16x2(f[12], f[13]),
                    gk::pack_bf16x2(f[14], f[15]));
  }
  uint4* dst = reinterpret_cast<uint4*>(e + m * lde + 16 * t);
  dst[0] = o0, dst[1] = o1;
}

__global__ void normw_k(const bf16* w, int n, float add, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __fadd_rn(__bfloat162float(w[i]), add);
}

__global__ void softcap_k(float* z, long long total, int n, int col0, int vreal) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int j = int(i % n);
    z[i] = col0 + j >= vreal
               ? -INFINITY
               : __fmul_rn(tanhf(__fdiv_rn(__fmul_rn(gk::bf16r(z[i]), kGlueLogitMult), kGlueLogitCap)), kGlueLogitCap);
  }
}

// a row kernel launch: decode-kind steps (M ≤ 64, P380 on) as programmatic dependents
template <typename... P, typename... A>
void row_launch(void (*kp)(P...), void (*kn)(P...), int M, bool dec, cudaStream_t s, A... args) {
  if (dec && p380::on(M)) p380::launch(kp, dim3(M), dim3(NT), 0, s, args...);
  else kn<<<M, NT, 0, s>>>(static_cast<P>(args)...);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void norm_weight(const bf16* w, int n, bool offset, float* out, cudaStream_t s) {
  if (n <= 0) return;
  normw_k<<<(n + 255) / 256, 256, 0, s>>>(w, n, offset ? 1.f : 0.f, out);
  CUDA_CHECK(cudaGetLastError());
}

void embed_gather(const int* tok, int M, const EmbW& w, bf16* e, long lde, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (lde % 8) qlog::fail("glue", "embed_gather: lde %ld not a multiple of 8", lde);
  row_launch(gather_k<true>, gather_k<false>, M, dec, s, tok, w, e, lde);
}

__global__ void swiglu_f32_k(const float* __restrict__ g, const float* __restrict__ u, size_t n, bf16* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const float x = g[i];
    o[i] = __float2bfloat16_rn(__fmul_rn(__fdiv_rn(x, __fadd_rn(1.0f, expf(-x))), u[i]));
  }
}

void swiglu_f32(const float* g, const float* u, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  const size_t blocks = std::min<size_t>((n + 255) / 256, 65535);
  swiglu_f32_k<<<unsigned(blocks), 256, 0, s>>>(g, u, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void embed_gather8(const int* tok, int M, const EmbW8& w, bf16* e, long lde, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (lde % 8) qlog::fail("glue", "embed_gather8: lde %ld not a multiple of 8", lde);
  row_launch(gather8_k<true>, gather8_k<false>, M, dec, s, tok, w, e, lde);
}

void embed_out(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv, bf16* h, long ldh,
               const float* w_in, bf16* x, long ldx, int M, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  row_launch(embed_out_k<true>, embed_out_k<false>, M, dec, s, e, lde, vrow, vis, ldv, h, ldh, w_in, x, ldx);
}

void post_add_norm(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* x,
                   long ldx, bf16* tap, long ldt, int M, bool dec, cudaStream_t s, const float* ab_v, float ab_s) {
  if (M <= 0) return;
  if (ab_v)
    row_launch(bnd_k<true, true>, bnd_k<false, true>, M, dec, s, a, lda, w_post, h, ldh, w_next, x, ldx, tap, ldt, ab_v,
               ab_s);
  else
    row_launch(bnd_k<true, false>, bnd_k<false, false>, M, dec, s, a, lda, w_post, h, ldh, w_next, x, ldx, tap, ldt,
               ab_v, ab_s);
}

void post_add_norm_q(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* x,
                     long ldx, float gs, float rgs, int div, uint8_t* q, long ldq, uint8_t* qs, long ldqs, int M,
                     bool dec, cudaStream_t s, const float* ab_v, float ab_s) {
  if (M <= 0) return;
  if (ldq % 4 || ldq < H / 2 || ldqs < H / 16) qlog::fail("glue", "post_add_norm_q: ldq %ld, ldqs %ld", ldq, ldqs);
  if (ab_v)
    row_launch(bndq_k<true, true>, bndq_k<false, true>, M, dec, s, a, lda, w_post, h, ldh, w_next, x, ldx, gs, rgs, div,
               q, ldq, qs, ldqs, ab_v, ab_s);
  else
    row_launch(bndq_k<true, false>, bndq_k<false, false>, M, dec, s, a, lda, w_post, h, ldh, w_next, x, ldx, gs, rgs,
               div, q, ldq, qs, ldqs, ab_v, ab_s);
}

void post_add_norm_mx8(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* tap,
                       long ldt, uint8_t* q, long ldq, uint8_t* qs, long ldqs, int M, bool dec, cudaStream_t s,
                       const float* ab_v, float ab_s) {
  if (M <= 0) return;
  if (ldq % 8 || ldq < H || ldqs < H / 32 || reinterpret_cast<uintptr_t>(q) % 8)
    qlog::fail("glue", "post_add_norm_mx8: ldq %ld, ldqs %ld", ldq, ldqs);
  if (ab_v)
    row_launch(bndm_k<true, true>, bndm_k<false, true>, M, dec, s, a, lda, w_post, h, ldh, w_next, tap, ldt, q, ldq, qs,
               ldqs, ab_v, ab_s);
  else
    row_launch(bndm_k<true, false>, bndm_k<false, false>, M, dec, s, a, lda, w_post, h, ldh, w_next, tap, ldt, q, ldq,
               qs, ldqs, ab_v, ab_s);
}

void post_add_norm_a8(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* tap,
                      long ldt, const void* sin, uint8_t* q, long ldq, int M, bool dec, cudaStream_t s,
                      const float* ab_v, float ab_s) {
  if (M <= 0) return;
  if (ldq % 16 || ldq < H + 4 * (H / 128) + 4 || reinterpret_cast<uintptr_t>(q) % 16 || !sin)
    qlog::fail("glue", "post_add_norm_a8: ldq %ld", ldq);
  const half* sn = static_cast<const half*>(sin);
  if (ab_v)
    row_launch(bnda_k<true, true>, bnda_k<false, true>, M, dec, s, a, lda, w_post, h, ldh, w_next, tap, ldt, sn, q, ldq,
               ab_v, ab_s);
  else
    row_launch(bnda_k<true, false>, bnda_k<false, false>, M, dec, s, a, lda, w_post, h, ldh, w_next, tap, ldt, sn, q,
               ldq, ab_v, ab_s);
}

void embed_out_a8(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv, bf16* h, long ldh,
                  const float* w_in, const void* sin, uint8_t* q, long ldq, int M, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 16 || ldq < H + 4 * (H / 128) + 4 || reinterpret_cast<uintptr_t>(q) % 16 || !sin)
    qlog::fail("glue", "embed_out_a8: ldq %ld", ldq);
  row_launch(embed_a8_k<true>, embed_a8_k<false>, M, dec, s, e, lde, vrow, vis, ldv, h, ldh, w_in,
             static_cast<const half*>(sin), q, ldq);
}

void rms_norm(const bf16* h, long ldh, const float* w, bf16* x, long ldx, int M, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  row_launch(norm_k<true>, norm_k<false>, M, dec, s, h, ldh, w, x, ldx);
}

void logit_softcap(float* z, int R, int n, int col0, int vreal, cudaStream_t s) {
  const long long total = (long long)R * n;
  if (total <= 0) return;
  const int blocks = int(std::min<long long>((total + 255) / 256, 4096));
  softcap_k<<<blocks, 256, 0, s>>>(z, total, n, col0, vreal);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
