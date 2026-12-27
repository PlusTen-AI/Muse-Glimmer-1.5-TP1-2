// tower.cu — Muse Glimmer 1.5's vision-tower ops (tower.h has the math and the contracts).
//
// Day-1 checklist (docs/ladder.md):
//   Family: vision tower (ViT 50 blocks + shuffle + adapter + projection)  Formats: W4A16 NVFP4 (mlp.fc1), bf16 (patch
//   embedding, adapter, projection) here; MXFP8 W8A8 projections on kernels/gemm  Regimes: prefill only (one call a
//   group of images / video groups, between steps)
//   - One entry per op, M any; a row's bits never depend on M or the tile (one MMA chain over k a value).       ✓
//   - Floor: FLOPs at the MMA peaks, printed by engine/tests/test_vision.py beside the encode ms.               ✓
//   - Bits: deterministic, batch-invariant (rows alone == batched; a sequence's attention only its own rows).   ✓
//   - v1: GLM-5.3-Flash's vis_gemm unchanged in its main loop (128 × 128 tiles, 4 / 3-stage cp.async, the weight
//     fragments pre-packed per lane, the NVFP4 dequant in registers) with a GELU epilogue in place of SwiGLU; small ops
//     one warp a row. No PDL, no graph (an encode is a few hundred launches on one stream).
#include <cmath>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/expert/fmt_nvfp4.cuh"  // expert::nvfp4::hmul2
#include "kernels/gemm/gemm_act.cuh"     // gk::mxbc_scale / mxbc_q (ActMxBc: P2935 / P2936)
#include "kernels/vision/tower.h"

namespace PLUS_NS {
namespace vis {
namespace {

// ---- PTX helpers ----------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// d += a · b, m16n8k16 bf16, fp32 accumulate
__device__ __forceinline__ void mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// torch's erf GELU in fp32 (opmath): x · 0.5 · (1 + erf(x · M_SQRT1_2)), left to right, no contraction
__device__ __forceinline__ float gelu_erf(float x) {
  return __fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(x, 0.70710678118654752440f))));
}

// Two e2m1 codes (low nibble = lower k) → bf16x2 of value · 2^-126 (GLM vision.cu)
__device__ __forceinline__ uint32_t e2m1x2(uint32_t c) {
  return ((c & 0x7u) << 6) | ((c & 0x8u) << 12) | ((c & 0x70u) << 18) | ((c & 0x80u) << 24);
}
using expert::nvfp4::hmul2;

// ---- the GEMM (GLM vis_gemm) ----------------------------------------------------------------------------------------
constexpr int BM = 128, BN = 128, BK = 64, kThreads = 256;
constexpr int kXStage = BM * BK * 2;                     // 16 KB activations a stage
template <int FMT> struct WS;
template <> struct WS<kWNvfp4> { static constexpr int codes = 16 * 256, scales = 16 * 64, stages = 4; };
template <> struct WS<kWBf16> { static constexpr int codes = 16 * 1024, scales = 0, stages = 3; };
template <int FMT> constexpr int stage_bytes() { return kXStage + WS<FMT>::codes + WS<FMT>::scales; }
template <int FMT> constexpr int smem_bytes() { return WS<FMT>::stages * stage_bytes<FMT>(); }

struct GArgs {
  const bf16* x;
  long ldx;
  int M, N, K;
  const uint8_t* w;
  const uint8_t* s;
  const float* alpha;
  const float* bias;
  bf16* y;
  long ldy;
  uint8_t* q;   // kVGeluQ: e4m3 [M][ldq], qs UE8M0 [M][ldq / 32]
  uint8_t* qs;
  long ldq;
};

template <int FMT>
__device__ __forceinline__ void g_load(const GArgs& a, uint8_t* st, int m0, int n0, int kb, int tid) {
  uint8_t* xs = st;
  const int KB = a.K / BK;
#pragma unroll
  for (int i = 0; i < 4; i++) {  // activations: 128 rows × 8 chunks of 16 B, chunk swizzled by row & 7
    const int c = tid + i * kThreads, r = c >> 3, ch = c & 7, m = m0 + r;
    const bool ok = m < a.M;
    const bf16* src = a.x + (ok ? size_t(m) * a.ldx + size_t(kb) * BK + ch * 8 : 0);
    cp16(xs + r * 128 + ((ch ^ (r & 7)) << 4), src, ok);
  }
  uint8_t* ws = st + kXStage;
  const int T0 = n0 / 8;
  if constexpr (FMT == kWNvfp4) {
    {  // codes: 16 tiles × 256 B
      const int tl = tid >> 4, part = tid & 15;
      cp16(ws + tl * 256 + part * 16, a.w + (size_t(T0 + tl) * KB + kb) * 256 + part * 16, true);
    }
    if (tid < 64) {  // scales: 16 tiles × 64 B
      const int tl = tid >> 2, part = tid & 3;
      cp16(ws + WS<kWNvfp4>::codes + tl * 64 + part * 16, a.s + (size_t(T0 + tl) * KB + kb) * 64 + part * 16, true);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; i++) {  // 16 tiles × 1024 B
      const int c = tid + i * kThreads, tl = c >> 6, part = c & 63;
      cp16(ws + tl * 1024 + part * 16, a.w + (size_t(T0 + tl) * KB + kb) * 1024 + part * 16, true);
    }
  }
}

template <int FMT, int EPI>
__global__ void __launch_bounds__(kThreads, 1) k_gemm(GArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp & 1, wn = warp >> 1;  // 2 × 64 tokens, 4 × 32 features
  const int g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int KB = a.K / BK;
  constexpr int S = WS<FMT>::stages, SB = stage_bytes<FMT>();
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
  for (int p = 0; p < S - 1; p++) {
    if (p < KB) g_load<FMT>(a, sm + p * SB, m0, n0, p, tid);
    cp_commit();
  }
  for (int kb = 0; kb < KB; kb++) {
    cp_wait<S - 2>();
    __syncthreads();
    {
      const int nk = kb + S - 1;
      if (nk < KB) g_load<FMT>(a, sm + (nk % S) * SB, m0, n0, nk, tid);
      cp_commit();
    }
    const uint8_t* xs = sm + (kb % S) * SB;
    const uint8_t* ws = xs + kXStage;
    uint2 cw[4], sw[4];
    if constexpr (FMT == kWNvfp4) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int tl = wn * 4 + j;
        cw[j] = *reinterpret_cast<const uint2*>(ws + tl * 256 + lane * 8);
        sw[j] = *reinterpret_cast<const uint2*>(ws + WS<kWNvfp4>::codes + tl * 64 + g * 8);
      }
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint32_t af[4][4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = wm * 64 + i * 16 + (lane & 15), ch = s * 2 + (lane >> 4);
        ldsm4(af[i], xs + r * 128 + ((ch ^ (r & 7)) << 4));
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t b0, b1;
        if constexpr (FMT == kWNvfp4) {
          const uint32_t word = s < 2 ? cw[j].x : cw[j].y;
          const uint32_t two = (word >> ((s & 1) * 16)) & 0xffffu;  // bytes 2s, 2s + 1
          const uint32_t sc16 = ((s < 2 ? sw[j].x : sw[j].y) >> ((s & 1) * 16)) & 0xffffu;
          const uint32_t sc = sc16 | (sc16 << 16);
          b0 = hmul2(e2m1x2(two & 0xffu), sc);
          b1 = hmul2(e2m1x2(two >> 8), sc);
        } else {
          const uint2 v = *reinterpret_cast<const uint2*>(ws + (wn * 4 + j) * 1024 + s * 256 + lane * 8);
          b0 = v.x, b1 = v.y;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) mma(acc[i][j], af[i], b0, b1);
      }
    }
  }
  cp_wait<0>();
  // epilogue: v = acc · α + b per feature, then bf16 (GELU: of the bf16 value)
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int f = n0 + wn * 32 + j * 8 + 2 * t;
    const float al0 = a.alpha[f], al1 = a.alpha[f + 1], bi0 = a.bias[f], bi1 = a.bias[f + 1];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      acc[i][j][0] = fmaf(acc[i][j][0], al0, bi0), acc[i][j][1] = fmaf(acc[i][j][1], al1, bi1);
      acc[i][j][2] = fmaf(acc[i][j][2], al0, bi0), acc[i][j][3] = fmaf(acc[i][j][3], al1, bi1);
    }
  }
  if constexpr (EPI == kVGeluQ) {  // P2935: y = bf16(GELU(bf16(v))) as gemm_act_quant (ActMxBc) would quantize it
    // a warp's 32 features [n0 + 32wn, +32) = one 32-group a row: lane (g, t) holds 8 of them (tiles j, columns 2t,
    // 2t + 1), the quad t = 0 … 3 all 32 — amax over the quad, then each lane gathers tile j = t's 8 bytes (16-bit
    // pairs from the quad) for one 8-byte store
    const int f0 = n0 + wn * 32;
    const long qrow = a.ldq >> 5;
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = m0 + wm * 64 + i * 16 + g + h * 8;
        float hv[8], mx = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          hv[2 * j] = bf16r(gelu_erf(bf16r(acc[i][j][2 * h])));
          hv[2 * j + 1] = bf16r(gelu_erf(bf16r(acc[i][j][2 * h + 1])));
          mx = fmaxf(mx, fmaxf(fabsf(hv[2 * j]), fabsf(hv[2 * j + 1])));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint32_t e = gk::mxbc_scale(mx);
        uint32_t pr[4];
#pragma unroll
        for (int j = 0; j < 4; j++) pr[j] = gk::mxbc_q(hv[2 * j], e) | gk::mxbc_q(hv[2 * j + 1], e) << 8;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) {  // round r: lane t sends tile (t + r) & 3, receives tile t from lane (t − r) & 3
          const int js = (t + r) & 3, st = (t - r) & 3;
          const uint32_t send = js == 0 ? pr[0] : js == 1 ? pr[1] : js == 2 ? pr[2] : pr[3];
          const uint32_t got = __shfl_sync(0xffffffffu, send, (lane & ~3) | st);  // columns 8t + 2st, + 1
          if (st < 2) w0 |= got << (16 * st);
          else w1 |= got << (16 * (st - 2));
        }
        if (m < a.M) {
          *reinterpret_cast<uint2*>(a.q + size_t(m) * a.ldq + f0 + 8 * t) = make_uint2(w0, w1);
          if (t == 0) a.qs[size_t(m) * qrow + (f0 >> 5)] = uint8_t(e);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int m = m0 + wm * 64 + i * 16 + g + h * 8;
      if (m >= a.M) continue;
      bf16* yr = a.y + size_t(m) * a.ldy;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int f = n0 + wn * 32 + j * 8 + 2 * t;
        float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if constexpr (EPI == kVGelu) v0 = gelu_erf(bf16r(v0)), v1 = gelu_erf(bf16r(v1));
        *reinterpret_cast<uint32_t*>(yr + f) = pack_bf2(v0, v1);
      }
    }
  }
}

// ---- P2937 vis_fc1_w4: the NVFP4 GEMM in kernels/linear P004's schedule ---------------------------------------------
// The same chains on the same operands as k_gemm (activation rows the MMA's A side by ldmatrix, the weights' e2m1 ·
// e4m3 operands the B side, k16 steps ascending into one fp32 accumulator from 0, the epilogue's fma(acc, α, b) and
// rounding) — scheduled as P004 (common kernels/linear/p004_gemm_tune.cuh; its own arithmetic, swap-AB with permuted k
// slots, is not this one's): a CTA of 4 warps, each 32 features (4 n8 tiles) × all 128 rows (8 m16 tiles), so every
// weight tile is dequantized by one warp only (k_gemm: by 2); stages of one k32 block (activation rows 64 B swizzled
// by (row / 2) mod 4, the lane's 4 code bytes and the group's scale pair of that half of the packed 64-k block), 4
// stages in flight, 42 KB: 2 CTAs an SM — one CTA's barriers, fill and epilogue under the other's MMAs; P004's register
// software pipeline (below). (glim-u6 run 6: a persistent form — 2 CTAs an SM over the tiles, the next tile's stages
// before the epilogue, an SM's second CTA half a tile late — measured slower at fc1's 4096 rows, GELU-Q 1.596 → 1.757
// ms with or without the delay: not kept.)
constexpr int W4_BK = 32, W4_ST = 4, W4_NTH = 128;
constexpr int W4_X = BM * W4_BK * 2, W4_C = 16 * 32 * 4, W4_S = 16 * 8 * 4;  // 8 KB rows, 2 KB codes, 512 B scales
constexpr int W4_STAGE = W4_X + W4_C + W4_S, W4_SMEM = W4_ST * W4_STAGE;
static_assert(W4_SMEM == 43008 && W4_SMEM <= kSmemHalf, "2 CTAs an SM");

__device__ __forceinline__ void w4_load(const GArgs& a, uint8_t* st, int m0, int n0, int kb2, int tid) {
  const int KB = a.K / BK, kb = kb2 >> 1, hh = kb2 & 1, T0 = n0 / 8;
#pragma unroll
  for (int i = 0; i < 4; i++) {  // rows: 128 × 4 chunks of 16 B
    const int c = tid + i * W4_NTH, r = c >> 2, ch = c & 3, m = m0 + r;
    const bool ok = m < a.M;
    const bf16* src = a.x + (ok ? size_t(m) * a.ldx + size_t(kb2) * W4_BK + ch * 8 : 0);
    cp16(st + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4), src, ok);
  }
  uint8_t* cs = st + W4_X;
#pragma unroll
  for (int i = 0; i < 4; i++) {  // codes: 16 tiles × 32 lanes × 4 B (bytes 4hh … 4hh + 3 of the lane's 8)
    const int c = tid + i * W4_NTH, tl = c >> 5, l = c & 31;
    gk::cp4(cs + tl * 128 + l * 4, a.w + (size_t(T0 + tl) * KB + kb) * 256 + l * 8 + 4 * hh, true);
  }
  {  // scales: 16 tiles × 8 rows g × 4 B (steps 2hh, 2hh + 1)
    const int tl = tid >> 3, g = tid & 7;
    gk::cp4(st + W4_X + W4_C + tl * 32 + g * 4, a.s + (size_t(T0 + tl) * KB + kb) * 64 + g * 8 + 4 * hh, true);
  }
}

template <int EPI>
__global__ void __launch_bounds__(W4_NTH, 2) k_gemm4(GArgs a) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int KB2 = a.K / W4_BK;
  float acc[8][4][4];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
  // P004's register pipeline: block kb's operands are in registers before the barrier that frees its buffer (A0 / A1:
  // the 8 activation tiles of k16 steps 0 / 1 by ldmatrix, B0 / B1: the 4 weight tiles dequantized); after it the next
  // block's raw code / scale words are read, each A tile reloaded right after its last use, B dequantized between the
  // steps — the same operands in the same chains as k_gemm
  uint32_t A0[8][4], A1[8][4], B0[4][2], B1[4][2], RW[4], RS[4];
  auto lds_raw = [&](const uint8_t* st) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int tl = w * 4 + j;
      RW[j] = *reinterpret_cast<const uint32_t*>(st + W4_X + tl * 128 + lane * 4);
      RS[j] = *reinterpret_cast<const uint32_t*>(st + W4_X + W4_C + tl * 32 + g * 4);
    }
  };
  auto lds_a = [&](const uint8_t* st, int sl, int i, uint32_t (&A)[4]) {
    const int r = i * 16 + (lane & 15), ch = sl * 2 + (lane >> 4);
    ldsm4(A, st + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4));
  };
  auto deq = [&](int sl, uint32_t (&B)[4][2]) {  // the k16 step 2hh + sl of the packed 64-k block
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t two = (RW[j] >> (16 * sl)) & 0xffffu, sc16 = (RS[j] >> (16 * sl)) & 0xffffu;
      const uint32_t sc = sc16 | (sc16 << 16);
      B[j][0] = hmul2(e2m1x2(two & 0xffu), sc);
      B[j][1] = hmul2(e2m1x2(two >> 8), sc);
    }
  };
#pragma unroll
  for (int p = 0; p < W4_ST; p++) {  // all stages in flight
    if (p < KB2) w4_load(a, sm + p * W4_STAGE, m0, n0, p, tid);
    cp_commit();
  }
  cp_wait<W4_ST - 1>();
  __syncthreads();
  lds_raw(sm);
#pragma unroll
  for (int i = 0; i < 8; i++) lds_a(sm, 0, i, A0[i]), lds_a(sm, 1, i, A1[i]);
  deq(0, B0);
  deq(1, B1);
  int buf = 0;  // the stage buffer of block kb2
  for (int kb2 = 0; kb2 < KB2; kb2++) {
    cp_wait<W4_ST - 2>();  // block kb2 + 1 has landed
    __syncthreads();       // every warp holds block kb2's operands: its buffer is free for block kb2 + W4_ST
    if (kb2 + W4_ST < KB2) w4_load(a, sm + buf * W4_STAGE, m0, n0, kb2 + W4_ST, tid);
    cp_commit();
    buf = buf + 1 == W4_ST ? 0 : buf + 1;
    const uint8_t* nx = sm + buf * W4_STAGE;  // block kb2 + 1 (after the last block: stale, never used)
    lds_raw(nx);
#pragma unroll
    for (int i = 0; i < 8; i++) {  // k16 step 0
#pragma unroll
      for (int j = 0; j < 4; j++) mma(acc[i][j], A0[i], B0[j][0], B0[j][1]);
      lds_a(nx, 0, i, A0[i]);
    }
    deq(0, B0);
#pragma unroll
    for (int i = 0; i < 8; i++) {  // then step 1
#pragma unroll
      for (int j = 0; j < 4; j++) mma(acc[i][j], A1[i], B1[j][0], B1[j][1]);
      lds_a(nx, 1, i, A1[i]);
    }
    deq(1, B1);
  }
  cp_wait<0>();
  // epilogue: k_gemm's, with this warp's 32 features and all 128 rows
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int f = n0 + w * 32 + j * 8 + 2 * t;
    const float al0 = a.alpha[f], al1 = a.alpha[f + 1], bi0 = a.bias[f], bi1 = a.bias[f + 1];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      acc[i][j][0] = fmaf(acc[i][j][0], al0, bi0), acc[i][j][1] = fmaf(acc[i][j][1], al1, bi1);
      acc[i][j][2] = fmaf(acc[i][j][2], al0, bi0), acc[i][j][3] = fmaf(acc[i][j][3], al1, bi1);
    }
  }
  if constexpr (EPI == kVGeluQ) {
    const int f0 = n0 + w * 32;
    const long qrow = a.ldq >> 5;
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int m = m0 + i * 16 + g + h * 8;
        float hv[8], mx = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          hv[2 * j] = bf16r(gelu_erf(bf16r(acc[i][j][2 * h])));
          hv[2 * j + 1] = bf16r(gelu_erf(bf16r(acc[i][j][2 * h + 1])));
          mx = fmaxf(mx, fmaxf(fabsf(hv[2 * j]), fabsf(hv[2 * j + 1])));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint32_t e = gk::mxbc_scale(mx);
        uint32_t pr[4];
#pragma unroll
        for (int j = 0; j < 4; j++) pr[j] = gk::mxbc_q(hv[2 * j], e) | gk::mxbc_q(hv[2 * j + 1], e) << 8;
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int js = (t + r) & 3, st = (t - r) & 3;
          const uint32_t send = js == 0 ? pr[0] : js == 1 ? pr[1] : js == 2 ? pr[2] : pr[3];
          const uint32_t got = __shfl_sync(0xffffffffu, send, (lane & ~3) | st);
          if (st < 2) w0 |= got << (16 * st);
          else w1 |= got << (16 * (st - 2));
        }
        if (m < a.M) {
          *reinterpret_cast<uint2*>(a.q + size_t(m) * a.ldq + f0 + 8 * t) = make_uint2(w0, w1);
          if (t == 0) a.qs[size_t(m) * qrow + (f0 >> 5)] = uint8_t(e);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int m = m0 + i * 16 + g + h * 8;
      if (m >= a.M) continue;
      bf16* yr = a.y + size_t(m) * a.ldy;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int f = n0 + w * 32 + j * 8 + 2 * t;
        float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
        if constexpr (EPI == kVGelu) v0 = gelu_erf(bf16r(v0)), v1 = gelu_erf(bf16r(v1));
        *reinterpret_cast<uint32_t*>(yr + f) = pack_bf2(v0, v1);
      }
    }
  }
}

// ---- small ops ------------------------------------------------------------------------------------------------------
// LayerNorm of a warp's row of 1536 held as v[6][8] (lane l: chunks l + 32c): two-pass fp32 statistics, then
// y = bf16(fmaf(w, (x − mean) · rs, b)); Q8 (P2936): y's bytes as gemm_act_quant (ActMxBc) writes them — a 32-group
// = chunks 4i … 4i + 3 = a lane quad (amax over it), 8 e4m3 a lane into yq (the row's), the scale into yqs[group]
template <bool Q8>
__device__ __forceinline__ void ln_row(const float (&v)[6][8], const bf16* __restrict__ w, const bf16* __restrict__ b,
                                       bf16* y, uint8_t* yq, uint8_t* yqs, int lane) {
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < 6; c++)
#pragma unroll
    for (int e = 0; e < 8; e++) s += v[c][e];
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = __fdiv_rn(s, float(kDim));
  float q = 0.f;
#pragma unroll
  for (int c = 0; c < 6; c++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float d = v[c][e] - mean;
      q = fmaf(d, d, q);
    }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rs = rsqrtf(__fdiv_rn(q, float(kDim)) + kEps);
#pragma unroll
  for (int c = 0; c < 6; c++) {
    const int off = (lane + c * 32) * 8;
    const uint4 wu = *reinterpret_cast<const uint4*>(w + off), bu = *reinterpret_cast<const uint4*>(b + off);
    const bf16 *wb = reinterpret_cast<const bf16*>(&wu), *bb = reinterpret_cast<const bf16*>(&bu);
    bf16 ob[8];
#pragma unroll
    for (int e = 0; e < 8; e++)
      ob[e] = __float2bfloat16_rn(
          fmaf(__bfloat162float(wb[e]), __fmul_rn(v[c][e] - mean, rs), __bfloat162float(bb[e])));
    if constexpr (!Q8) {
      *reinterpret_cast<uint4*>(y + off) = *reinterpret_cast<const uint4*>(ob);
    } else {
      float mx = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) mx = fmaxf(mx, fabsf(__bfloat162float(ob[e])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const uint32_t sc = gk::mxbc_scale(mx);
      uint32_t q0 = 0, q1 = 0;
#pragma unroll
      for (int e = 0; e < 4; e++)
        q0 |= gk::mxbc_q(__bfloat162float(ob[e]), sc) << (8 * e),
            q1 |= gk::mxbc_q(__bfloat162float(ob[4 + e]), sc) << (8 * e);
      *reinterpret_cast<uint2*>(yq + off) = make_uint2(q0, q1);
      if ((lane & 3) == 0) yqs[(lane + c * 32) >> 2] = uint8_t(sc);
    }
  }
}

__global__ void k_pack(const bf16* __restrict__ pix, const int* __restrict__ orig, int P, bf16* x) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-column chunk of an output row
  constexpr int per = kPatchLd / 8;
  if (i >= long(P) * per) return;
  const int j = int(i / per), c0 = int(i % per) * 8;
  uint4 v = make_uint4(0, 0, 0, 0);
  if (c0 < kPatchFeat) v = *reinterpret_cast<const uint4*>(pix + size_t(orig[j]) * kPatchFeat + c0);  // 1176 = 147 · 8
  *reinterpret_cast<uint4*>(x + size_t(j) * kPatchLd + c0) = v;
}

__global__ void k_pack_bytes(const uint8_t* __restrict__ bytes, const float* __restrict__ table,
                             const int* __restrict__ orig, int P, bf16* x) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-column chunk of an output row
  constexpr int per = kPatchLd / 8;
  if (i >= long(P) * per) return;
  const int j = int(i / per), c0 = int(i % per) * 8;
  bf16 o[8];
  const uint8_t* src = bytes + size_t(orig[j]) * kPatchFeat;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int f = c0 + e;
    o[e] = f < kPatchFeat ? __float2bfloat16_rn(table[((f % 588) / 196) * 256 + src[f]]) : __float2bfloat16_rn(0.f);
  }
  *reinterpret_cast<uint4*>(x + size_t(j) * kPatchLd + c0) = *reinterpret_cast<const uint4*>(o);
}

// one warp per (row, q or k head): lane l turns pair l, and pair l + 32 when l < 16 (48 pairs)
__global__ void k_rope(bf16* qkv, int P, const short2* __restrict__ pos, const float* __restrict__ cos,
                       const float* __restrict__ sin) {
  const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (wid >= P * 2 * kHeads) return;
  const int row = wid / (2 * kHeads), hh = wid % (2 * kHeads);  // hh < 16: q head, else k head
  bf16* x = qkv + size_t(row) * kQkv + (hh < kHeads ? 0 : kDim) + (hh % kHeads) * kHeadDim;
  const short2 ps = pos[row];
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int i = lane + 32 * r;
    if (i >= kHeadDim / 2) break;
    const int p = i < kRopeSlots ? ps.x : ps.y, j = i % kRopeSlots;
    const float c = cos[p * kRopeSlots + j], s = sin[p * kRopeSlots + j];
    const float x0 = __bfloat162float(x[i]), x1 = __bfloat162float(x[i + kHeadDim / 2]);
    x[i] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, s)));
    x[i + kHeadDim / 2] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
  }
}

// P2938 vis_rope_v: one thread per (row, q / k head, 8 consecutive pairs i = 8gi … 8gi + 7): 16-B loads of x_i and
// x_{i+48}, two of the 8 fp32 cos / sin slots each (i mod 24: a group never crosses 24; 32-B aligned), 16-B stores —
// k_rope's float operations per element (same bits)
__global__ void k_rope_v(bf16* qkv, int P, const short2* __restrict__ pos, const float* __restrict__ cos,
                         const float* __restrict__ sin) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr int G = kHeadDim / 2 / 8;  // 6 groups a head
  if (id >= long(P) * 2 * kHeads * G) return;
  const int gi = int(id % G), hh = int((id / G) % (2 * kHeads));
  const int row = int(id / (G * 2 * kHeads));
  bf16* x = qkv + size_t(row) * kQkv + (hh < kHeads ? 0 : kDim) + (hh % kHeads) * kHeadDim;
  const int i0 = gi * 8;
  const short2 ps = pos[row];
  const int p = i0 < kRopeSlots ? ps.x : ps.y, j0 = i0 % kRopeSlots;
  const float4* cp = reinterpret_cast<const float4*>(cos + p * kRopeSlots + j0);
  const float4* sp = reinterpret_cast<const float4*>(sin + p * kRopeSlots + j0);
  const float4 c4[2] = {cp[0], cp[1]}, s4[2] = {sp[0], sp[1]};
  const uint4 au = *reinterpret_cast<const uint4*>(x + i0);
  const uint4 bu = *reinterpret_cast<const uint4*>(x + i0 + kHeadDim / 2);
  const float *cb = reinterpret_cast<const float*>(c4), *sb = reinterpret_cast<const float*>(s4);
  const bf16 *ab = reinterpret_cast<const bf16*>(&au), *bb = reinterpret_cast<const bf16*>(&bu);
  bf16 ya[8], yb[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float c = cb[e], s = sb[e];
    const float x0 = __bfloat162float(ab[e]), x1 = __bfloat162float(bb[e]);
    ya[e] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, s)));
    yb[e] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
  }
  *reinterpret_cast<uint4*>(x + i0) = *reinterpret_cast<const uint4*>(ya);
  *reinterpret_cast<uint4*>(x + i0 + kHeadDim / 2) = *reinterpret_cast<const uint4*>(yb);
}

// one warp per row: e = bf16(x + bf16(Σ_c tab[idx_c] · wt_c)), then ln_pre
__global__ void k_pos_ln(const bf16* __restrict__ x, const int4* __restrict__ idx, const float4* __restrict__ wt,
                         const bf16* __restrict__ tab, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* r,
                         int P) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= P) return;
  const int4 ix = idx[row];
  const float4 ww = wt[row];
  const int ci[4] = {ix.x, ix.y, ix.z, ix.w};
  const float cw[4] = {ww.x, ww.y, ww.z, ww.w};
  float v[6][8];
#pragma unroll
  for (int c = 0; c < 6; c++) {
    const int off = (lane + c * 32) * 8;
    const uint4 xu = *reinterpret_cast<const uint4*>(x + size_t(row) * kDim + off);
    const bf16* xb = reinterpret_cast<const bf16*>(&xu);
    float p[8];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint4 tu = *reinterpret_cast<const uint4*>(tab + size_t(ci[k]) * kDim + off);
      const bf16* tb = reinterpret_cast<const bf16*>(&tu);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float t = __fmul_rn(__bfloat162float(tb[e]), cw[k]);
        p[e] = k ? __fadd_rn(p[e], t) : t;
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) v[c][e] = bf16r(__bfloat162float(xb[e]) + bf16r(p[e]));
  }
  ln_row<false>(v, w, b, r + size_t(row) * kDim, nullptr, nullptr, lane);
}

// one warp per row of 1536: r = bf16(r + a), y = LayerNorm(r) (Q8: y as MXFP8 q [P][1536] + qs [P][48])
template <bool Q8>
__global__ void k_add_ln(bf16* r, const bf16* __restrict__ a, const bf16* __restrict__ w, const bf16* __restrict__ b,
                         bf16* y, uint8_t* q, uint8_t* qs, int P) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= P) return;
  bf16* rr = r + size_t(row) * kDim;
  float v[6][8];
#pragma unroll
  for (int c = 0; c < 6; c++) {
    const int off = (lane + c * 32) * 8;
    uint4 ru = *reinterpret_cast<const uint4*>(rr + off);
    if (a) {
      const uint4 au = *reinterpret_cast<const uint4*>(a + size_t(row) * kDim + off);
      const bf16 *rb = reinterpret_cast<const bf16*>(&ru), *ab = reinterpret_cast<const bf16*>(&au);
      bf16 nb[8];
#pragma unroll
      for (int e = 0; e < 8; e++) nb[e] = __float2bfloat16_rn(__bfloat162float(rb[e]) + __bfloat162float(ab[e]));
      ru = *reinterpret_cast<const uint4*>(nb);
      *reinterpret_cast<uint4*>(rr + off) = ru;
    }
    const bf16* sb = reinterpret_cast<const bf16*>(&ru);
#pragma unroll
    for (int e = 0; e < 8; e++) v[c][e] = __bfloat162float(sb[e]);
  }
  if constexpr (Q8)
    ln_row<true>(v, w, b, nullptr, q + size_t(row) * kDim, qs + size_t(row) * (kDim / 32), lane);
  else
    ln_row<false>(v, w, b, y + size_t(row) * kDim, nullptr, nullptr, lane);
}

// one block an output row: thread per channel d (strided), 4 outputs d·4 + k
template <bool POOL>
__global__ void k_shuffle(const bf16* __restrict__ n, const int* __restrict__ src, bf16* u) {
  const int l = blockIdx.x;
  const int* sr = src + size_t(l) * (POOL ? 16 : 4);
  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    bf16 o[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if constexpr (POOL) {
        float s = __bfloat162float(n[size_t(sr[4 * k]) * kDim + d]);
#pragma unroll
        for (int q = 1; q < 4; q++) s = __fadd_rn(s, __bfloat162float(n[size_t(sr[4 * k + q]) * kDim + d]));
        o[k] = __float2bfloat16_rn(__fmul_rn(s, 0.25f));
      } else {
        o[k] = n[size_t(sr[k]) * kDim + d];
      }
    }
    *reinterpret_cast<uint2*>(u + size_t(l) * kShuf + 4 * d) = *reinterpret_cast<const uint2*>(o);
  }
}

// one warp per row of 6656: 26 chunks of 8 a lane
__global__ void k_rms(const bf16* __restrict__ x, bf16* y, int M) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  constexpr int C = kOut / 8 / 32;
  static_assert(C * 8 * 32 == kOut, "6656 = 26 · 256");
  uint4 xu[C];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < C; c++) {
    xu[c] = *reinterpret_cast<const uint4*>(x + size_t(row) * kOut + (lane + c * 32) * 8);
    const bf16* xb = reinterpret_cast<const bf16*>(&xu[c]);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float f = __bfloat162float(xb[e]);
      ss = fmaf(f, f, ss);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rs = rsqrtf(__fdiv_rn(ss, float(kOut)) + kEps);
#pragma unroll
  for (int c = 0; c < C; c++) {
    const bf16* xb = reinterpret_cast<const bf16*>(&xu[c]);
    bf16 ob[8];
#pragma unroll
    for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(xb[e]), rs));
    *reinterpret_cast<uint4*>(y + size_t(row) * kOut + (lane + c * 32) * 8) = *reinterpret_cast<const uint4*>(ob);
  }
}

__global__ void k_put_rows(bf16* e, int H, const int* __restrict__ rows, const bf16* __restrict__ src, bool zero) {
  const int i = blockIdx.x, row = rows[i];
  uint4* d = reinterpret_cast<uint4*>(e + size_t(row) * H);
  const uint4* s = reinterpret_cast<const uint4*>(src + size_t(i) * H);
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) d[c] = zero ? make_uint4(0, 0, 0, 0) : s[c];
}

uint16_t host_bf16(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

unsigned warps_grid(long warps) { return unsigned((warps * 32 + 255) / 256); }

// the FITQ form's tower epilogue (tower.h bias_act): y = bf16(y + b) then, gelu, bf16(GELU(y)) — in place
__global__ void bias_act_k(bf16* y, int ldy, const float* b, int M, int n, int gelu) {
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= long(M) * n) return;
  const int m = int(i / n), f = int(i % n);
  bf16* p = y + size_t(m) * ldy + f;
  float v = __bfloat162float(*p);
  if (b) v = bf16r(__fadd_rn(v, b[f]));
  if (gelu) v = gelu_erf(v);
  *p = __float2bfloat16_rn(v);
}

}  // namespace

// ---- host -----------------------------------------------------------------------------------------------------------
size_t vlin_wbytes(int fmt, int n, int k) {
  return size_t(n / 8) * (k / 64) * (fmt == kWNvfp4 ? 256 : 1024);
}
size_t vlin_sbytes(int fmt, int n, int k) { return fmt == kWNvfp4 ? size_t(n / 8) * (k / 64) * 64 : 0; }

void vlin_pack_nvfp4(int n, int k, const uint8_t* codes, const uint8_t* scales, uint8_t* w, uint8_t* s) {
  if (n % 128 || k % 64) qlog::fail("vision", "nvfp4 pack %d×%d", n, k);
  const int KB = k / 64, ld = k / 2, lds = k / 16;
  for (int T = 0; T < n / 8; T++) {
    const int rb = T * 8;  // source rows rb … rb + 7
    for (int kb = 0; kb < KB; kb++) {
      uint8_t* wd = w + (size_t(T) * KB + kb) * 256;
      uint16_t* sd = reinterpret_cast<uint16_t*>(s + (size_t(T) * KB + kb) * 64);
      for (int l = 0; l < 32; l++) {
        const int g = l >> 2, t = l & 3;
        const uint8_t* src = codes + size_t(rb + g) * ld + kb * 32;
        for (int st = 0; st < 4; st++) {
          wd[l * 8 + 2 * st] = src[st * 8 + t];          // k 16st + 2t, +1
          wd[l * 8 + 2 * st + 1] = src[st * 8 + 4 + t];  // k 16st + 8 + 2t, +1
        }
      }
      for (int g = 0; g < 8; g++)
        for (int st = 0; st < 4; st++) {
          const uint8_t b = scales[size_t(rb + g) * lds + kb * 4 + st];
          sd[g * 4 + st] = host_bf16(e4m3_to_float(b) * 0x1p119f);  // exact: ≤ 4 significant bits, in range
        }
    }
  }
}

void vlin_pack_bf16(int n, int k, int k_src, const uint16_t* src, uint8_t* w) {
  if (n % 128 || k % 64 || k_src > k) qlog::fail("vision", "bf16 pack %d×%d (%d)", n, k, k_src);
  const int KB = k / 64;
  uint16_t* d = reinterpret_cast<uint16_t*>(w);
  auto at = [&](int f, int kk) -> uint16_t { return kk < k_src ? src[size_t(f) * k_src + kk] : 0; };
  for (int T = 0; T < n / 8; T++)
    for (int kb = 0; kb < KB; kb++)
      for (int st = 0; st < 4; st++)
        for (int l = 0; l < 32; l++) {
          const int g = l >> 2, t = l & 3, f = T * 8 + g, kk = kb * 64 + st * 16 + 2 * t;
          uint16_t* o = d + ((((size_t(T) * KB + kb) * 4 + st) * 32 + l) * 4);
          o[0] = at(f, kk), o[1] = at(f, kk + 1), o[2] = at(f, kk + 8), o[3] = at(f, kk + 9);
        }
}

namespace {
void gemm_go(const VLin& L, const GArgs& a, int epi, cudaStream_t s) {
  const dim3 grid(unsigned((a.M + BM - 1) / BM), unsigned(L.n / BN));
  auto go = [&](auto kern, int smem, bool& done) {
    if (!done) {
      CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      done = true;
    }
    kern<<<grid, kThreads, smem, s>>>(a);
  };
  static bool set[2][3] = {};
  bool& done = set[L.fmt][epi];
  if (L.fmt == kWNvfp4)
    epi == kVGeluQ  ? go(k_gemm<kWNvfp4, kVGeluQ>, smem_bytes<kWNvfp4>(), done)
    : epi == kVGelu ? go(k_gemm<kWNvfp4, kVGelu>, smem_bytes<kWNvfp4>(), done)
                    : go(k_gemm<kWNvfp4, kVBf16>, smem_bytes<kWNvfp4>(), done);
  else
    epi == kVGeluQ  ? go(k_gemm<kWBf16, kVGeluQ>, smem_bytes<kWBf16>(), done)
    : epi == kVGelu ? go(k_gemm<kWBf16, kVGelu>, smem_bytes<kWBf16>(), done)
                    : go(k_gemm<kWBf16, kVBf16>, smem_bytes<kWBf16>(), done);
  CUDA_CHECK(cudaGetLastError());
}

void gemm4_go(const VLin& L, const GArgs& a, int epi, cudaStream_t s) {  // P2937 (nvfp4)
  const dim3 grid(unsigned((a.M + BM - 1) / BM), unsigned(L.n / BN));
  if (epi == kVGeluQ)
    k_gemm4<kVGeluQ><<<grid, W4_NTH, W4_SMEM, s>>>(a);
  else if (epi == kVGelu)
    k_gemm4<kVGelu><<<grid, W4_NTH, W4_SMEM, s>>>(a);
  else
    k_gemm4<kVBf16><<<grid, W4_NTH, W4_SMEM, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace

// tests: ms a call (mean of reps after one warm-up, events) of an NVFP4 VLin at M rows by form: 0 k_gemm GELU-Q, 1
// k_gemm4 GELU-Q (P2937)
float bench_gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, uint8_t* q, uint8_t* qs, int form, int reps,
                 cudaStream_t s) {
  if (L.fmt != kWNvfp4) qlog::fail("vision", "bench_gemm: nvfp4 only");
  GArgs a{x, ldx, M, L.n, L.k, L.w, L.s, L.alpha, L.bias, y, L.n, q, qs, L.n};
  auto one = [&]() {
    switch (form) {
      case 0: gemm_go(L, a, kVGeluQ, s); break;
      case 1: gemm4_go(L, a, kVGeluQ, s); break;
      default: qlog::fail("vision", "bench_gemm form %d", form);
    }
  };
  one();
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, s));
  for (int r = 0; r < reps; r++) one();
  CUDA_CHECK(cudaEventRecord(e1, s));
  CUDA_CHECK(cudaEventSynchronize(e1));
  CUDA_CHECK(cudaGetLastError());
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / reps;
}

void gemm_q8(const VLin& L, const bf16* x, int ldx, int M, uint8_t* q, int ldq, uint8_t* qs, cudaStream_t s, bool w4) {
  if (M <= 0) return;
  if (L.n % BN || L.k % BK || ldx % 8 || ldx < L.k || ldq < L.n || ldq % 128 || !q || !qs || (w4 && L.fmt != kWNvfp4))
    qlog::fail("vision", "gemm_q8 %d×%d ldx %d ldq %d w4 %d", L.n, L.k, ldx, ldq, int(w4));
  GArgs a{x, ldx, M, L.n, L.k, L.w, L.s, L.alpha, L.bias, nullptr, 0, q, qs, ldq};
  w4 ? gemm4_go(L, a, kVGeluQ, s) : gemm_go(L, a, kVGeluQ, s);
}

void gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, int epi, cudaStream_t s, bool w4) {
  if (M <= 0) return;
  if (L.n % BN || L.k % BK || ldx % 8 || ldx < L.k || (epi != kVBf16 && epi != kVGelu) || (w4 && L.fmt != kWNvfp4))
    qlog::fail("vision", "gemm %d×%d ldx %d epi %d w4 %d", L.n, L.k, ldx, epi, int(w4));
  GArgs a{x, ldx, M, L.n, L.k, L.w, L.s, L.alpha, L.bias, y, ldy, nullptr, nullptr, 0};
  w4 ? gemm4_go(L, a, epi, s) : gemm_go(L, a, epi, s);
}
void pack(const bf16* pix, const int* orig, int P, bf16* x, cudaStream_t s) {
  if (P <= 0) return;
  const long n = long(P) * (kPatchLd / 8);
  k_pack<<<unsigned((n + 255) / 256), 256, 0, s>>>(pix, orig, P, x);
  CUDA_CHECK(cudaGetLastError());
}

void pack_bytes(const uint8_t* bytes, const float* table, const int* orig, int P, bf16* x, cudaStream_t s) {
  if (P <= 0) return;
  const long n = long(P) * (kPatchLd / 8);
  k_pack_bytes<<<unsigned((n + 255) / 256), 256, 0, s>>>(bytes, table, orig, P, x);
  CUDA_CHECK(cudaGetLastError());
}

void rope_table(float* cos, float* sin, cudaStream_t s) {
  // Meta muse-inference vision/preprocess.h make_2d_rope (the CUDA runtime's host preprocessing): inv_freq_j = 1.0 /
  // pow(10000.0, 2j / 48.0), angle = pos · inv_freq_j, cos / sin — all double — then static_cast<float>
  std::vector<float> c(size_t(kRopeRows) * kRopeSlots), sn(c.size());
  for (int j = 0; j < kRopeSlots; j++) {
    const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * j) / (kHeadDim / 2));
    for (int p = 0; p < kRopeRows; p++) {
      const double f = p * inv;
      c[size_t(p) * kRopeSlots + j] = static_cast<float>(std::cos(f));
      sn[size_t(p) * kRopeSlots + j] = static_cast<float>(std::sin(f));
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(cos, c.data(), c.size() * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(sin, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the host tables go out of scope)
}

void rope(bf16* qkv, int P, const short2* pos, const float* cos, const float* sin, cudaStream_t s, bool vec) {
  if (P <= 0) return;
  if (vec) {  // P2938
    const long n = long(P) * 2 * kHeads * (kHeadDim / 16);
    k_rope_v<<<unsigned((n + 255) / 256), 256, 0, s>>>(qkv, P, pos, cos, sin);
  } else {
    k_rope<<<warps_grid(long(P) * 2 * kHeads), 256, 0, s>>>(qkv, P, pos, cos, sin);
  }
  CUDA_CHECK(cudaGetLastError());
}

void pos_ln(const bf16* x, const int4* idx, const float4* wt, const bf16* tab, const bf16* w, const bf16* b, bf16* r,
            int P, cudaStream_t s) {
  if (P <= 0) return;
  k_pos_ln<<<warps_grid(P), 256, 0, s>>>(x, idx, wt, tab, w, b, r, P);
  CUDA_CHECK(cudaGetLastError());
}

void add_ln(bf16* r, const bf16* a, const bf16* w, const bf16* b, bf16* y, int P, cudaStream_t s) {
  if (P <= 0) return;
  k_add_ln<false><<<warps_grid(P), 256, 0, s>>>(r, a, w, b, y, nullptr, nullptr, P);
  CUDA_CHECK(cudaGetLastError());
}

void add_ln_q8(bf16* r, const bf16* a, const bf16* w, const bf16* b, uint8_t* q, uint8_t* qs, int P, cudaStream_t s) {
  if (P <= 0) return;
  k_add_ln<true><<<warps_grid(P), 256, 0, s>>>(r, a, w, b, nullptr, q, qs, P);
  CUDA_CHECK(cudaGetLastError());
}

void shuffle(const bf16* n, const int* src, int L, bool pool, bf16* u, cudaStream_t s) {
  if (L <= 0) return;
  if (pool)
    k_shuffle<true><<<unsigned(L), 256, 0, s>>>(n, src, u);
  else
    k_shuffle<false><<<unsigned(L), 256, 0, s>>>(n, src, u);
  CUDA_CHECK(cudaGetLastError());
}

void rms(const bf16* x, bf16* y, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_rms<<<warps_grid(M), 256, 0, s>>>(x, y, M);
  CUDA_CHECK(cudaGetLastError());
}

void bias_act(bf16* y, int ldy, const float* b, int M, int n, bool gelu, cudaStream_t s) {
  if (M <= 0 || n <= 0) return;
  const long t = long(M) * n;
  bias_act_k<<<unsigned((t + 255) / 256), 256, 0, s>>>(y, ldy, b, M, n, gelu ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s) {
  if (n <= 0) return;
  if (H % 8) qlog::fail("vision", "put_rows H %d", H);
  k_put_rows<<<unsigned(n), 128, 0, s>>>(e, H, rows, src, zero);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vis
}  // namespace PLUS_NS
