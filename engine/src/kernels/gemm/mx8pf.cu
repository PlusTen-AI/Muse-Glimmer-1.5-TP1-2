// mx8pf.cu — P4734 proj_mx8 (mx8pf.h): lin_forward_mx8's GEMM with its conversions out of the CTAs. lin_forward_mx8
// (common kernels/linear/linear_mx8.cu) converts, in every CTA and every k32 block, the NVFP4 weights of its tile and
// the bf16 rows of its token tile to MXFP8 (the weights once a token tile, the activation once a weight tile) and the
// conversions do not overlap its MMAs: 2.7–2.9× the FP8 MMA floor (glnode u-lin_mx8, 12-21). Here:
//   · the weights once, at load (mx8pf_pack: linear_mx8.cuh mx8::wcvt per (16-row tile, k32 block) — the bytes
//     lin_forward_mx8's CTAs make — written in the format library's kGemmMxfp8A8 layout: the A fragment block is the
//     same 512 B, the 16 ue8m0 bytes go to the library's [tile][128-k group][row][block] words);
//   · the activation once a call (mx8pf_act: mx8::xload / xput on a row's k32 block straight from global memory —
//     a lane pair a block, as lin_forward_mx8's xcvt — into e4m3 rows whose 32-k words keep its slot order, + ue8m0);
//   · the GEMM by the library (gemm(kGemmPrefill), a quantized activation): k_pfmx / P2941 k_pfmx4 — A as one 16-B load
//     of a packed tile block, B as one 8-B load of a token's word t, both scale bytes per (row, k32 block): the same
//     m16n8k32 block-scaled MMAs on the same registers as lin_forward_mx8, k32 blocks ascending into one fp32
//     accumulator from 0, y = bf16(acc) (kEpiBf16, no scale: the MXFP8 weights carry the global scale) — the same bits.
#include "kernels/gemm/mx8pf.h"

#include "core/log.h"
#include "kernels/linear/linear_mx8.cuh"

namespace PLUS_NS {
namespace {

// a CTA: 8 (tile, k32 block) pairs × 16 weight items (mx8::wcvt: a row pair's 16-block)
__global__ void __launch_bounds__(128) k_wpack(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, long nblk,
                                               int KB, float gs, uint8_t* __restrict__ ow, uint8_t* __restrict__ os) {
  __shared__ float ct[128], qt[128];
  __shared__ uint8_t sa[8][16];
  mx8::lut(gs, ct, qt, threadIdx.x, 128);
  __syncthreads();
  const int j = threadIdx.x >> 4, it = threadIdx.x & 15;
  const long b = long(blockIdx.x) * 8 + j;  // T · KB + kb (the Lin's [tile][k32 block] order)
  if (b < nblk) mx8::wcvt(w + b * 256, s + b * 32, ow + b * 512, sa[j], it, ct, qt);
  __syncthreads();
  if (b < nblk) {
    const long T = b / KB;
    const int kb = int(b - T * KB);
    os[T * KB * 16 + (kb >> 2) * 64 + it * 4 + (kb & 3)] = sa[j][it];  // row it of the tile
  }
}

// a lane pair a (row, k32 block): item h = lane & 1 holds k 8h … 8h+7 and 8(h+2) … 8(h+2)+7 (mx8::xcvt's)
__global__ void __launch_bounds__(256) k_actq(const bf16* __restrict__ x, int ldx, long npair, int KB,
                                              uint8_t* __restrict__ q, int ldq, uint8_t* __restrict__ qs) {
  const long i = long(blockIdx.x) * 256 + threadIdx.x, p = i >> 1;
  const int h = int(i & 1);
  const bool ok = p < npair;
  const long pc = ok ? p : 0;
  const long r = pc / KB;
  const int kb = int(pc - r * KB);
  float v[16];
  float am = mx8::xload(reinterpret_cast<const uint8_t*>(x + r * ldx + kb * 32), h, v);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  if (ok) mx8::xput(v, am, q + r * ldq + kb * 32, qs + r * (ldq >> 5) + kb, h);
}

}  // namespace

GemmLin mx8pf_pack(const Lin& L, cudaStream_t s) {
  if (L.fmt != WMat::NVFP4 || L.nv_dec != 2 || !L.w || !L.s)
    qlog::fail("mx8pf", "an NVFP4 Lin in muse's form 2 (format %d, form %d)", L.fmt, L.nv_dec);
  if (!(L.mscale >= 0x1p-100f && L.mscale <= 0x1p100f))  // (lin_forward_mx8's range: its weight form is muse's there)
    qlog::fail("mx8pf", "global scale %g outside [2^-100, 2^100]", double(L.mscale));
  if (L.k % 128 || L.npad % 16) qlog::fail("mx8pf", "k %d (a multiple of 128), npad %d", L.k, L.npad);
  GemmLin G;
  G.fmt = kGemmMxfp8A8, G.n = L.n, G.k = L.k, G.npad = L.npad, G.split = 1;
  const size_t nblk = size_t(L.npad / 16) * (L.k / 32);
  CUDA_CHECK(cudaMalloc(&G.w, nblk * 512));
  CUDA_CHECK(cudaMalloc(&G.s, nblk * 16));
  mx8pf_convert(L, G, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  return G;
}

void mx8pf_convert(const Lin& L, GemmLin& G, cudaStream_t s) {
  if (G.fmt != kGemmMxfp8A8 || G.n != L.n || G.k != L.k || G.npad != L.npad || !G.w || !G.s)
    qlog::fail("mx8pf", "convert: G is not mx8pf_pack of this Lin");
  const int KB = L.k / 32;
  const long nblk = long(L.npad / 16) * KB;
  k_wpack<<<unsigned((nblk + 7) / 8), 128, 0, s>>>(static_cast<const uint8_t*>(L.w), L.s, nblk, KB, L.mscale, G.w,
                                                   G.s);
  CUDA_CHECK(cudaGetLastError());
}

void mx8pf_act(const bf16* x, int ldx, int M, int k, uint8_t* q, uint8_t* qs, cudaStream_t s) {
  if (M <= 0) return;
  if (k % 128 || ldx % 8 || reinterpret_cast<uintptr_t>(x) & 15 || reinterpret_cast<uintptr_t>(q) & 15)
    qlog::fail("mx8pf", "act: k %d (%% 128), ldx %d (%% 8), 16-byte aligned x / q", k, ldx);
  const int KB = k / 32;
  const long npair = long(M) * KB;
  k_actq<<<unsigned((2 * npair + 255) / 256), 256, 0, s>>>(x, ldx, npair, KB, q, k, qs);
  CUDA_CHECK(cudaGetLastError());
}

void mx8pf_forward(const GemmLin& G, const bf16* x, int ldx, bf16* y, int ldy, int M, uint8_t* q, uint8_t* qs,
                   GemmWs& ws, cudaStream_t s) {
  if (M <= 0) return;
  mx8pf_act(x, ldx, M, G.k, q, qs, s);
  mx8pf_gemm(G, q, G.k, qs, G.k / 128, y, ldy, M, ws, s);  // (qs: G.k / 32 bytes a row = G.k / 128 words)
}

void mx8pf_gemm(const GemmLin& G, const uint8_t* q, int ldq, const uint8_t* qs, int ldqs, bf16* y, int ldy, int M,
                GemmWs& ws, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 16 || ldq < G.k || ldqs * 4 < G.k / 32 || reinterpret_cast<uintptr_t>(qs) % 4)
    qlog::fail("mx8pf", "gemm: ldq %d (%% 16, ≥ k %d), ldqs %d words, qs 4-byte aligned", ldq, G.k, ldqs);
  GemmOut o;
  o.L = &G, o.y = y, o.ldy = ldy, o.epi = kEpiBf16;
  GemmAct a = gemm_aq(q, qs, ldq);
  a.ldqs = ldqs;
  gemm(kGemmPrefill, o, a, M, ws, s);
}

}  // namespace PLUS_NS
