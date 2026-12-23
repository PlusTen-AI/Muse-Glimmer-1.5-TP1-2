// mx8pf.h — P4734 proj_mx8 (kernels/gemm/mx8pf.cu): the attention projections' MXFP8 prefill GEMM (muse-inference's
// nvfp4_mxfp8, act_dtype "mxfp8" — common kernels/linear lin_forward_mx8's arithmetic) with the conversions taken out of
// the GEMM's CTAs: the NVFP4 Lin's weights converted to MXFP8 once at load into a kGemmMxfp8A8 GemmLin (the library's
// packed layout, in lin_forward_mx8's slot order), the activation quantized once a call into e4m3 rows + ue8m0 by a row
// kernel, then the format library's verified MXFP8 prefill tiles (gemm.h kGemmPrefill: k_pfmx / P2941 k_pfmx4). The same
// bytes as lin_forward_mx8's CTA conversions (linear_mx8.cuh's own functions) and the same MMA operands, scales and chain
// (k32 blocks ascending into one fp32 accumulator from 0, y = bf16(acc)): bitwise lin_forward_mx8 at any M.
#pragma once
#include <cstdint>

#include "core/common.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

// rows from which the model's prefill projections take mx8pf_forward (below: lin_forward_mx8 — the library's MXFP8
// prefill tiles start above 512 rows, gemm_impl.cuh pf_cfg)
constexpr int kMx8PfMinRows = 513;
// … with P4736 proj_mx8_small: from this many rows (test_mx8pf.py --small: mx8pf vs lin_forward_mx8, cold weights)
constexpr int kMx8PfSmallRows = 1;

// L: an NVFP4 Lin in muse's form 2 (lin_forward_mx8's input) → a kGemmMxfp8A8 GemmLin of the same rows: w [npad/16][k/32]
// [512 B] (a lane's 16 B = lin_forward_mx8's converted A fragment: rows g / g + 8, k 8t + 6, 4, 2, 0 | 7, 5, 3, 1), s
// [npad/16][k/128][16 rows][4 k32 blocks] ue8m0; split 1. Allocates (gemm_free frees); synchronous on stream s.
GemmLin mx8pf_pack(const Lin& L, cudaStream_t s);
// the conversion alone into G's buffers (G = mx8pf_pack(L)): asynchronous on s (tests: its ms)
void mx8pf_convert(const Lin& L, GemmLin& G, cudaStream_t s);
// x bf16 [M, k] (row stride ldx, 16-byte aligned rows; k % 128 == 0) → q e4m3 [M, k] (each 32-k block's word t = k 8t +
// 6, 4, 2, 0, 7, 5, 3, 1 — the packed weights' slot order) + qs ue8m0 [M, k/32]: linear_mx8.cuh mx8::xload / xput
void mx8pf_act(const bf16* x, int ldx, int M, int k, uint8_t* q, uint8_t* qs, cudaStream_t s);
// y [M, G.n] (row stride ldy) = lin_forward_mx8(L, x) through G (mx8pf_pack(L)); q / qs: scratch of ≥ M · k + M · k / 32
// bytes; ws: the library's workspace (unused by a quantized activation)
void mx8pf_forward(const GemmLin& G, const bf16* x, int ldx, bf16* y, int ldy, int M, uint8_t* q, uint8_t* qs,
                   GemmWs& ws, cudaStream_t s);
// the GEMM alone on an activation already quantized (mx8pf_act's bytes, e.g. P4735's boundary): q e4m3 rows of ldq
// bytes (% 16), qs ue8m0 rows of ldqs 4-byte words (one buffer may hold both: q = row, qs = row + G.k, ldq = 4 · ldqs)
void mx8pf_gemm(const GemmLin& G, const uint8_t* q, int ldq, const uint8_t* qs, int ldqs, bf16* y, int ldy, int M,
                GemmWs& ws, cudaStream_t s);

}  // namespace PLUS_NS
