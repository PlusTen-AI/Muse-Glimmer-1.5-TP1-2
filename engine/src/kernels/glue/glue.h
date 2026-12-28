// glue.h — Muse Glimmer's step-assembly kernels around the projections: the NVFP4 token embedding, the weightless
// embed_norm, the sandwich boundary (post norm of the branch, residual add, the next norm — one kernel a boundary), the
// norms' fp32 weights, the logit scale + soft cap. Math: docs/model.md § One forward — transformers muse_glimmer
// @6829bfa6 (MuseGlimmerTextCenteredRMSNorm :108-122, MuseGlimmerRMSNorm :97-105, the layer :356-374, logits), vLLM PR
// #75696 @9a768a06 (models/muse_glimmer.py:1574-1592 the sandwich); rounding points Meta muse-inference's SM120 NVFP4
// path (@57869f06: MU = its ExecuTorch example examples/models/muse-glimmer @3c0b0e2a, CB = executorch backends/cuda
// @3c0b0e2a — the NVFP4 embedding CB triton/kernels/nvfp4_quantized_gemm.py:1509-1538, the soft cap MU model/model.py:
// 690-694).
//
// The residual stream h is bf16 (the references' one stream; fp32 between would cost the prompt chunk's boundary bytes
// ×1.5 for a precision the official code does not have). Rounding points (one row = one CTA of 416 threads, the same
// chain whatever M — deterministic, batch-invariant):
//   rms(v, ε)  ss = Σ_c v_c² (thread t: its 16 columns c = 3328·p + 8·t + j, p = 0, 1, j = 0 … 7 in that order by fmaf
//              from 0; the 32 lanes by the xor tree 16, 8, 4, 2, 1; the 13 warps' sums in warp order);
//              r = rsqrt_rn(fl(ss ⊘ 6656) + ε); rms(v)_c = v_c · r (fp32)
//   weights    the four per-layer norms store an offset: w' = fp32(bf16(w + 1)) — muse's gain (MU loaders/
//              convert_hf_checkpoint.py:301-308 norm_gain: the BF16 sum held in fp32; made by model/load.cc); the final
//              norm its scale: w' = fp32(w). (norm_weight below: fp32(w) + offset, the tests' transformers form)
//   embedding  E[t]_c = bf16( e2m1(code) · fl(fp32(e4m3 scale) / gs) ) — muse's _embedding with DIV_PTS (CB
//              nvfp4_quantized_gemm.py:1509-1538, :334-348 _block_factor: the IEEE quotient by the embedding's global
//              scale gs, model/load.cc), one rounding; the codes' low nibble = the even column
//   embed_norm h0 = bf16(rms(E, 1e-5)) (weightless, TF :414-424, VL:1611-1631); media rows: h0 = the vision tower's row
//              as is (no embed_norm, TF :885, VL:1878)
//   layer in   x = bf16( fl(rms(h, 1e-5)) · w'_in )                  (input_layernorm; one rounding)
//   boundary   z = bf16(rms(a, 1e-8) · w'_post); h' = bf16(h + z); x = bf16(rms(h', 1e-5) · w'_next) — a = the
//              branch output (the all-reduced o_proj / down rows at TP2, the rows themselves at TP1), w'_next the next
//              norm (pre_feedforward, the next layer's input_layernorm, or the final norm — then x = the head's input)
//   ablit      ([model] ablit, off by default: then the boundary above as is) before the post norm a ← a − s·v·(vᵀa),
//              OpenUncensored's run-time form of W' = (I − s v vᵀ) W on o_proj / down_proj (their card, edit file
//              abliteration_edit.safetensors V.layers.<l>.<attn|mlp>.{V, s}): d = Σ_c v_c · a_c (fp32, the rms sum's
//              order: per thread fmaf over its 16 columns, the xor tree, the warps in order), k = fl(s · d),
//              a_c ← fma(−k, v_c, a_c) (fp32, not rounded to bf16 — the edit is exact math on the branch output); then
//              z, h', x as above from that a
//   logits     muse's _soft_cap (MU model/model.py:690-694, the verify rows MU source_transformations/cuda.py:88-110) on
//              the W4A16 lm_head's bf16 output (CB quantize_op_dispatch/nvfp4_dispatch.py:332-358): b = bf16(z) of the
//              head's fp32 sums, z' = fl(tanh(fl(fl(b · fp32(0.19611613513818404)) ⊘ 20)) · 20) (fp32: the product not
//              rounded to bf16; correctly rounded product and division), −inf at padded ids
#pragma once
#include "core/common.h"

namespace PLUS_NS {

constexpr int kGlueH = 6656;             // hidden_size
constexpr int kGlueVocab = 202048;       // vocab_size (embedding rows, head columns)
constexpr float kGlueEps = 1e-5f;        // rms_norm_eps: embed_norm, the pre norms, the final norm
constexpr float kGluePostEps = 1e-8f;    // post_norm_eps: post_attention / post_feedforward
constexpr float kGlueLogitMult = 0.19611613513818404f;  // output_multiplier
constexpr float kGlueLogitCap = 20.f;                   // final_logit_softcapping

// load: out[i] = fp32(w[i]) + (offset ? 1 : 0)  (offset: the four per-layer norms; not the final norm)
void norm_weight(const bf16* w, int n, bool offset, float* out, cudaStream_t s);

// The NVFP4 embedding of this rank: rows [v0, v0 + nv) of the table — codes U8 [nv][3328] (two e2m1 a byte, low nibble
// first), scales e4m3 [nv][416] (16 columns a scale), g = the embedding's global scale gs (device fp32 [1]; muse's
// fl(fl(1 / amax) · 2688), model/load.cc) — the gather divides by it.
struct EmbW {
  const uint8_t* codes = nullptr;
  const uint8_t* scales = nullptr;
  const float* g = nullptr;
  int v0 = 0, nv = kGlueVocab;
};
// e [M][6656] bf16 (lde): row m = E[tok[m]] when tok[m] ∈ [v0, v0 + nv), else 0 (a vocabulary split: an all-reduce of
// the parts then gives the row exactly — one rank adds it, the others 0). Raw rows: the DFlash-2 drafter's embedding
// (no embed_norm); the target's goes on to embed_out.
void embed_gather(const int* tok, int M, const EmbW& w, bf16* e, long lde, bool dec, cudaStream_t s);

// The FITQ form's embedding (a FITQ 2.0 pack's int8row table, FORMAT.md §1.3: w = fp32(scale) · fp32(u − 128); model/
// load.h I8Rows): rows [v0, v0 + nv) of this rank — q U8 [nv][6656], scales fp16 [nv]. e as embed_gather: row m =
// bf16(fp32(scale[r]) · (u − 128)) for r = tok[m] − v0 in range (the product exact in fp32: an fp16 times an 8-bit
// integer; one rounding — the bf16 table FITQ's reader puts in the model, quant/mg15/kl kl_mg15.py), else 0.
struct EmbW8 {
  const uint8_t* q = nullptr;
  const void* scales = nullptr;  // fp16 [nv]
  int v0 = 0, nv = kGlueVocab;
};
void embed_gather8(const int* tok, int M, const EmbW8& w, bf16* e, long lde, bool dec, cudaStream_t s);
// The FITQ form's SwiGLU on fp32 halves (gate and up from fitq_linear's fp32 outputs): out[i] = bf16(fl(fl(g / fl(1 +
// expf(−g))) · u)) — muse's fused gate ‖ up epilogue (nvfp4_gated_gemm.py _silu_mul), the expression of the NVFP4 form's
// glu_f32 (common gemm_nv4.cuh glu, no clamp)
void swiglu_f32(const float* g, const float* u, size_t n, bf16* out, cudaStream_t s);

// h [M][6656] (ldh): vrow (optional, device [M], null: none) ≥ 0 → h = vis row vrow[m] (bf16 [·][6656], ldv; the
// vision tower's rows), else h = bf16(rms(e, 1e-5)); then x = bf16(rms(h, 1e-5) · w_in) (layer 0's input_layernorm)
void embed_out(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv, bf16* h, long ldh,
               const float* w_in, bf16* x, long ldx, int M, bool dec, cudaStream_t s);

// The boundary after a branch (above): a = the branch rows (lda), h in place (ldh), x the next projection's input
// (ldx), tap (optional, null: none) = h' (ldt: the drafter's target taps after layers 1 / 13 / 25 / 37 / 49). dec: a
// decode-kind step (P380 dec_pdl may launch it as a programmatic dependent). ab_v (optional, null: off — the kernel
// without the edit) = the writer's unit v, fp32 [6656] (device), ab_s its strength: the ablit edit above.
void post_add_norm(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* x,
                   long ldx, bf16* tap, long ldt, int M, bool dec, cudaStream_t s, const float* ab_v = nullptr,
                   float ab_s = 0.f);

// P4733 ffn_inq — the boundary above with its x handed on as the FFN's NVFP4 input: the same h' and x values, x quantized
// as gemm_act_quant_nv4 quantizes the stored bf16 row with the gate ‖ up weight's gs / rgs / os_div (common gemm_nv4.cuh
// q16: per 16-column block the amax from 0, expert::nvfp4a4::block_scale or, div, block_scale_div with +0 codes where
// the scale is 0, e2m1x2 pairs — the same functions, the same bytes)
// into q [M][ldq] (codes, two e2m1 a byte, the lower column in the low nibble) and qs [M][ldqs] (ue4m3 scale bytes); x
// itself written only when x is not null (tests' taps). One kernel instead of the boundary + the quantization: the x
// rows' bf16 write and read gone (world 2: P261 then gathers these 3,744 B a row instead of x's 13,312). ab_v / ab_s:
// the ablit edit as in post_add_norm (null: off), the same arithmetic.
void post_add_norm_q(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* x,
                     long ldx, float gs, float rgs, int div, uint8_t* q, long ldq, uint8_t* qs, long ldqs, int M,
                     bool dec, cudaStream_t s, const float* ab_v = nullptr, float ab_s = 0.f);

// P4735 qkvg_inq — the boundary above with its x handed on as the next layer's q ‖ k ‖ v ‖ gate MXFP8 activation
// (P4734's prompt rows): the same h' (and tap) and x values, x quantized as kernels/gemm/mx8pf.h mx8pf_act quantizes the
// stored bf16 row (linear_mx8.cuh: per 32-column block amax from 0, e = ceil_log2(fl(amax / 448)), e4m3_rn_satfinite(x ·
// 2^-e), each 32-byte block's word t = k 8t + 6, 4, 2, 0, 7, 5, 3, 1 — the same bytes) into q [M][ldq] (6656 e4m3 a row)
// and qs [M][ldqs] (208 ue8m0 bytes a row); x itself not written (one row buffer may hold both: q = row, qs = row +
// 6656). ab_v / ab_s: the ablit edit as in post_add_norm.
void post_add_norm_mx8(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* tap,
                       long ldt, uint8_t* q, long ldq, uint8_t* qs, long ldqs, int M, bool dec, cudaStream_t s,
                       const float* ab_v = nullptr, float ab_s = 0.f);

// P4739 (the FITQ form's prompt steps) — the boundary above with its x handed on as the next FITQ linears' A8 operand
// (common fitq_dense.h FitqOp8: per row at q + m · ldq [a 6656 int8][s 52 fp32][S fp32] — FORMAT.md §4 on the fp32
// x_rot of x and sin, the σ_in of the members, as common quant_k makes it: the same bits), x itself not written (one
// row buffer holds it: q = X's row, ldq its bytes). tap: as post_add_norm. ab_v / ab_s: the ablit edit as there.
void post_add_norm_a8(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* tap,
                      long ldt, const void* sin, uint8_t* q, long ldq, int M, bool dec, cudaStream_t s,
                      const float* ab_v = nullptr, float ab_s = 0.f);
// P4797: embed_out's h, and x as layer 0's q ‖ k ‖ v ‖ gate A8 operand row instead of bf16 (post_add_norm_a8's operand
// form and arithmetic on embed_out's bf16 x; q, ldq as there)
void embed_out_a8(const bf16* e, long lde, const int* vrow, const bf16* vis, long ldv, bf16* h, long ldh,
                  const float* w_in, const void* sin, uint8_t* q, long ldq, int M, bool dec, cudaStream_t s);

// x = bf16(rms(h, 1e-5) · w) (no add; e.g. the final norm over rows already summed)
void rms_norm(const bf16* h, long ldh, const float* w, bf16* x, long ldx, int M, bool dec, cudaStream_t s);

// logits [R][n] fp32 in place (this rank's vocabulary part, columns col0 …): z = 20 · tanh(fl(bf16(z) · 0.196…) / 20),
// −inf at col0 + j ≥ vreal
void logit_softcap(float* z, int R, int n, int col0, int vreal, cudaStream_t s);

}  // namespace PLUS_NS
