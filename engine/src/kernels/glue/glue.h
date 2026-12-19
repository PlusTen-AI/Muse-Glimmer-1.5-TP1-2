// glue.h — Muse Glimmer's step-assembly kernels around the projections: the NVFP4 token embedding, the weightless
// embed_norm, the sandwich boundary (post norm of the branch, residual add, the next norm — one kernel a boundary), the
// norms' fp32 weights, the logit scale + soft cap. Math: docs/model.md § One forward — transformers muse_glimmer
// @6829bfa6 (MuseGlimmerTextCenteredRMSNorm :108-122, MuseGlimmerRMSNorm :97-105, the layer :356-374, logits),
// SGLang PR #59492 @871b8b40 (layers/quantization/modelopt_quant.py:831-855 the NVFP4 embedding), vLLM PR #75696
// @9a768a06 (models/muse_glimmer.py:1574-1592 the sandwich, :1918-1927 the logits).
//
// The residual stream h is bf16 (the references' one stream; fp32 between would cost the prompt chunk's boundary bytes
// ×1.5 for a precision the official code does not have). Rounding points (one row = one CTA of 416 threads, the same
// chain whatever M — deterministic, batch-invariant):
//   rms(v, ε)  ss = Σ_c v_c² (thread t: its 16 columns c = 3328·p + 8·t + j, p = 0, 1, j = 0 … 7 in that order by fmaf
//              from 0; the 32 lanes by the xor tree 16, 8, 4, 2, 1; the 13 warps' sums in warp order);
//              r = rsqrt_rn(fl(ss ⊘ 6656) + ε); rms(v)_c = v_c · r (fp32)
//   weights    the four per-layer norms store an offset: w' = fp32(w) + 1 (fp32, exact as TF's 1 + w.float()); the
//              final norm its scale: w' = fp32(w) (norm_weight, load time; SGLang folds bf16(w + 1) at load — less exact)
//   embedding  E[t]_c = bf16( e2m1(code) · fl(fp32(e4m3 scale) · g) ) — SGLang's ModelOptNvfp4EmbeddingMethod.embedding
//              (vals · (scale.float() · weight_scale_2), one rounding); the codes' low nibble = the even column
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
//   logits     z = 20 · tanh( fl(z · fp32(0.19611613513818404)) ⊘ 20 ) on the head's fp32 rows (vLLM compute_logits:
//              × output_multiplier, then cap · tanh(x / cap); fp32, correctly rounded product and division), −inf at
//              padded ids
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
// first), scales e4m3 [nv][416] (16 columns a scale), g = weight_scale_2 (device fp32 [1]).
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
// as gemm_act_quant_nv4 quantizes the stored bf16 row with the gate ‖ up weight's gs / rgs (common gemm_nv4.cuh q16: per
// 16-column block the amax from 0, expert::nvfp4a4::block_scale, e2m1x2 pairs — the same functions, the same bytes)
// into q [M][ldq] (codes, two e2m1 a byte, the lower column in the low nibble) and qs [M][ldqs] (ue4m3 scale bytes); x
// itself written only when x is not null (tests' taps). One kernel instead of the boundary + the quantization: the x
// rows' bf16 write and read gone (world 2: P261 then gathers these 3,744 B a row instead of x's 13,312). ab_v / ab_s:
// the ablit edit as in post_add_norm (null: off), the same arithmetic.
void post_add_norm_q(const bf16* a, long lda, const float* w_post, bf16* h, long ldh, const float* w_next, bf16* x,
                     long ldx, float gs, float rgs, uint8_t* q, long ldq, uint8_t* qs, long ldqs, int M, bool dec,
                     cudaStream_t s, const float* ab_v = nullptr, float ab_s = 0.f);

// x = bf16(rms(h, 1e-5) · w) (no add; e.g. the final norm over rows already summed)
void rms_norm(const bf16* h, long ldh, const float* w, bf16* x, long ldx, int M, bool dec, cudaStream_t s);

// logits [R][n] fp32 in place (this rank's vocabulary part, columns col0 …): z = 20 · tanh(z · 0.196… / 20), −inf at
// col0 + j ≥ vreal
void logit_softcap(float* z, int R, int n, int col0, int vreal, cudaStream_t s);

}  // namespace PLUS_NS
