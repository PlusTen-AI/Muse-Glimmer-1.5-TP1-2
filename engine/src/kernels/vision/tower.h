// tower.h — Muse Glimmer 1.5's vision-tower ops (the perception encoder ViT + pixel shuffle + adapter + projection;
// model/vision.cc runs them). The attention is the common kernels/vision/vit.h vit::attn at head_dim 96; the MXFP8 W8A8
// projections (attention q ‖ k ‖ v, proj, mlp.fc2) the common kernels/gemm kGemmMxfp8A8; the W4A16 NVFP4 mlp.fc1 and the
// bf16 linears (patch embedding, adapter fc1 / fc2, vision_projection) the GEMM below — GLM-5.3-Flash's vision vis_gemm
// (models/glm-5.3-flash/engine/src/kernels/vision/vision.cu, verified there) with its SwiGLU epilogue replaced by GELU.
// Behaviour = Meta's SGLang PR #59492 @871b8b40 python/sglang/srt/models/muse_glimmer.py:437-1100
// (muse_glimmer_bilinear_pos_embed_lookup, MuseGlimmerVisionPatchEmbedder, MuseGlimmerVisionRotaryEmbedding,
// MuseGlimmerVisionEncoderLayer, MuseGlimmerVisionModel._forward_chunk / _pool_video_features / pixel_shuffle,
// MuseGlimmerVisionAdapter, MuseGlimmerForConditionalGeneration.get_image_feature / get_video_feature), the window index
// of transformers.vision_utils get_vision_window_index (spatial_merge_size 1, window 448 px = 32 × 32 patches) — the
// formats as the checkpoint labels them. Rounding: one bf16 rounding where the module code rounds (bf16 module outputs),
// fp32 inside an op; a row's bits never depend on the other rows of the call (deterministic, batch-invariant).
//
// Rows. A call holds items (an image: 1 temporal group; a video: t groups), each h × w patches a group (14 px, the
// processor's resize: images h, w even, videos multiples of 4); the tower runs every per-patch op in the WINDOW order
// (the official forward permutes once after ln_pre and back before ln_post; every op but the attention is row-wise, so
// the engine permutes the pixel rows instead): per item, per group, the 32 × 32-patch windows row-major (the last row /
// column of windows partial), inside a window its patches row-major.
//
// Ops (fp32 inside, bf16(·) = round to nearest even; ⊙ no fused multiply-add where torch has none):
//   pack      x[j][f] = pix[orig(j)][f] for f < 1176 (the processor's bf16 rows: (temporal 2, c 3, py 14, px 14)), 0 to
//             kPatchLd — the window permutation as a row gather; or from the processor's bytes: bf16(table[c][byte])
//             (pixel_values.to(bf16) of the processor's fp32 normalization: the table is server/media.py's)
//   gemm      y[m, f] = epi(acc · α[f] + b[f]) (fma), acc = Σ_k x[m, k] · w[f, k] (fp32, one m16n8k16 bf16 MMA chain over
//             k ascending, whatever M or the tile); NVFP4 w = e2m1 · e4m3 (exact in bf16: (e2m1 · 2^-126) · (s · 2^119) =
//             w · 2^-7, α = 128 · weight_scale_2), bf16 w as stored (α = 1, b = 0)
//             epi: bf16 → y = bf16(v) | GELU → h = bf16(v), y = bf16(h ⊙ 0.5 ⊙ (1 + erff(h ⊙ fl(√½))))
//             (F.gelu / ACT2FN["gelu"]: torch's erf GELU in opmath) | GELU-Q (P2935 vis_fc1_q8) → the GELU's y as the
//             MXFP8 activation of the next W8A8 GEMM: per row per 32 features the library's ActMxBc (kernels/gemm
//             gemm_act.cuh mxbc_scale / mxbc_q: amax of |y| from 0, the bit-ceil UE8M0, e4m3 of y · 2^(127 − e)) —
//             the bytes gemm_act_quant writes from the GELU's bf16 rows (same bits, no bf16 rows in memory)
//   pos_ln    p = Σ_{c = 0 … 3} tab[idx_c][d] ⊙ wt_c (fp32, corners in order, a sum left to right), e = bf16(x + bf16(p))
//             (embeddings + pos_embeds.to(bf16)), r = LayerNorm(e; ln_pre, 1e-5): mean = Σ e / 1536, var = Σ (e −
//             mean)² / 1536 (two passes, fp32), y = bf16(fmaf(w, (e − mean) ⊙ rsqrtf(var + 1e-5), b)); idx / wt per row
//             from model/vision.cc (the bilinear lookup of the 32 × 32 table, ij order: the SGLang formula in fp32)
//   add_ln    r = bf16(r + a) when a is given (the residual add), y = LayerNorm(r; w, b, 1e-5) as above;
//             add_ln_q8 (P2936 vis_ln_q8): y as the next W8A8 GEMM's MXFP8 activation (ActMxBc per 32, as above)
//   rope      q (columns 0 … 1535), k (1536 … 3071) of a q ‖ k ‖ v row, per head (96 dims): pair i < 48 = dims (i, i + 48)
//             (rotate_half, NeoX) turned by (c, s) = (cos, sin)[pos][i mod 24] with pos = w + 1 for i < 24, h + 1 for
//             i ≥ 24 (the reference's (width, height) + 1 layout): y_i = bf16(x_i ⊙ c − x_{i+48} ⊙ s), y_{i+48} =
//             bf16(x_{i+48} ⊙ c + x_i ⊙ s) (fp32 math on fp32 cos / sin: Meta muse-inference model.py rotate_interleaved
//             — x1·cos − x2·sin, x1·sin + x2·cos, fp32 for bf16 x — on its interleaved pairs; NeoX here: HF's layout)
//   rope tab  cos / sin [pos][j] = fp32(cos / sin(pos · inv_j)), inv_j = 1 / 10000^(2j / 48), all in double (Meta
//             muse-inference vision/preprocess.h make_2d_rope, the CUDA runtime's host tables; built on the host)
//   attn      vit::attn per sequence: 16 heads × 96, o = softmax(q kᵀ / √96) v, bidirectional — the window layers'
//             sequences are the windows, the full layers' a group's h·w rows (both contiguous in the window order)
//   shuffle   u[l][d·4 + k] = s_k[d], k = 2·ir + ic of the output row's 2 × 2 block (pixel_shuffle: channel-major);
//             image: s_k = n[src_k]; video (pool 2 × 2 first, _pool_video_features): s_k = bf16(((n[a] + n[b]) + n[c] +
//             n[d]) · 0.25) over the 2 × 2 patches of the pooled cell (row-major, fp32)
//   rms       y = bf16(x ⊙ rsqrtf(Σ x² / 6656 + 1e-5)) (perception_emb_norm: RMSNorm without a weight, fp32)
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace vis {

constexpr int kPatchFeat = 1176;   // 2 · 3 · 14 · 14 values a patch row
constexpr int kPatchLd = 1216;     // the patch-embed K padded to the GEMM's 64
constexpr int kDim = 1536, kHeads = 16, kHeadDim = 96, kDepth = 50, kInter = 8960;
constexpr int kQkv = 3 * kDim;     // q ‖ k ‖ v, head-major 96 each
constexpr int kShuf = 4 * kDim;    // 6144: the pixel shuffle's row (out_hidden_size)
constexpr int kProj = 4096;        // projector_hidden_size (adapter fc1 / fc2)
constexpr int kOut = 6656;         // the language model's hidden size (vision_projection)
constexpr int kPosSide = 32;       // pos_emb_height = pos_emb_width: the learned position grid
constexpr int kWin = 32;           // window side in patches (window_size 448 px / patch 14, spatial_merge_size 1)
constexpr int kRopeSlots = 24;     // frequencies a spatial axis (head_dim / 4)
constexpr int kMaxSide = 8192;     // patches a grid side (the processor's most extreme aspect: 2 × 8192)
constexpr int kRopeRows = kMaxSide + 2;  // positions 0 … kMaxSide + 1 (side + 1)
constexpr float kEps = 1e-5f;      // every LayerNorm of the tower (layer_norm_eps) and perception_emb_norm (rms_norm_eps)

// ---- the GEMM (GLM-5.3-Flash vis_gemm) --------------------------------------------------------------------------------
enum WFmt : int { kWBf16 = 0, kWNvfp4 = 1 };
enum Epi : int { kVBf16 = 0, kVGelu = 1, kVGeluQ = 2 };
// A packed weight: features (rows) in n8 tiles T, K in 64-blocks kb; lane l = (g = l >> 2, t = l & 3):
//   nvfp4 codes [N/8][K/64][32 l][8 B]: byte 2s / 2s + 1 = feature 8T + g, k = 64kb + 16s + 2t … +1 / 64kb + 16s + 8 +
//         2t … +1 (low nibble the lower k); scales [N/8][K/64][8 g][4 s] bf16 = e4m3 · 2^119 (exact)
//   bf16  w [N/8][K/64][4 s][32 l][2 regs] bf16x2 (reg 0: feature 8T + g, k 64kb + 16s + 2t, +1; reg 1: k + 8)
//   alpha / bias fp32 [N] (alpha: 128 · weight_scale_2 for nvfp4, 1 for bf16; bias 0 where none)
struct VLin {
  int fmt = kWBf16, n = 0, k = 0;
  uint8_t* w = nullptr;      // device: codes (nvfp4) / bf16 words
  uint8_t* s = nullptr;      // device: nvfp4 scales
  float* alpha = nullptr;    // device [n]
  float* bias = nullptr;     // device [n]
};
size_t vlin_wbytes(int fmt, int n, int k);
size_t vlin_sbytes(int fmt, int n, int k);
// Host-side packing into the layout above. nvfp4: codes [n][k/2], scales e4m3 [n][k/16]; bf16: src [n][k_src] (k_src ≤
// k, zero columns past it).
void vlin_pack_nvfp4(int n, int k, const uint8_t* codes, const uint8_t* scales, uint8_t* w, uint8_t* s);
void vlin_pack_bf16(int n, int k, int k_src, const uint16_t* src, uint8_t* w);
// y [M][ldy] bf16, x [M][ldx] bf16 (ldx ≥ k, multiple of 8). M any. epi kVBf16 / kVGelu.
// w4 (P2937 vis_fc1_w4, nvfp4 weights): the same chains and epilogue in kernels/linear P004's schedule (4 warps × 32
// features × 128 rows a CTA, k32 stages, 2 CTAs an SM, P004's register pipeline) — same bits
void gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, int epi, cudaStream_t s, bool w4 = false);
// GELU-Q (P2935): the GELU output as an MXFP8 activation — q e4m3 [M][ldq] (ldq ≥ n, multiple of 128), qs UE8M0 bytes
// [M][ldq / 32] (kernels/gemm's activation layout: gemm_aq(q, qs, ldq) reads it)
void gemm_q8(const VLin& L, const bf16* x, int ldx, int M, uint8_t* q, int ldq, uint8_t* qs, cudaStream_t s,
             bool w4 = false);

// tests: ms a call of an NVFP4 VLin at M rows by form (tower.cu: 0 k_gemm, 1 k_gemm4 — GELU-Q both)
float bench_gemm(const VLin& L, const bf16* x, int ldx, int M, bf16* y, uint8_t* q, uint8_t* qs, int form, int reps,
                 cudaStream_t s);

// ---- small ops ----------------------------------------------------------------------------------------------------------
// pix [n][1176] bf16 (device, the call's rows in the processor's order), orig [P] (device: window row j → its pix row)
// → x [P][kPatchLd] (zeros past 1176)
void pack(const bf16* pix, const int* orig, int P, bf16* x, cudaStream_t s);
// the same from the processor's bytes (server/media.py: uint8 [n][1176]) and its normalization table fp32 [3][256]
// (device): x[j][f] = bf16(table[c][bytes[orig(j)][f]]), c = (f mod 588) / 196 (the feature's channel)
void pack_bytes(const uint8_t* bytes, const float* table, const int* orig, int P, bf16* x, cudaStream_t s);
// the rope tables (device) [kRopeRows][24] fp32 each (rope tab above: computed on the host, copied; waits for s)
void rope_table(float* cos, float* sin, cudaStream_t s);
// qkv [P][4608] in place; pos [P] (device): (w + 1, h + 1) of each row's patch
// vec (P2938 vis_rope_v): 8 pairs a thread with 16-B loads / stores — the same float operations (same bits)
void rope(bf16* qkv, int P, const short2* pos, const float* cos, const float* sin, cudaStream_t s, bool vec = false);
// x [P][1536] (the patch embedding), idx int4 / wt float4 [P] (device: the 4 corners of each row), tab [1024][1536]
// (position_embedding_table), w / b ln_pre → r [P][1536]
void pos_ln(const bf16* x, const int4* idx, const float4* wt, const bf16* tab, const bf16* w, const bf16* b, bf16* r,
            int P, cudaStream_t s);
// r [P][1536] (in / out; a [P][1536] added first when given), w / b [1536] → y [P][1536]
void add_ln(bf16* r, const bf16* a, const bf16* w, const bf16* b, bf16* y, int P, cudaStream_t s);
// the same with y as an MXFP8 activation (P2936): q e4m3 [P][1536], qs UE8M0 bytes [P][48] (gemm_aq(q, qs, 1536))
void add_ln_q8(bf16* r, const bf16* a, const bf16* w, const bf16* b, uint8_t* q, uint8_t* qs, int P, cudaStream_t s);
// n [P][1536] → u [L][6144]; src (device) [L][4] (image rows) or [L][4][4] (pool: video) window rows
void shuffle(const bf16* n, const int* src, int L, bool pool, bf16* u, cudaStream_t s);
// x [M][6656] → y [M][6656]
void rms(const bf16* x, bf16* y, int M, cudaStream_t s);

// The FITQ form's tower (a pack whose vision linears are FITQ records: model/vision.h): after a FITQ linear's bf16 output
// y [M][ldy] (n columns), in place — b (fp32 of the bf16 bias [n], null: none): y = bf16(y + b) (the quantized linear's
// bias add, as the NVFP4 form's MXFP8 projections: bf16(bf16(v) + e)); gelu: y = bf16(GELU(y)) (the erf GELU above, of
// the bf16 value)
void bias_act(bf16* y, int ldy, const float* b, int M, int n, bool gelu, cudaStream_t s);

// ---- the engine hook (the prompt rows whose input embedding is given) ----------------------------------------------
// e [M][H] bf16: e[rows[i]] = zero ? 0 : src[i] for i < n (rows device int [n], src [n][H]). H a multiple of 8.
void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s);

}  // namespace vis
}  // namespace PLUS_NS
