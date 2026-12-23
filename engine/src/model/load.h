// load.h — Muse Glimmer 1.5's text-model weights on this rank: the tensor table's placement (tools/tensor_table.py
// --world 1|2) in the forms the kernels take (docs/model.md "Precision"). The engine calls load_model() once at start;
// everything is allocated there and nothing later (no growth while serving). The page cache of the shards is dropped by
// the caller (weights_done) after its own reads (the vision tower, the drafter).
// Global scales (Meta muse-inference's converter, MU loaders/convert_hf_checkpoint.py:433-485 — load.cc muse_scale): a
// group = the linears sharing one weight_scale_2 ws2; amax = bf16(fl(ws2 · 2688)) (ws2 within 8 ulps of fl(amax /
// 2688), else the start fails), gs = fl(fl(1 / amax) · 2688), pts = fl(amax / 2688).
//   W4A16 NVFP4 (Lin, kernels/linear lin_load_nvfp4 — the stored codes, e4m3 block scales and one global scale; this
//     rank's rows concatenated along n — then lin_nvfp4_muse(L, gs, div): muse's 16-bit decode, each weight
//     bf16(fl(e2m1 · fl(e4m3 / gs))), the sums not scaled): attention [q ‖ k ‖ v ‖ gate] (world 2: 2048 + 128 + 128 +
//     2048 rows, world 1 4096 + 256 + 256 + 4096; the checkpoint shares one weight_scale_2 across the four — checked
//     here, as the QAT spec says), o_proj (the rank's K columns: a partial at world 2), lm_head (the rank's vocabulary
//     rows, fp32 sums — the logit path rounds them to bf16)
//   W4A4 NVFP4 (GemmLin kGemmNv4A4: the common format library's packing — kernels/gemm gemm_upload of the checkpoint's
//     U8 weight + F8_E4M3 weight_scale + weight_scale_2 + input_scale): gate ‖ up fused along n (glu 1: the rank's
//     gate rows, then its up rows), down (the rank's K columns at world 2); gs = fl(1 / input_scale) and rgs = fl(1 /
//     gs) (gemm_upload's), then muse's arithmetic: α = fl(rgs · pts) (CB nvfp4_quantized_gemm.py _global_scale),
//     GemmLin::os_div (the quantizer's os = gs / e4m3) and, gate ‖ up, GemmLin::glu_f32 (SwiGLU on the fp32 halves)
//     (S3: gemm_upload in place of the stored-layout Fp4A4 + LoadOpts::a4 hook — glim-s2a §8)
//   embedding (Fp4Rows: the rank's vocabulary rows' codes + scale bytes + g = the group's gs; the gather dequantizes
//     bf16(e2m1 · fl(e4m3 / gs)), muse's _embedding with DIV_PTS; then the weightless embed_norm)
//   norms: the 4 a layer as fp32 of bf16(1 + w) (muse's gain, convert_hf_checkpoint.py:301-308), the final one fp32 w
//     as stored (its weight is the scale itself; kernels/glue post_add_norm takes fp32 weights)
// Not here: the vision tower (rank 0, its own loader), the DFlash-2 drafter (core/drafter.h reads its file).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

// the NVFP4 embedding rows of this rank (world 2: the vocabulary half [row0, row0 + rows))
struct Fp4Rows {
  int rows = 0, row0 = 0, k = 0;
  uint8_t* codes = nullptr;      // [rows][k / 2]
  uint8_t* scales = nullptr;     // [rows][k / 16] e4m3 bytes
  float g = 1.f;                 // the embedding's global scale gs (muse: the gather divides by it)
};
struct LayerW {
  bool global = false;           // G: full attention, NoPE · S: window 2048, RoPE (consts.h kLayerKind)
  float *n_in = nullptr, *n_pa = nullptr, *n_pf = nullptr, *n_pff = nullptr;  // bf16(1 + w) fp32 [kHidden]: input,
                                 // post-attention (ε 1e-8), pre-FFN, post-FFN (ε 1e-8)
  Lin qkvg, o;                   // W4A16
  GemmLin qkvg8, o8;             // P4734 proj_mx8 (set at load): qkvg / o converted to MXFP8 for prompt chunks
                                 // (kernels/gemm/mx8pf.h mx8pf_pack; empty when off)
  GemmLin gu, down;              // W4A4 (kGemmNv4A4: gu glu 1 [gate ‖ up], α both halves, gs / rgs, os_div, glu_f32)
  // [model] ablit (load_ablit; null: off): the writers' unit v fp32 [kHidden] (device) and strengths — o_proj's
  // (the attention boundary) and down_proj's (the FFN boundary); kernels/glue post_add_norm applies a ← a − s·v·(vᵀa)
  const float *ab_pa = nullptr, *ab_pff = nullptr;
  float ab_s_pa = 0.f, ab_s_pff = 0.f;
};
struct ModelW {
  std::vector<LayerW> L;         // kLayers
  Fp4Rows embed;
  Lin head;                      // lm_head: the rank's vocabulary rows
  float* norm = nullptr;         // final norm [kHidden] fp32 (weight as is: no 1 +)
  int world = 2, rank = 0;
  size_t bytes = 0;              // device bytes this loader allocated (Lin padding included)
  float* ablit = nullptr;        // load_ablit's one allocation [kLayers][2][kHidden] (the LayerW ab_* point into it)
};
ModelW load_model(const Weights& W);
// [model] ablit: OpenUncensored's refusal edit (Muse-Glimmer-1.5-30B-Uncensored's abliteration_edit.safetensors, W' =
// (I − s v vᵀ) W on o_proj and down_proj of every layer) applied at run time to the NVFP4 checkpoint's branch outputs,
// the weights untouched (their card: "Meta's own NVFP4 checkpoint, unchanged, with this edit applied in the forward
// pass"). From the file: V.layers.<l>.<attn|mlp>.V F32 [6656, 1] (unit) and .s F32 [1], l = 0 … 51 — every one present
// and nothing else under V. (the file's direction / gain / layers.* entries are not read). Read through core/drafter.h
// StFile (core/weights weights_read: cluster.weights_on too). Fails on a missing or misshapen entry, a v not of unit
// length (|‖v‖ − 1| > 1e-4), an s outside (0, 2].
void load_ablit(ModelW& M, const std::string& path);
void free_model(ModelW& M);  // every device allocation of load_model and load_ablit

}  // namespace PLUS_NS
