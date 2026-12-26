// consts.h — Muse Glimmer 1.5's part of core/common.h (included at its end): config.json's numbers (text_config, the
// DFlash-2 assistant's dflash_config) that the step assembly and the loader need — model/load.cc checks the tensors
// against them. Formats (docs/model.md "Precision"; arithmetic Meta muse-inference's SM120 NVFP4 path, model/load.cc):
// FFN gate / up / down NVFP4 W4A4 (static input_scale: activations e2m1 + e4m3 per 16 with gs = 1 / input_scale and os
// = gs / e4m3, mxf4nvf4 MMA, α = fl(1 / gs) · per_tensor_scale, SwiGLU on the fp32 halves); attention q / k / v / gate /
// o, lm_head W4A16 NVFP4 (bf16 activations, 16-bit weights bf16(e2m1 · fl(e4m3 / gs)), the sums not scaled; lm_head fp32
// sums, the logit path rounds them to bf16 as muse's head; prompt rows' q‖k‖v‖gate / o on MXFP8); embedding NVFP4
// gather bf16(e2m1 · fl(e4m3 / gs)); norms bf16 weights (the 4 a layer as fp32 of bf16(1 + w): muse's gain); vision q /
// k / v / proj / fc2 MXFP8 W8A8, fc1 W4A16 NVFP4 (the checkpoint's); KV: S layers bf16, G layers [model] kv_dtype fp8
// (e4m3, unit scale; the default) | nvfp4 (muse's, unit global scale) | bf16.
#pragma once

constexpr int kHidden = 6656;                        // hidden_size
constexpr int kLayers = 52;                          // num_hidden_layers: [S S S G] × 13
constexpr int kQHeads = 32, kKvHeads = 2, kHeadDim = 128;   // GQA 16:1
constexpr int kFfn = 19968;                          // intermediate_size (SwiGLU)
constexpr int kVocab = 202048;                       // 200,000 BPE + 2,048 special
constexpr int kWindow = 2048;                        // sliding_window: S-layer keys j ∈ [i − 2047, i]
constexpr float kNormEps = 1e-5f;                    // rms_norm_eps (input / pre-FFN norms, qk-norm, embed / final norm)
constexpr float kPostNormEps = 1e-8f;                // post_norm_eps (post-attention / post-FFN norms)
constexpr float kRopeTheta = 500000.f;               // S layers only (neox halves); G layers NoPE
constexpr float kQkScaleFactor = 3.87f;              // q × 3.87f after the qk-norm (muse scale_query), SDPA at 128^-½
constexpr float kLogitMul = 0.19611613513818404f;    // output_multiplier, then kLogitCap · tanh(x / kLogitCap)
constexpr float kLogitCap = 20.f;                    // final_logit_softcapping
constexpr int kBos = 200000, kEos = 200001, kEom = 200007, kEot = 200008, kPad = 200018;
constexpr int kImageTok = 200092, kVideoTok = 200091;   // <|patch|>, <|video|> (rows replaced by the vision tower's)
// layer kinds (config.json layer_types / layer_rope_theta): 'S' sliding window + RoPE, 'G' global NoPE
constexpr const char* kLayerKind = "SSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSGSSSG";
inline bool is_global(int l) { return kLayerKind[l] == 'G'; }
// the DFlash-2 assistant (its config.json, dflash_config)
constexpr int kDraftLayers = 5, kDraftQHeads = 32, kDraftKvHeads = 8, kDraftFfn = 19968;
constexpr int kDraftBlock = 16;                      // anchor + 15 masks (the official num_speculative_tokens 15)
constexpr int kDraftMask = 201818;                   // mask_token_id
constexpr int kDraftTaps[5] = {1, 13, 25, 37, 49};   // target_layer_ids: the residual after these layers
constexpr int kDraftConvTaps = 2, kDraftConvGroup = 16;  // conv_kernel_size, conv_group_size (416 groups)
constexpr int kDraftRank = 256, kDraftTopK = 16;     // selector_rank, selector_top_k
constexpr int kDraftWindow = 2048;                   // non-causal window: |i − j| ≤ 2047
