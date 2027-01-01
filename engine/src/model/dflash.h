// dflash.h — Muse Glimmer 1.5's drafter: DFlash-2, meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant @29586efd
// (DFlash2DraftModel; config.json: 5 Qwen3-style layers, hidden 6656, GQA 32 / 8 × 128, SwiGLU 19968, RMSNorm eps 1e-5,
// RoPE θ 5e5 neox, every layer "sliding_attention" window 2048 with is_causal false; dflash_config block 16, mask token
// 201818, target_layer_ids 1 13 25 37 49, conv 2 taps group 16, selector rank 256 top 16) on the common drafter library
// (core/drafter.h Markov::kSelector + Config::conv_group + row_window; kernels/dsk dsk + dfl2). Starting point: GLM-5.3's
// DFlash2 wrapper on the same library (git f122f28^ models/glm-5.3/engine/src/model/dflash.{h,cc}; its unit 12-11: drafts
// == the maker's reference walk), the shape changed; the round rule of GLM-5.3-Flash P684 / P809 / P3303 / P3310 as the
// 12-13 drafter rule (model/dfl_len.h).
// Behaviour (the maker's code): vLLM PR #75696 @9a768a06 model_executor/models/qwen3_dflash2.py (the grouped conv, the
// selector, candidates = the top 16 of the target head's logits — no output_multiplier, no softcap in this config) and
// v1/worker/gpu/spec_decode/dflash2/speculator.py (the anchor row + 15 mask rows, drafts from the mask rows, one walk);
// SGLang PR #59492 @871b8b40 models/dflash.py CandidateSelector.sample_path (greedy: argmax, one-hot q; drawn: softmax(S /
// T) over the 16, temperature only) and speculative/dflash_worker_v2.py _selector_sampling_accept (standard speculative
// sampling on those q rows) — the common core/spec accept. Rounding points: Meta muse-inference's (Config::muse_round,
// 12-21: examples/models/muse-glimmer/model/dflash2.py — the conv once in fp32, Σ (base + delta) · x, one bf16 rounding;
// S = unary + bf16(pair) kept fp32; the NVFP4 W4A16 linears' 16-bit weights bf16(e2m1 · fl(e4m3 · weight_scale_2)),
// dflash_loader.py:476-535 + nvfp4_small_m_gemm.py:20-45); the rest at the common kernels' (z-lab's bf16 forward). The
// drafts only propose: the target verifies every one.
//   weights  the checkpoint as stored: q / k / v / o, gate / up / down, fc NVFP4 W4A16 (muse_round: common kernels/linear
//            lin_nvfp4_muse form 1, c = fl(e4m3 · weight_scale_2) — muse reads weight_scale_2 as per_tensor_scale, no
//            global_scale; modelopt: a layer's q, k, v share one global scale and its gate, up another; the scales
//            differ across layers — the context K / V run layer by layer, core/drafter.h); what modelopt excluded
//            (candidate_selector*, *attention_conv*, *mlp_conv*) stays BF16: the convs' kernel_projection and
//            hidden_projection bf16 Lins, the two codebooks bf16 tables; norms and base kernels bf16. world 1:
//            whole; world 2: cut at load (q 16 / kv 4 heads, inter 9984, fc 3328 output rows a rank + a row gather; the
//            convs, hidden_projection, the codebooks whole on both ranks)
//   taps     the target's residual stream after layers 1, 13, 25, 37, 49 (vLLM muse_glimmer.py aux hidden states at layer
//            index + 1; SGLang "before layer i + 1"), bf16, concatenated in that order: [M][5 · 6656], row stride 33280.
//            Context rows: fc → hidden_norm → every layer's k (k_norm, RoPE) / v — no input norm, no conv
//   target   Hooks::embed — the target's NVFP4 embedding rows RAW (bf16(e2m1 · e4m3 · g): no embed_norm — TF muse_glimmer
//            416-418 "Dflash implem needs to embed without the norm", vLLM embed_input_ids × input_embedding_scale 1.0);
//            Hooks::head — this rank's vocabulary part of the target's NVFP4 W4A16 lm_head, fp32 logits RAW (no × 0.196,
//            no 20·tanh(x / 20)): M = 16 · B rows, B ≤ slots (more than 64 rows: the model's head runs them)
//   drafts   15 a round (every mask row), each with its q probability (drawn: the walk's own; greedy, with
//            Switches::lengths: the walk row's softmax at T 1 at its argmax — greedy_conf_rows); the verify rows are
//            chosen by model/dfl_len.h (SpecTarget::lengths) — one rule for every temperature and round size
//   KV       a ring per slot and layer (Caches ring kind): ring_rows() 2176 rows (window + block + 64) × row_bytes().
//            K and V bf16 whatever [model] kv_dtype says (12-21: Meta muse-inference export_dflash.py:399, 1525 keeps the
//            drafter's cache bf16; the target's KV form is the target's only) — world 1 4096 B, world 2 2048 B a row:
//            5 layers → 44.6 MB a slot (world 1), 22.3 MB a slot a rank (world 2)
#pragma once
#include <string>

#include "core/drafter.h"

namespace PLUS_NS {

constexpr int kDflHidden = 6656, kDflVocab = 202048, kDflTargetLayers = 52;
constexpr int kDflLayers = 5, kDflTaps = 5, kDflBlock = 16, kDflDrafts = kDflBlock - 1, kDflMask = 201818;
constexpr int kDflBlockMax = 32;  // P3390 dfl_block32: the block a draft forward runs (the checkpoint's kDflBlock or this)
constexpr int kDflTapLayer[kDflTaps] = {1, 13, 25, 37, 49};  // target layers whose output residual is a tap
// context rows a ctx call at most: a prompt chunk's last ring_rows() (2176: the only rows a later block reads — the
// ring keeps the newest) + one verify step's (≤ 64 a call when the model feeds per step)
constexpr int kDflCtxRows = 2240;
// the tap index of target layer L (−1: none)
constexpr int dfl_tap_index(int L) {
  for (int i = 0; i < kDflTaps; i++)
    if (kDflTapLayer[i] == L) return i;
  return -1;
}

struct Dflash2 {
  struct Init {
    // the assistant checkpoint's model.safetensors (whole; config.json beside it is checked) — serving: MG15_DFLASH2
    // (server/model.py EXTRA_FILES, mounted at /dflash2 with its config.json; patch 3301 dflash2), dev tools: /draft
    std::string file;
    int rank = 0, world = 1;
    PComm* comm = nullptr;  // world > 1
    int slots = 1;          // sequences a draft call at most (block · slots rows a call)
    int block = kDflBlock;  // rows a sequence a draft forward: the checkpoint's 16, or kDflBlockMax (P3390)
    int ctx_rows = kDflCtxRows;
    // not read (12-21): the ring's K / V are bf16 whatever [model] kv_dtype says (muse-inference's drafter cache)
    bool kv_fp8 = false;
    // tests: z-lab's forms (Config::muse_round off — the conv and the selector at its bf16 points, the NVFP4 linears'
    // exact operands with one fp32 scale on the sums)
    bool zlab = false;
  };
  static dsk::Config config();  // the drafter's shape (load checks it against config.json)
  // the checkpoint's config.json beside `file` against config() → mismatch lines (empty: it matches); "" read: missing
  static std::string cfg_check(const std::string& config_json);
  void load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s);
  dsk::Drafter d;
};

}  // namespace PLUS_NS
