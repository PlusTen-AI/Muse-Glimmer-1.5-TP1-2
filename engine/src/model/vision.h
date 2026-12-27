// vision.h — Muse Glimmer 1.5's vision path (perception encoder ViT 50 × 1536 → pixel shuffle → adapter → projection →
// perception_emb_norm) on the rank that holds it: TP2 rank 0 only (the table's model.vision_tower.*, vision_adapter.*,
// vision_projection.* `own:0` — or `rep`: the same code on a rank where the tower is present), TP1 rank 0. A rank
// without it (present() false) writes zeros into the given rows where the summed embedding takes them (put_rows zero).
// Behaviour = Meta's SGLang PR #59492 @871b8b40 models/muse_glimmer.py (MuseGlimmerVisionModel._forward_chunk,
// MuseGlimmerVisionAdapter, MuseGlimmerForConditionalGeneration.get_image_feature / get_video_feature); formats as the
// checkpoint labels them; kernels/vision/tower.h has each op's float operations:
//
//   x      = the processor's bf16 patch rows [P][1176] (server/media.py: (x/255 − 0.5)/0.5 → bf16, (temporal 2, c, py,
//            px); images t = 1, the frame repeated to the temporal patch; videos t groups), in the window order
//   r      = LayerNorm(bf16(x · Wpatchᵀ) + bf16(bilinear(pos_table)); ln_pre)         no bias; 32 × 32 grid, ij order
//   50 ×   n = LayerNorm(r; norm1)
//          q ‖ k ‖ v = bf16(bf16(n · Wqkvᵀ) + b)        MXFP8 W8A8 (kernels/gemm kGemmMxfp8A8, kEpiAdd)
//          q, k = rope2d(q, k)                           16 heads × 96, NeoX pairs (i, i + 48): w + 1 / h + 1 halves
//          r = bf16(r + bf16(bf16(attn(q, k, v) · Woᵀ) + b))   window layers (37): per 32 × 32 window; full (13): per
//                                                        image / video group (vit::attn, scale 96^-½)
//          n = LayerNorm(r; norm2);  r = bf16(r + fc2(gelu(fc1(n))))   fc1 W4A16 NVFP4 + bias, fc2 MXFP8 W8A8 + bias
//   n      = LayerNorm(r; ln_post)
//   u      = shuffle2x2(video ? pool2x2_fp32(n) : n)    [L][6144], channel-major
//   out    = RMSNorm(bf16(gelu(bf16(gelu(bf16(u · W1ᵀ))) · W2ᵀ)) · Wprojᵀ)   [L][6656], bf16 weights, no biases,
//                                                        RMSNorm without a weight (1e-5)
// out() rows of item i = [out_offset(i), + L_i): image L = h·w / 4, video L = t·h·w / 16 (per group (h/4)·(w/4)), in
// the order of the item's `<|patch|>` / `<|video|>` tokens (groups in order, each group's 2 × 2 blocks row-major).
// These rows replace the token rows of the language model's input AFTER its embedding norm (they are not normed again:
// transformers modeling_muse_glimmer.py:885 masked_scatter onto the normed embeddings, vLLM :1878).
//
// The FITQ form (12-27, model/load.h): the pack keeps the BF16 original's tower exact (FITQ --vision exact), so the
// tower runs it as stored: q ‖ k ‖ v, proj, fc1, fc2 bf16 weights with their bias in tower.h's GEMM (vis::gemm kWBf16:
// one fp32 MMA chain, y = bf16(acc + b) — one rounding, as a bf16 nn.Linear with its bias; fc1 then GELU as above) —
// the rest of the path unchanged; the form is read from the checkpoint (q_proj's dtype BF16); P2935 / P2936 / P2937 /
// P2940 (MXFP8 operands / NVFP4 weights) do not apply there. A pack whose tower linears are FITQ records (e.g. fq6,
// rot_out 1 — q / k / v / proj / fc1 / fc2, the adapter's fc1 / fc2, the projection; the form read from the table: a
// q_proj .streams row): each through the common FITQ library at the prompt-chunk kind (kExl3Prefill: A8 under
// server.fitq_act a8_prefill / a8, as the prompt rows), bf16 out, then the bias in bf16 (tower.h bias_act: bf16(y + b),
// the NVFP4 form's quantized projections' rounding) and fc1's / the adapter's GELU of the bf16 value; the biases, norms,
// patch embedding and position table BF16 as stored.
//
// Memory: weights (1.6 GiB: MXFP8 packed by kernels/gemm, NVFP4 / bf16 by tower.h's packing; the FITQ form's bf16 tower
// 3.6 GiB) and buffers of its own
// (out [kMaxOut][6656], the staging rows, the rope tables, the row maps, two GemmWs); the call's activations (≤
// kMaxPatches tower rows) in the engine's prefill activations when given as donors (free between steps), what does not
// fit there in buffers of its own. Nothing grows after construction.
#pragma once
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/gemm/gemm.h"
#include "kernels/vision/tower.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {

// one item of an encode call: the processor's patch rows (host, [t·h·w][1176], row-major t, h, w — not in merge-block
// order; a patch (temporal 2, c 3, 14, 14)) as bytes (server/media.py: uint8, normalized here by the table set_norm sets)
// or as bf16 (pix; e.g. the reference's), its grid. Items of one call may mix the two.
struct VisItem {
  const uint8_t* bytes = nullptr;  // either this
  const uint16_t* pix = nullptr;   // or this (bf16 bits)
  int t = 1, h = 0, w = 0;  // image: t 1, h and w even; video: t groups, h and w multiples of 4 (pool 2 · merge 2)
  bool video = false;
};

class Vision {
 public:
  static constexpr int kMaxPatches = 16384;            // tower rows a call (the official chunk: SGLang :827; the largest
                                                       // image: 4096 tokens = 16384 patches)
  static constexpr int kMaxOut = kMaxPatches / 4;      // output rows a call
  static constexpr int kMaxItems = 64;                 // items a call
  static constexpr int kMlpRows = 4096;                // rows a pass of the tower MLP (its fc1 output buffer)
  struct Init {
    const Weights* w = nullptr;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                              // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;    // device memory free between steps (the engine's activations)
  };
  static bool present(const Weights& w);  // the table places model.vision_tower.* on this rank (else no tower)
  // groups of an h × w video a call takes (the caller splits a longer video at group boundaries: the same bits — every
  // op is row-wise or per sequence)
  static int groups_per_call(int h, int w) { return std::max(1, kMaxPatches / std::max(1, h * w)); }
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // items (host rows, read before it returns) → out() [Σ L_i][6656]. Throws std::invalid_argument for a call it does not
  // take (a grid not as above, more than kMaxPatches patches or kMaxItems items). Synchronizes the stream before it
  // returns.
  void encode(const std::vector<VisItem>& items);
  // the processor's normalization for byte rows (fp32 [3][256], host): the constructor sets (v − 127.5) / 127.5 for
  // every channel (server/media.py norm_table: transformers' fused rescale-normalize; its bf16 = SGLang's (v/255 −
  // 0.5)/0.5 for every byte)
  void set_norm(const float* table);
  const std::vector<float>& norm_host() const { return norm_h_; }
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  int out_offset(int i) const { return off_.at(size_t(i)); }  // item i's first out() row (the last encode)
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16), the per-patch ones in the window order: "patch" (patch
  // embedding) [P][1536], "embed" (ln_pre out), "block<i>" (the residual after block i, 0 … 49), "post" (ln_post out)
  // [P][1536], "shuffled" [L][6144], "adapter" (adapter out) [L][4096], "proj" [L][6656], "out" [L][6656]; and the
  // window order of the last call (orig[j] = the processor row of window row j)
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;
  const std::vector<int>& window_order() const { return orig_h_; }
  const float* rope_cos() const { return cos_; }  // [kRopeRows][24] fp32 (device)
  const float* rope_sin() const { return sin_; }
  // tests: the GPU time of each stage of the encodes while on (a cudaEvent recorded on the stream between stages; the
  // work and its order unchanged), summed over those encodes — (stage, ms) in first-seen order; "host maps": the host's
  // row maps before the first upload (wall). set_prof(true) clears the sums.
  void set_prof(bool on);
  // tests: ms a call of block 0's fc1 (the call's buffers: N rows in, the fc1 rows / fc2's activation out) at M ≤
  // kMlpRows rows by vis::bench_gemm form (0 k_gemm, 1 k_gemm4)
  float bench_fc1(int form, int M, int reps);
  const std::vector<std::pair<std::string, double>>& prof() const { return prof_acc_; }

 private:
  struct Block {
    GemmLin qkv, proj, fc2;
    vis::VLin fc1;                 // NVFP4 (the checkpoint) or bf16 with its bias (the FITQ form)
    vis::VLin qkv16, proj16, fc216;  // the FITQ form: bf16 with their biases (empty in the checkpoint's form)
    FitqLin fq[6];                 // a FITQ tower: q, k, v, proj, fc1, fc2 (empty otherwise)
    const float *bq32 = nullptr, *bp32 = nullptr, *b1_32 = nullptr, *b2_32 = nullptr;  // their biases fp32 of bf16
                                   // (q ‖ k ‖ v [4608], proj, fc1, fc2)
    const bf16 *n1w = nullptr, *n1b = nullptr, *n2w = nullptr, *n2b = nullptr, *qkv_b = nullptr, *proj_b = nullptr,
               *fc2_b = nullptr;
  };
  cudaStream_t s_ = nullptr;
  int stage_rows_ = 0;
  size_t wbytes_ = 0, obytes_ = 0;
  std::vector<void*> allocs_;
  vis::VLin patch_, a1_, a2_, prj_;
  std::vector<Block> B_;
  const bf16 *pos_tab_ = nullptr, *pre_w_ = nullptr, *pre_b_ = nullptr, *post_w_ = nullptr, *post_b_ = nullptr;
  float *cos_ = nullptr, *sin_ = nullptr;
  std::vector<float> norm_h_;
  float* norm_ = nullptr;
  GemmWs ws_att_, ws_fc2_;
  // the call's buffers (donors or own)
  bf16 *R_ = nullptr, *A_ = nullptr, *N_ = nullptr, *Q3_ = nullptr, *H_ = nullptr;
  // persistent: the row maps, the attention tiles, the output, the staging rows
  int* orig_ = nullptr;
  int4* pidx_ = nullptr;
  float4* pwt_ = nullptr;
  short2* pos_ = nullptr;
  int* shuf_ = nullptr;
  int *tiles_full_ = nullptr, *tiles_win_ = nullptr;
  bf16 *out_ = nullptr, *stage_ = nullptr;
  int out_n_ = 0;
  std::vector<int> off_, orig_h_;
  bool taps_on_ = false;
  struct Tap {
    bf16* d = nullptr;
    size_t cap = 0;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;
  bool prof_on_ = false;
  std::vector<cudaEvent_t> ev_;
  std::vector<const char*> ev_name_;
  size_t ev_n_ = 0;
  std::vector<std::pair<std::string, double>> prof_acc_;
  void mark(const char* stage);  // (prof) the stream's work since the previous mark is `stage`
  void prof_add(const std::string& stage, double ms);

  void* own(size_t bytes);
  void* wdev(const void* host, size_t bytes);  // a weight → device
  const bf16* vec(const Weights& W, const std::string& name, size_t elems);  // a bf16 vector → device
  vis::VLin bf16_lin(const Weights& W, const std::string& name, int n, int k, int k_pad);
  // the FITQ form: bf16 weights [n_i][k] concatenated along n with their bf16 biases (names: <pre>.weight / .bias)
  vis::VLin bf16_lin_b(const Weights& W, const std::vector<std::string>& pre, int n_each, int k);
  bool bf_ = false;  // the FITQ form's bf16 tower
  bool fq_ = false;  // a FITQ tower (FITQ linears: Block::fq, fa1_ / fa2_ / fprj_)
  FitqLin fa1_, fa2_, fprj_;
  void* fws_ = nullptr;  // the FITQ calls' workspace (the largest call's at construction)
  const float* vec32(const Weights& W, const std::string& name, size_t elems);  // a bf16 vector → fp32 on the device
  // a FITQ tower's position table (a FITQ record [1024][1536], rot_out 1): its values as FITQ's reader gives them
  // (HxFile.weight: W~ = ((q − c) · unit) · s_row in fp32, W = W~ · blockdiag(H128 / √128) · diag(σ_in) in fp64,
  // rounded once to fp32) then bf16 — the table the tower reads, on the device
  const bf16* pos_table_fitq(const Weights& W, const std::string& key);
  vis::VLin nvfp4_lin(const Weights& W, const std::string& pre, int n, int k);  // pre.weight / weight_scale / _2 / bias
  void tap(const std::string& name, const bf16* src, long rows, long cols);
};

}  // namespace PLUS_NS
