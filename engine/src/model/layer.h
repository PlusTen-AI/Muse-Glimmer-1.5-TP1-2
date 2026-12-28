// layer.h — the step's activation buffers of Muse Glimmer 1.5 on this rank and their program buffer ids (model.h has the
// forward; layer.cc the op table on core/program; the weights: model/load.h LayerW).
#pragma once
#include "model/model.h"

namespace PLUS_NS {

constexpr int kFq = kHidden / 2, kFqs = kHidden / 16;  // the FFN input's NVFP4 bytes a row: codes 3328 · scales 416

// [max_rows + kRowSlack][…] each (row bytes in the comments; world 1 / world 2)
struct Engine::Bufs {
  float2* CS;            // the step's RoPE table [64] (cos, sin) 512 B
  bf16* E;               // the embedding rows 13 KiB (this rank's vocabulary part, then the all-reduce; media rows)
  bf16* H;               // the residual stream 13 KiB (in place at every boundary)
  bf16* X;               // the next projection's input 13 KiB: input_layernorm / pre-FFN norm rows; after the last
                         // layer the final norm's rows (the head's input)
  bf16* QKVG;            // q ‖ k ‖ v ‖ gate [8704 / 4352] (q normed in place by the attention's prep)
  bf16* Y;               // the attention output (σ(gate) applied) [4096 / 2048] — o_proj's input
  bf16* PART;            // o_proj's output 13 KiB (a partial, then its all-reduce)
  uint8_t *FQ, *FQS;     // x's NVFP4 bytes for gate ‖ up: codes 3328 · ue4m3 scales 416 (P4733: written by attn.out)
  uint8_t *HQ, *HS;      // the SwiGLU rows' NVFP4 bytes for down: codes [9984 / 4992] · scales [1248 / 624]
  uint8_t *XQ, *XQS;     // P4734 proj_mx8 (null when off at load): a prompt projection's MXFP8 activation, private to
                         // the op's call (q‖k‖v‖gate's x, o's y): e4m3 [6656] · ue8m0 [208] a row
  bf16* Z;               // down's output 13 KiB (a partial, then its all-reduce)
  bf16* TAP;             // the drafter's taps [5][6656] 65 KiB: h after layers 1, 13, 25, 37, 49 (null: no drafter)
  bf16* HR;              // the logit rows' x [logit_rows][6656]
  float *LOGP, *LOG;     // this rank's vocabulary part [logit_rows][101024] (world 2; null at world 1) · [logit_rows][202048]
  // the FITQ form (null in the NVFP4 form, whose FQ / FQS / HQ / HS / XQ / XQS are null in the FITQ form): gate's and
  // up's fp32 rows [9984 / 19968] each (SwiGLU reads the fp32 halves, as muse's fused gate ‖ up), SwiGLU's bf16 rows
  // [same] (down's input)
  float *FG, *FU;
  bf16* FA;
  bf16* XF = nullptr;    // (the FITQ form) the final norm's rows 13 KiB — the head's and hidden()'s input (P4797: X's rows
                         // may be A8 operand rows to the last layer)
  // program buffer ids
  int bCS, bE, bH, bX, bQKVG, bY, bPART, bFQ, bFQS, bHQ, bZ, bTAP, bHEAD, bGLOB, bRING;
  int bFA = -1, bXF = -1;  // (the FITQ form)
};

}  // namespace PLUS_NS
