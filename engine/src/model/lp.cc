// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Muse Glimmer 1.5's hook on the common pass
// (kernels/lp/lp.h). The head is the step's head op's (layer.cc): lm_head W4A16 NVFP4 through kernels/linear
// (lin_forward_f32, fp32 sums — every row bitwise the decode kernel's at any M) and muse's logit path (the head's
// bf16 value, × 0.196 and 20·tanh(·/20) in fp32: glue logit_softcap) over hidden(), the final norm's rows every step writes for all its rows (prompt
// steps run every row of every layer: no prompt_lp_next); this rank's vocabulary part [vocab_r_ · rank, +vocab_r_)
// (world 1: all of it) — the records' one row gather puts the parts together in rank order. The FITQ form: the pack's
// head through fitq_head (layer.cc, kExl3Dec: A16 whatever server.fitq_act), the same soft cap.
#include <cstdio>
#include <stdexcept>

#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_) {  // (link.py REQUEST_ERRORS: that request ends, the ranks go on)
    char e[160];
    std::snprintf(e, sizeof e, "request error · prompt_lp: rows %d … %zu of the last step's %d", row0,
                  row0 + targets.size(), M_);
    throw std::runtime_error(e);
  }
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    if (W_.fitq) fitq_head(hidden() + size_t(r0) * kHidden, kHidden, n, y, s);  // (the FITQ form: the step's head op's)
    else lin_forward_f32(W_.head, hidden() + size_t(r0) * kHidden, y, n, s);
    logit_softcap(y, n, vocab_r_, c_.rank * vocab_r_, kVocab, s);
  }, row0, targets, top, s_);
}

// *opt* logit_bias / tok_lp / tok_lp_out (kernels/lp/tok_lp.h): the logit rows step() leaves (the softcapped head
// rows — the model's logits), LOG's full rows or (P812) LOGP's parts; tail in step(). The drafter's rows: never there.
TokLp& Engine::tok_lp() {
  if (!tl_) tl_ = std::make_unique<TokLp>(c_.slots, c_.logit_rows, kVocab, vocab_r_, c_.rank * vocab_r_);
  return *tl_;
}

LpOut Engine::tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top) {
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, vocab_r_, c_.rank * vocab_r_);
  return tok_lp().records(*lp_, rows, targets, top, s_);
}

}  // namespace PLUS_NS
