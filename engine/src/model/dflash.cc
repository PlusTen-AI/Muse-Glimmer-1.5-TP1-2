// dflash.cc — Muse Glimmer 1.5's DFlash-2 drafter on the common library (contract: dflash.h, core/drafter.h). From
// GLM-5.3's wrapper (git f122f28^ models/glm-5.3/engine/src/model/dflash.cc): the shape and the config check changed.
#include "model/dflash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

dsk::Config Dflash2::config() {
  dsk::Config c;
  c.kind = dsk::Backbone::kQwen3, c.markov = dsk::Markov::kSelector;
  c.hidden = kDflHidden, c.layers = kDflLayers, c.qheads = 32, c.kvheads = 8, c.inter = 19968;
  c.block = kDflBlock, c.anchor_first = false;             // the anchor row + 15 mask rows: drafts from the mask rows
  c.causal = false, c.window = 2048, c.row_window = true;  // is_causal false, sliding_window 2048 (|kp − p_row| < 2048)
  c.ntaps = kDflTaps, c.vocab = kDflVocab, c.vocab_real = kDflVocab, c.mask_token = kDflMask;
  c.mrank = 256, c.sel_topk = 16, c.conv_group = 16;
  c.confidence = false, c.draw_trunc = false;  // draws at the temperature only (the maker's selector walk)
  c.eps = 1e-5f, c.theta = 5e5f;
  // Meta muse-inference's forms (the official reference): the conv and the selector at its rounding points
  // (model/dflash2.py: the conv's fp32 coefficients and taps rounded once, S = unary.float() + pair.float() kept fp32)
  // and its 16-bit decode of the NVFP4 W4A16 linears — dflash_loader.py:476-535 per_tensor_scale = weight_scale_2, no
  // global_scale; nvfp4_small_m_gemm.py:20-45: w = bf16(fl(e2m1 · fl(e4m3 · weight_scale_2))), the sums not scaled
  c.muse_round = true;
  return c;
}

namespace {
// "key": <number> of a JSON text (the first occurrence; NaN when missing)
double num(const std::string& j, const std::string& key) {
  const size_t a = j.find("\"" + key + "\"");
  if (a == std::string::npos) return NAN;
  const size_t c = j.find(':', a);
  return c == std::string::npos ? NAN : std::strtod(j.c_str() + c + 1, nullptr);
}
// "key": <literal> (true / false / null …) of a JSON text, "" when missing
std::string lit(const std::string& j, const std::string& key) {
  const size_t a = j.find("\"" + key + "\"");
  if (a == std::string::npos) return "";
  size_t c = j.find(':', a);
  if (c == std::string::npos) return "";
  c = j.find_first_not_of(" \t\r\n", c + 1);
  const size_t e = j.find_first_of(",}\n", c);
  return c == std::string::npos ? "" : j.substr(c, e - c);
}
}  // namespace

std::string Dflash2::cfg_check(const std::string& j) {
  if (j.empty()) return "config.json missing";
  const dsk::Config c = config();
  const struct {
    const char* k;
    double v;
  } want[] = {{"hidden_size", double(c.hidden)},         {"num_hidden_layers", double(c.layers)},
              {"num_attention_heads", double(c.qheads)}, {"num_key_value_heads", double(c.kvheads)},
              {"intermediate_size", double(c.inter)},    {"head_dim", 128.0},
              {"block_size", double(c.block)},           {"sliding_window", double(c.window)},
              {"vocab_size", double(c.vocab)},           {"selector_rank", double(c.mrank)},
              {"selector_top_k", double(c.sel_topk)},    {"conv_group_size", double(c.conv_group)},
              {"conv_kernel_size", 2.0},                 {"mask_token_id", double(c.mask_token)},
              {"rope_theta", double(c.theta)},           {"num_target_layers", double(kDflTargetLayers)}};
  std::string bad;
  char b[160];
  for (const auto& w : want)
    if (!(num(j, w.k) == w.v)) std::snprintf(b, sizeof b, "%s %g (built for %g); ", w.k, num(j, w.k), w.v), bad += b;
  if (!(std::fabs(num(j, "rms_norm_eps") - double(c.eps)) < 1e-12))
    std::snprintf(b, sizeof b, "rms_norm_eps %g (built for %g); ", num(j, "rms_norm_eps"), double(c.eps)), bad += b;
  if (j.find("\"DFlash2DraftModel\"") == std::string::npos) bad += "architectures: not DFlash2DraftModel; ";
  if (lit(j, "is_causal") != "false") bad += "is_causal not false; ";
  // the identity draft transforms (absent = identity): vLLM qwen3_dflash2.py output_multiplier / final_logit_softcapping
  // on the candidates, input_embedding_scale on the embedding
  for (const char* k : {"output_multiplier", "input_embedding_scale"})
    if (!std::isnan(num(j, k)) && num(j, k) != 1.0)
      std::snprintf(b, sizeof b, "%s %g (built for 1); ", k, num(j, k)), bad += b;
  if (!std::isnan(num(j, "final_logit_softcapping")) && num(j, "final_logit_softcapping") > 0)
    bad += "final_logit_softcapping set (built for none); ";
  // target_layer_ids in order
  size_t a = j.find("\"target_layer_ids\"");
  a = a == std::string::npos ? a : j.find('[', a);
  for (int i = 0; i < kDflTaps; i++) {
    const long v = a == std::string::npos ? -1 : std::strtol(j.c_str() + a + 1, nullptr, 10);
    if (v != kDflTapLayer[i]) {
      std::snprintf(b, sizeof b, "target_layer_ids[%d] %ld (built for %d); ", i, v, kDflTapLayer[i]), bad += b;
      break;
    }
    a = j.find(',', a + 1);
  }
  return bad;
}

void Dflash2::load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s) {
  dsk::Config c = config();
  if (in.zlab) c.muse_round = false;
  const size_t sl = in.file.rfind('/');
  const std::string dir = sl == std::string::npos ? "." : in.file.substr(0, sl);
  std::string j;
  {
    std::ifstream f(dir + "/config.json");
    if (f) {
      std::stringstream ss;
      ss << f.rdbuf();
      j = ss.str();
    }
  }
  const std::string bad = cfg_check(j);
  if (!bad.empty()) qlog::fail("dflash", "%s/config.json: %s", dir.c_str(), bad.c_str());
  // P3390: the forward's block (the checkpoint's block_size checked above; the same weights over more mask rows)
  if (in.block != kDflBlock && in.block != kDflBlockMax) qlog::fail("dflash", "block %d (%d or %d)", in.block, kDflBlock, kDflBlockMax);
  c.block = in.block;
  dsk::Drafter::Init di;
  di.cfg = c, di.rank = in.rank, di.world = in.world, di.comm = in.comm, di.slots = in.slots;
  di.max_rows = std::max(64, c.block * in.slots);
  // K and V bf16 whatever [model] kv_dtype says (Init::kv_fp8 is not read): Meta muse-inference keeps the DFlash-2
  // drafter's cache bf16 (export_dflash.py:399, 1525 — the target's NVFP4 / bf16 KV form is the target's only)
  di.ctx_rows = in.ctx_rows, di.k_fp8 = false, di.v_fp8 = false;
  di.pre_cut = false;                                                // the whole file: each rank cuts its part
  // P3340 dfl_whole_m: every linear at its call's whole M (block rows 16 · B, context rows) — one weight read a call,
  // the same bits as the 64-row passes
  di.whole_m = patch::on(patch::dfl_whole_m);
  // P3350 dfl_conv4: the convs' bf16 kernel_projection (222 MB a pass on every rank) as a 4-bit draft copy (62 MB)
  di.conv_w4 = patch::on(patch::dfl_conv4);
  d.load(di, dsk::st_source(in.file), hooks, s);
}

}  // namespace PLUS_NS
