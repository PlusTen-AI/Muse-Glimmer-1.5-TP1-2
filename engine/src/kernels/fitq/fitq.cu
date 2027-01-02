// fitq.cu — Muse Glimmer 1.5's instance of the common FITQ 2.0 dense library (kernels/fitq/fitq_dense.h), used by the
// FITQ form only (a FITQ 2.0 pack of the BF16 original in paths.weights: model/load_fitq.cc, model/layer_fitq.cc):
// every trunk linear (its own code each) and the head (fq6, no output rotation). Mistral 5 Flash's instance
// (models/mistral-5-flash kernels/fitq/fitq.cu, the verified FITQ engine) without its expert switches. Its switches:
// pdl on (the library's default); dk = P1401 fitq_dk; dk64 = P1404 fitq_dk64; dkf = P1406 fitq_dkf; dk128 = P1407
// fitq_dk128; dcs = P1408 fitq_dcs; dsw = P1409 fitq_dsw; pf8n = P1410 fitq_pf8n; dws = P1411 fitq_dws; dkw = P1420
// fitq_dkw; wseq = P1421 fitq_wseq; gluw = P1422 fitq_gluw; wt64 = P1425
// fitq_wt64; wcq = P1426 fitq_wcq; pf8m / pf8s = P1427 fitq_pf8m; whd = P1430 fitq_whd; wtp = P1450 fitq_wtp;
// serve.toml
// server.fitq_act (cfg.extra["fitq_act"], set once at init by fitq_set_act before the engine loads — lossy forms, the
// common default a16; this model's serve.model.toml sets a8_prefill, the FITQ form decided 12-27: prompt chunks A8,
// decode / verify / draft A16): "a8" = every call A8, "a8_prefill" = the prompt-chunk calls A8 (FitqModel::a8_pf). The
// NVFP4 form never calls the library: the setting is read and not used there. a8_xr on: the A8 operand from FORMAT.md
// §4's fp32 x_rot (the common default is the older xh form, Mistral 5 Flash's).
#include <string>

#include "kernels/fitq/fitq_impl.cuh"
#include "model/load.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
bool g_fitq_a8 = false, g_fitq_a8_pf = false;
std::string g_fitq_act = "a16";
}  // namespace

void fitq_set_act(const std::string& form) {
  if (form != "a16" && form != "a8" && form != "a8_prefill")
    qlog::fail("fitq", "fitq_act \"%s\": a16, a8 or a8_prefill", form.c_str());
  g_fitq_act = form;
  g_fitq_a8 = form == "a8";
  g_fitq_a8_pf = form == "a8_prefill";
}
const std::string& fitq_act() { return g_fitq_act; }

// P4796: the SMs the persistent prompt GEMM leaves to the collectives (C–D 12-28 pf_timeline e2, 8192-row chunk @0,
// medians: 1 SM 1,968 ms · 2 2,011 · 4 2,046 · 8 2,194; none 2,479 in e1)
constexpr int kPfRes = 1;

FitqModel fitq_model() {
  FitqModel m;
  m.pdl = true;
  m.a8 = g_fitq_a8;
  m.a8_pf = g_fitq_a8_pf;
  m.a8_xr = true;  // (the A8 operand from FORMAT.md §4's fp32 x_rot — the form this engine's gate and golden were made with)
  m.dk = patch::on(patch::fitq_dk);
  m.dk64 = patch::on(patch::fitq_dk64);
  m.dkf = patch::on(patch::fitq_dkf);
  m.dk128 = patch::on(patch::fitq_dk128);
  m.dcs = patch::on(patch::fitq_dcs);
  m.dsw = patch::on(patch::fitq_dsw);
  m.pf8n = patch::on(patch::fitq_pf8n);
  m.dws = patch::on(patch::fitq_dws);
  m.dkw = patch::on(patch::fitq_dkw);  // (P1420: TP1's 19968-wide gate / up; TP2's widths ≤ 16384 never read it)
  m.wseq = patch::on(patch::fitq_wseq);  // (P1421)
  m.gluw = patch::on(patch::fitq_gluw);  // (P1422)
  m.wt64 = patch::on(patch::fitq_wt64), m.wcq = patch::on(patch::fitq_wcq);  // (P1425 / P1426)
  m.whd = patch::on(patch::fitq_whd);  // (P1430)
  m.wtp = patch::on(patch::fitq_wtp);  // (P1450)
  // P1434 (common FitqModel::wt_end): gemm_wt's PDL trigger after its epilogue — the calls behind a gemm_wt launch
  // (P1450's next piece, the next member, the verify's next linears) start only once it has read its workspace (Flash's
  // session28 m5f-pdl race: wv / wz rewrote wk's workspace under it; Glimmer shows no symptom — the same pattern latent
  // in its 41–64-row gemm_wt calls)
  m.wt_end = patch::on(patch::fitq_wt_end);
  m.pf8m = m.pf8s = patch::on(patch::fitq_pf8m);  // (P1427: the sums from 1.5 · 2^23 + the stage released in parts)
  m.pf_res = patch::on(patch::fitq_pf_res) ? kPfRes : 0;  // (P4796)
  // P1442: the decode cache from 512 rows (the A8 prompt step's floor, model.cc aq_) — P146's last steps and TP2's
  // sub-2,048-row lanes through gemm8r_k as the 8,192-row chunks' 2,048-row lanes
  if (patch::on(patch::fitq_dc_rows)) m.dc_min_rows = 512;
  return m;
}

}  // namespace PLUS_NS
