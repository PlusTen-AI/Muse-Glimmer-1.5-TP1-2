// gemm.cu — Muse Glimmer 1.5's build of the format GEMM library (common kernels/gemm, contract gemm.h): NVFP4 W4A4
// (kGemmNv4A4, PLUS_GEMM_NV4: the dense FFN's gate‖up and down — the checkpoint's `NVFP4` label with a static
// input_scale, boss decision D2) and MXFP8 W8A8 for the vision tower's attention projections and mlp.fc2 (the
// checkpoint's MXFP8 [1, 32] layers) with the activation rule SGLang uses there (FlashInfer mxfp8_quantize: the
// bit-ceil UE8M0 scale — the library's ActMxBc, PLUS_GEMM_MXBC; glim-s1's reference mx8, Mistral 5 Nano's verified
// rule, glim-s2e's tower test), fp8b built with it (PLUS_GEMM_FB, unused). No SwiGLU clamp (config.json has none, the
// tower has none). The library's schedule switches at their defaults (the forms GLM measured: P1015 / P1101 / P1014 /
// P1016), P900 tune, P2920 nv4_pf2 / P2921 nv4_pf4 / P2922 nv4_gluq_s (glim-u1), P2923 nv4_dec_pf (glim-u7), P2941 pf_mx4
// (glim-u9: the tower's fc2 — MXFP8 prefill at k ≥ 4096 — on 256 × 128 warp-specialized tiles, PLUS_GEMM_PFMX4). (Merged
// from glim-s2a and glim-s2e.)
#define PLUS_GEMM_NV4 1
#define PLUS_GEMM_MXBC 1
#define PLUS_GEMM_PFMX4 1
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

GemmModel gemm_model() {
  GemmModel m;
  m.mx_bc = true;                   // FlashInfer mxfp8_quantize's scale rule (SGLang's MXFP8 linear)
  m.tune = patch::on(patch::tune);  // P900
  m.nv4_pf2 = patch::on(patch::nv4_pf2);  // P2920: the FFN's prefill GEMMs in P1101's form (same bits)
  m.nv4_pf4 = patch::on(patch::nv4_pf4);  // P2921: … as k_pf4, warp-specialized 256 × 128 (same bits; before P2920)
  m.nv4_gluq_s = patch::on(patch::nv4_gluq_s);  // P2922: k_pf4's gate‖up quantization through shared memory (same bytes)
  m.nv4_dec_pf = patch::on(patch::nv4_dec_pf);  // P2923: verify / decode FFN GEMMs past 128 rows as one prefill launch (same bits)
  m.pf_mx4 = patch::on(patch::pf_mx4);  // P2941: the tower's MXFP8 prefill GEMMs at k ≥ 4096 (fc2) as k_pfmx4 (same bits)
  return m;
}

}  // namespace PLUS_NS
