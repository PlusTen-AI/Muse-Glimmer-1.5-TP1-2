// Test binding for the glue family (engine/src/kernels/glue/glue.cu): every entry of glue.h on caller-owned tensors
// (empty tensor = null pointer; row strides from stride(0)).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/gemm/gemm.h"
#include "kernels/glue/glue.h"
#include "model/patches.h"

namespace {
namespace E = PLUS_NS;
using E::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool has(const torch::Tensor& t) { return t.defined() && t.numel(); }
bf16* B(const torch::Tensor& t) { return has(t) ? reinterpret_cast<bf16*>(t.data_ptr()) : nullptr; }
long L(const torch::Tensor& t) { return has(t) ? long(t.stride(0)) : 0; }
const float* F(const torch::Tensor& t) { return has(t) ? t.data_ptr<float>() : nullptr; }
const int* I(const torch::Tensor& t) { return has(t) ? t.data_ptr<int>() : nullptr; }

void norm_weight(torch::Tensor w, bool offset, torch::Tensor out) {
  TORCH_CHECK(w.dtype() == torch::kBFloat16 && out.dtype() == torch::kFloat32 && w.numel() == out.numel());
  E::norm_weight(B(w), int(w.numel()), offset, out.data_ptr<float>(), st());
}

// codes U8 [nv][3328], scales U8 (e4m3 bytes) [nv][416], g fp32 [1] (device: the global scale gs — the gather divides)
void embed_gather(torch::Tensor tok, torch::Tensor codes, torch::Tensor scales, torch::Tensor g, int v0, torch::Tensor e,
                  bool dec) {
  TORCH_CHECK(tok.dtype() == torch::kInt32 && codes.dtype() == torch::kUInt8 && scales.dtype() == torch::kUInt8);
  TORCH_CHECK(codes.size(1) == E::kGlueH / 2 && scales.size(1) == E::kGlueH / 16 && codes.size(0) == scales.size(0));
  E::EmbW w;
  w.codes = codes.data_ptr<uint8_t>(), w.scales = scales.data_ptr<uint8_t>(), w.g = F(g);
  w.v0 = v0, w.nv = int(codes.size(0));
  E::embed_gather(I(tok), int(tok.numel()), w, B(e), L(e), dec, st());
}

void embed_out(torch::Tensor e, torch::Tensor vrow, torch::Tensor vis, torch::Tensor h, torch::Tensor w_in,
               torch::Tensor x, bool dec) {
  E::embed_out(B(e), L(e), I(vrow), B(vis), L(vis), B(h), L(h), F(w_in), B(x), L(x), int(h.size(0)), dec, st());
}

void post_add_norm(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, torch::Tensor x,
                   torch::Tensor tap, bool dec) {
  E::post_add_norm(B(a), L(a), F(w_post), B(h), L(h), F(w_next), B(x), L(x), B(tap), L(tap), int(h.size(0)), dec,
                   st());
}

// the same with the ablit edit: ab_v fp32 [6656] (device; empty: off — then post_add_norm exactly), ab_s its strength
void post_add_norm_ab(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, torch::Tensor x,
                      torch::Tensor tap, bool dec, torch::Tensor ab_v, double ab_s) {
  TORCH_CHECK(!has(ab_v) || (ab_v.dtype() == torch::kFloat32 && ab_v.numel() == E::kGlueH && ab_v.is_contiguous()));
  E::post_add_norm(B(a), L(a), F(w_post), B(h), L(h), F(w_next), B(x), L(x), B(tap), L(tap), int(h.size(0)), dec,
                   st(), F(ab_v), float(ab_s));
}

// P4733: the boundary handing x on as gate ‖ up's NVFP4 input — q U8 [M][3328] codes, qs U8 [M][416] scales, gs / rgs
// the weight's (fp32 values), div its GemmLin::os_div; x empty: not written (the engine's untapped form); ab_v empty: no
// edit
void post_add_norm_q(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, torch::Tensor x,
                     double gs, double rgs, bool div, torch::Tensor q, torch::Tensor qs, bool dec, torch::Tensor ab_v,
                     double ab_s) {
  TORCH_CHECK(q.dtype() == torch::kUInt8 && qs.dtype() == torch::kUInt8 && q.size(1) == E::kGlueH / 2 &&
              qs.size(1) == E::kGlueH / 16 && q.size(0) == h.size(0) && qs.size(0) == h.size(0));
  TORCH_CHECK(!has(ab_v) || (ab_v.dtype() == torch::kFloat32 && ab_v.numel() == E::kGlueH && ab_v.is_contiguous()));
  E::post_add_norm_q(B(a), L(a), F(w_post), B(h), L(h), F(w_next), B(x), L(x), float(gs), float(rgs), div ? 1 : 0,
                     q.data_ptr<uint8_t>(), L(q), qs.data_ptr<uint8_t>(), L(qs), int(h.size(0)), dec, st(), F(ab_v),
                     float(ab_s));
}

// the ffn_inq-off path's quantization (layer.cc ffn.gu): x bf16 [M][6656] → q / qs by gemm_act_quant_nv4 with gs / rgs
// and os_div = div
// P4739: the boundary handing x on as the next FITQ linears' A8 operand — sin fp16 ±1 [6656] (the members' σ_in), q U8
// [M][row bytes ≥ 6656 + 212] ([a | s | S] a row, FitqOp8's packing); ab_v empty: no edit
void post_add_norm_a8(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, torch::Tensor sin,
                      torch::Tensor q, bool dec, torch::Tensor ab_v, double ab_s) {
  TORCH_CHECK(q.dtype() == torch::kUInt8 && q.size(0) == h.size(0) && sin.dtype() == torch::kFloat16 &&
              sin.numel() == E::kGlueH);
  E::post_add_norm_a8(B(a), L(a), F(w_post), B(h), L(h), F(w_next), nullptr, 0, sin.data_ptr(), q.data_ptr<uint8_t>(),
                      L(q), int(h.size(0)), dec, st(), F(ab_v), float(ab_s));
}

void act_quant_nv4(torch::Tensor x, double gs, double rgs, bool div, torch::Tensor q, torch::Tensor qs) {
  TORCH_CHECK(q.dtype() == torch::kUInt8 && qs.dtype() == torch::kUInt8 && x.size(1) == E::kGlueH &&
              q.size(1) == E::kGlueH / 2 && qs.size(1) == E::kGlueH / 16 && q.size(0) == x.size(0));
  E::GemmLin Lq;
  Lq.fmt = E::kGemmNv4A4, Lq.k = E::kGlueH, Lq.gs = float(gs), Lq.rgs = float(rgs), Lq.os_div = div ? 1 : 0;
  E::gemm_act_quant_nv4(Lq, B(x), int(L(x)), int(x.size(0)), q.data_ptr<uint8_t>(), int(L(q)), qs.data_ptr<uint8_t>(), 0,
                        st());
}

void rms_norm(torch::Tensor h, torch::Tensor w, torch::Tensor x, bool dec) {
  E::rms_norm(B(h), L(h), F(w), B(x), L(x), int(h.size(0)), dec, st());
}

void logit_softcap(torch::Tensor z, int col0, int vreal) {
  TORCH_CHECK(z.dtype() == torch::kFloat32 && z.dim() == 2 && z.is_contiguous());
  E::logit_softcap(z.data_ptr<float>(), int(z.size(0)), int(z.size(1)), col0, vreal, st());
}

torch::Tensor g_flush;
void flush() {
  if (!g_flush.defined()) g_flush = torch::empty({64 << 20}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
  g_flush.add_(1);
}
void patch(std::string name, bool on) { E::patch::set(name, on); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("norm_weight", &norm_weight);
  m.def("embed_gather", &embed_gather);
  m.def("embed_out", &embed_out);
  m.def("post_add_norm", &post_add_norm);
  m.def("post_add_norm_ab", &post_add_norm_ab);
  m.def("post_add_norm_q", &post_add_norm_q);
  m.def("post_add_norm_a8", &post_add_norm_a8);
  m.def("act_quant_nv4", &act_quant_nv4);
  m.def("rms_norm", &rms_norm);
  m.def("logit_softcap", &logit_softcap);
  m.def("flush", &flush);
  m.def("patch", &patch);
  m.attr("H") = E::kGlueH;
}
