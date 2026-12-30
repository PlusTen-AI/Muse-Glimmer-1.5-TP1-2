// Test binding for P3352 dfl_lrhead's kernels (engine/tests/test_lrhead.py): the FITQ head (common kernels/fitq through
// tests/bind/fitqd_k.cu — the library with settable switches), its rows copy and fitq_rerank, the shortlist's lr_topsel
// (kernels/lrhead), the factor's two kernels/linear calls, and cudaEvent ms of each part.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/fitq/fitq_dense.h"
#include "kernels/linear/linear.h"
#include "kernels/lrhead/lrhead.h"

namespace PLUS_NS {
void fitqd_set_model(bool pdl, bool a8);
void fitqd_set_pf8n(bool on);
void fitqd_set_dk(bool on);
void fitqd_set_dk64(bool on);
void fitqd_set_dkf(bool on, bool dk128);
void fitqd_set_dcs(bool on);
void fitqd_set_dsw(bool on);
void fitqd_set_dws(bool on);
void fitqd_set_dkw(bool on);
void fitqd_set_wseq(bool on);
void fitqd_set_gluw(bool on);
}  // namespace PLUS_NS
namespace {
namespace P = PLUS_NS;
using P::bf16;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// a rot_out 1 linear (the head): streams int32 [in/16][out/16][W], s_row fp32 [out], σ_in fp16 [in]
P::FitqLin lin(const torch::Tensor& st, const torch::Tensor& sr, const torch::Tensor& si, int code, double unit) {
  TORCH_CHECK(st.is_cuda() && st.is_contiguous() && st.scalar_type() == torch::kInt32 && st.dim() == 3, "streams");
  P::FitqLin w;
  w.in = int(st.size(0)) * 16, w.out = int(st.size(1)) * 16, w.code = code, w.rot_out = 1, w.unit = float(unit);
  TORCH_CHECK(int(st.size(2)) == P::fitq_words(code) && sr.numel() == w.out && si.numel() == w.in, "shapes");
  w.streams = reinterpret_cast<const uint32_t*>(st.data_ptr());
  w.s_row = sr.data_ptr<float>();
  w.sin = reinterpret_cast<const half*>(si.data_ptr());
  return w;
}
// Muse Glimmer 1.5's FITQ switches (every fitq_* patch on, A16: the draft head's kind)
void glim() {
  P::fitqd_set_model(true, false);
  P::fitqd_set_dk(true), P::fitqd_set_dk64(true), P::fitqd_set_dkf(true, true), P::fitqd_set_dcs(true);
  P::fitqd_set_dsw(true), P::fitqd_set_pf8n(true), P::fitqd_set_dws(true), P::fitqd_set_dkw(true);
  P::fitqd_set_wseq(true), P::fitqd_set_gluw(true);
}
struct Ws {
  torch::Tensor t;
  Ws(const P::FitqLin& w, int M, const torch::Tensor& like)
      : t(torch::empty({int64_t(P::fitq_ws_bytes(w, M)) + 256}, like.options().dtype(torch::kUInt8))) {}
};
torch::Tensor head(torch::Tensor st, torch::Tensor sr, torch::Tensor si, int code, double unit, torch::Tensor x) {
  auto w = lin(st, sr, si, code, unit);
  const int M = int(x.size(0));
  auto y = torch::zeros({M, w.out}, x.options().dtype(torch::kFloat));
  Ws ws(w, M, x);
  P::fitq_linear(w, 0, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), y.data_ptr<float>(), cur(),
                 ws.t.data_ptr());
  return y;
}
torch::Tensor rows_make(torch::Tensor st, torch::Tensor sr, torch::Tensor si, int code, double unit) {
  auto w = lin(st, sr, si, code, unit);
  auto r = torch::empty({w.out, w.in}, st.options().dtype(torch::kUInt8));
  P::fitq_rows_make(w, r.data_ptr<uint8_t>(), cur());
  return r;
}
torch::Tensor reconstruct(torch::Tensor st, torch::Tensor sr, torch::Tensor si, int code, double unit) {
  auto w = lin(st, sr, si, code, unit);
  auto q = torch::empty({w.in, w.out}, st.options().dtype(torch::kHalf));
  P::fitq_reconstruct(w, reinterpret_cast<half*>(q.data_ptr()), cur());
  return q;
}
std::vector<torch::Tensor> topsel(torch::Tensor sc, int K) {
  const int B = int(sc.size(0)), n = int(sc.size(1));
  auto idx = torch::empty({B, K}, sc.options().dtype(torch::kInt32));
  auto lh = torch::empty({B, n}, sc.options());
  P::lr_topsel(sc.data_ptr<float>(), B, n, K, idx.data_ptr<int>(), lh.data_ptr<float>(), cur());
  return {idx, lh};
}
// y (in/out, [M][out] fp32): fitq_rotate(x) then fitq_rerank of idx [M][K]
void rerank(torch::Tensor st, torch::Tensor sr, torch::Tensor si, int code, double unit, torch::Tensor rows,
            torch::Tensor x, torch::Tensor idx, int grp, int r0, torch::Tensor y) {
  auto w = lin(st, sr, si, code, unit);
  const int M = int(x.size(0));
  auto xh = torch::empty({M, w.in}, x.options().dtype(torch::kHalf));
  P::fitq_rotate(w, reinterpret_cast<const bf16*>(x.data_ptr()), M, int(x.stride(0)), reinterpret_cast<half*>(xh.data_ptr()),
                 cur());
  P::fitq_rerank(w, rows.data_ptr<uint8_t>(), reinterpret_cast<const half*>(xh.data_ptr()), M, grp, r0,
                 idx.data_ptr<int>(), int(idx.size(1)), y.data_ptr<float>(), int(y.size(1)), cur());
}
template <class F>
double timed(F&& f, int iters) {
  for (int i = 0; i < 3; ++i) f();
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  cudaEventRecord(a, cur());
  for (int i = 0; i < iters; ++i) f();
  cudaEventRecord(b, cur());
  cudaEventSynchronize(b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a), cudaEventDestroy(b);
  return double(ms) / iters;
}
// ms a call of: the head (fitq_linear fp32, the rule) · B · g · A · u (bf16 A, and NVFP4 A) · lr_topsel · fitq_rotate ·
// fitq_rerank — x [M][in] bf16, A [out][R] / B [R][in] bf16 (host copies made here), idx [M][K] (the rerank's list)
std::vector<double> bench(torch::Tensor st, torch::Tensor sr, torch::Tensor si, int code, double unit, torch::Tensor rows,
                          torch::Tensor x, torch::Tensor A, torch::Tensor Bm, torch::Tensor idx, int iters) {
  auto w = lin(st, sr, si, code, unit);
  const int M = int(x.size(0)), R = int(Bm.size(0)), K = int(idx.size(1));
  auto Ah = A.cpu().contiguous(), Bh = Bm.cpu().contiguous();
  P::Lin la = P::lin_make(P::WMat::BF16, w.out, R, reinterpret_cast<const uint8_t*>(Ah.data_ptr()), nullptr);
  P::Lin la4 = P::lin_make_nvfp4(w.out, R, reinterpret_cast<const bf16*>(Ah.data_ptr()), 0);
  P::Lin lb = P::lin_make(P::WMat::BF16, R, w.in, reinterpret_cast<const uint8_t*>(Bh.data_ptr()), nullptr);
  auto y = torch::zeros({M, w.out}, x.options().dtype(torch::kFloat));
  auto sc = torch::zeros({M, w.out}, x.options().dtype(torch::kFloat));
  auto u = torch::zeros({M, R}, x.options());
  auto xh = torch::empty({M, w.in}, x.options().dtype(torch::kHalf));
  auto ix = torch::empty({M, K}, x.options().dtype(torch::kInt32));
  Ws ws(w, M, x);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  auto s = cur();
  std::vector<double> r;
  r.push_back(timed([&] { P::fitq_linear(w, 0, xp, M, int(x.stride(0)), y.data_ptr<float>(), s, ws.t.data_ptr()); }, iters));
  r.push_back(timed([&] { P::lin_forward(lb, xp, reinterpret_cast<bf16*>(u.data_ptr()), M, s); }, iters));
  r.push_back(timed([&] { P::lin_forward_f32(la, reinterpret_cast<const bf16*>(u.data_ptr()), sc.data_ptr<float>(), M, s); }, iters));
  r.push_back(timed([&] { P::lin_forward_f32(la4, reinterpret_cast<const bf16*>(u.data_ptr()), sc.data_ptr<float>(), M, s); }, iters));
  r.push_back(timed([&] { P::lr_topsel(sc.data_ptr<float>(), M, w.out, K, ix.data_ptr<int>(), y.data_ptr<float>(), s); }, iters));
  r.push_back(timed([&] { P::fitq_rotate(w, xp, M, int(x.stride(0)), reinterpret_cast<half*>(xh.data_ptr()), s); }, iters));
  r.push_back(timed([&] {
    P::fitq_rerank(w, rows.data_ptr<uint8_t>(), reinterpret_cast<const half*>(xh.data_ptr()), M, 16, 1,
                   idx.data_ptr<int>(), K, y.data_ptr<float>(), w.out, s);
  }, iters));
  P::lin_free(la), P::lin_free(la4), P::lin_free(lb);
  return r;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("glim", &glim);
  m.def("force", [](int k) { P::fitq_test_force(k); });
  m.def("set_dk", [](bool on) { P::fitqd_set_dk(on); });
  m.def("test_rerank", [](int no) { P::fitq_test_rerank(no); });
  m.def("head", &head);
  m.def("rows_make", &rows_make);
  m.def("reconstruct", &reconstruct);
  m.def("topsel", &topsel);
  m.def("rerank", &rerank);
  m.def("bench", &bench);
  m.def("init", [] { P::fitq_init(); });
}
