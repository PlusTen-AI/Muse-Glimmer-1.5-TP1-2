// Binding for tests/test_mx8pf.py: P4734 proj_mx8 (kernels/gemm/mx8pf.cu) beside lin_forward_mx8 (common
// kernels/linear/linear_mx8.cu) on NVFP4 Lins in muse's form 2 from host bytes; ms of the conversion, the activation
// quantization, the GEMM and the whole call. P4735 qkvg_inq: the FFN boundary that writes the MXFP8 activation (glue
// post_add_norm_mx8) beside the boundary (post_add_norm) + mx8pf_act, and mx8pf_gemm on its row buffer.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/gemm/mx8pf.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"

namespace {
using namespace PLUS_NS;
struct H {
  Lin L;
  GemmLin G;
};
std::vector<H> g_h;
GemmWs g_ws;
bool g_ws_ok = false;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// codes uint8 [n, k/2], e4m3 scale bytes uint8 [n, k/16] (cpu) → the Lin (form 2, global scale gs) and its pack
int load(torch::Tensor codes, torch::Tensor scales, double gs) {
  TORCH_CHECK(codes.device().is_cpu() && codes.dtype() == torch::kUInt8 && codes.dim() == 2);
  TORCH_CHECK(scales.device().is_cpu() && scales.dtype() == torch::kUInt8 && scales.dim() == 2);
  codes = codes.contiguous(), scales = scales.contiguous();
  const int n = int(codes.size(0)), k = int(codes.size(1)) * 2;
  TORCH_CHECK(scales.size(0) == n && scales.size(1) * 16 == k);
  if (!g_ws_ok) g_ws = gemm_ws_alloc(0, 0, 0), g_ws_ok = true;
  H h;
  h.L = lin_load_nvfp4(n, k, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), 1.f, 0);
  h.L.nv_dec = 2, h.L.mscale = float(gs);
  h.G = mx8pf_pack(h.L, cur());
  g_h.push_back(h);
  return int(g_h.size()) - 1;
}
void free_h(int i) { lin_free(g_h.at(i).L), gemm_free(g_h.at(i).G); }

torch::Tensor yout(const H& h, const torch::Tensor& x, int M) {
  auto y = torch::empty({M, h.L.n}, x.options());
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * 2, cur()));
  return y;
}
struct Scratch {
  torch::Tensor q, qs;
};
Scratch scratch(const H& h, int M) {
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  return {torch::empty({M, h.L.k}, o), torch::empty({M, h.L.k / 32}, o)};
}

// x bf16 [≥ M, k] (cuda, contiguous): lin_forward_mx8 / mx8pf_forward
torch::Tensor run_old(int i, torch::Tensor x, int M) {
  const H& h = g_h.at(i);
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == h.L.k && x.size(0) >= M);
  auto y = yout(h, x, M);
  lin_forward_mx8(h.L, reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()), M, cur());
  return y;
}
torch::Tensor run_new(int i, torch::Tensor x, int M) {
  const H& h = g_h.at(i);
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.size(1) == h.L.k && x.size(0) >= M);
  auto y = yout(h, x, M);
  Scratch sc = scratch(h, M);
  mx8pf_forward(h.G, reinterpret_cast<const bf16*>(x.data_ptr()), h.L.k, reinterpret_cast<bf16*>(y.data_ptr()), h.L.n,
                M, sc.q.data_ptr<uint8_t>(), sc.qs.data_ptr<uint8_t>(), g_ws, cur());
  return y;
}

template <class F>
double timed(F f, int iters) {
  auto st = cur();
  for (int i = 0; i < 3; i++) f(st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) f(st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
// ms per call (back-to-back between two events): [conversion of the weights, activation quantization, GEMM alone,
// whole call (act + GEMM)]
std::vector<double> bench(int i, torch::Tensor x, int M, int iters) {
  H& h = g_h.at(i);
  auto y = torch::empty({M, h.L.n}, x.options());
  Scratch sc = scratch(h, M);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
  uint8_t *q = sc.q.data_ptr<uint8_t>(), *qs = sc.qs.data_ptr<uint8_t>();
  const double conv = timed([&](cudaStream_t s) { mx8pf_convert(h.L, h.G, s); }, iters);
  const double act = timed([&](cudaStream_t s) { mx8pf_act(xp, h.L.k, M, h.L.k, q, qs, s); }, iters);
  GemmOut o;
  o.L = &h.G, o.y = yp, o.ldy = h.L.n, o.epi = kEpiBf16;
  const GemmAct a = gemm_aq(q, qs, h.L.k);
  const double gm = timed([&](cudaStream_t s) { gemm(kGemmPrefill, o, a, M, g_ws, s); }, iters);
  const double all = timed([&](cudaStream_t s) { mx8pf_forward(h.G, xp, h.L.k, yp, h.L.n, M, q, qs, g_ws, s); }, iters);
  return {conv, act, gm, all};
}
std::string path(int i, int M) { return gemm_path(kGemmPrefill, g_h.at(i).G, M, kEpiBf16); }
// --small (P4736): the prefill tile config forced (−1: the rule / the model's table); ms of one call with the weights
// cold — handles hs (one shape) taken in turn, which 0: lin_forward_mx8, 1: mx8pf_forward
int pf_force(int c) { return gemm_test_pf_cfg(c); }
double bench_rot(std::vector<int> hs, torch::Tensor x, int M, int iters, int which) {
  const H& h0 = g_h.at(hs.at(0));
  auto y = torch::empty({M, h0.L.n}, x.options());
  Scratch sc = scratch(h0, M);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
  uint8_t *q = sc.q.data_ptr<uint8_t>(), *qs = sc.qs.data_ptr<uint8_t>();
  size_t j = 0;
  return timed([&](cudaStream_t s) {
    const H& h = g_h.at(hs[j++ % hs.size()]);
    if (which) mx8pf_forward(h.G, xp, h.L.k, yp, h.L.n, M, q, qs, g_ws, s);
    else lin_forward_mx8(h.L, xp, yp, M, s);
  }, iters);
}

// P4735 (k 6656 = the glue's H): a, h bf16 [M, 6656] (cuda; h in place), w_post / w_next fp32 [6656], ab_v fp32 [6656]
// or empty (the ablit edit off), ab_s its strength
const bf16* B(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); }
bf16* Bw(torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
const float* abv(const torch::Tensor& v) { return v.numel() ? v.data_ptr<float>() : nullptr; }
// the boundary (post_add_norm) → x bf16 [M, 6656], then mx8pf_act's q [M, 6656] / qs [M, 208]: {x, q, qs}
std::vector<torch::Tensor> bnd_act(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next,
                                   torch::Tensor ab_v, double ab_s) {
  const int M = int(a.size(0)), K = kGlueH;
  auto x = torch::empty({M, K}, a.options());
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto q = torch::full({M, K}, 255, o), qs = torch::full({M, K / 32}, 255, o);
  post_add_norm(B(a), K, w_post.data_ptr<float>(), Bw(h), K, w_next.data_ptr<float>(), Bw(x), K, nullptr, 0, M, false,
                cur(), abv(ab_v), float(ab_s));
  mx8pf_act(B(x), K, M, K, q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), cur());
  return {x, q, qs};
}
// post_add_norm_mx8 into one row buffer [M, 13312] bytes (0xFF first): row = q 6656 | qs 208 | untouched
torch::Tensor bndm(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, torch::Tensor ab_v,
                   double ab_s) {
  const int M = int(a.size(0)), K = kGlueH;
  auto buf = torch::full({M, 2 * K}, 255, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
  uint8_t* q = buf.data_ptr<uint8_t>();
  post_add_norm_mx8(B(a), K, w_post.data_ptr<float>(), Bw(h), K, w_next.data_ptr<float>(), nullptr, 0, q, 2 * K, q + K,
                    2 * K, M, false, cur(), abv(ab_v), float(ab_s));
  return buf;
}
// mx8pf_gemm on bndm's row buffer (ldq 13312 bytes, qs = row + 6656, ldqs 3328 words)
torch::Tensor run_q(int i, torch::Tensor buf, int M) {
  const H& h = g_h.at(i);
  TORCH_CHECK(buf.is_cuda() && buf.size(1) == 2 * h.L.k && buf.size(0) >= M && h.L.k == kGlueH);
  auto y = torch::empty({M, h.L.n}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
  C10_CUDA_CHECK(cudaMemsetAsync(y.data_ptr(), 0xFF, y.numel() * 2, cur()));
  const uint8_t* q = buf.data_ptr<uint8_t>();
  mx8pf_gemm(h.G, q, 2 * h.L.k, q + h.L.k, 2 * h.L.k / 4, Bw(y), h.L.n, M, g_ws, cur());
  return y;
}
// ms: [the boundary + mx8pf_act (P4735 off), post_add_norm_mx8 (on)] at M rows (h rewritten in place each call)
std::vector<double> bench_bnd(torch::Tensor a, torch::Tensor w_post, torch::Tensor h, torch::Tensor w_next, int iters) {
  const int M = int(a.size(0)), K = kGlueH;
  auto x = torch::empty({M, K}, a.options());
  auto o = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  auto q = torch::empty({M, K}, o), qs = torch::empty({M, K / 32}, o), buf = torch::empty({M, 2 * K}, o);
  const float *wp = w_post.data_ptr<float>(), *wn = w_next.data_ptr<float>();
  const double off = timed([&](cudaStream_t s) {
    post_add_norm(B(a), K, wp, Bw(h), K, wn, Bw(x), K, nullptr, 0, M, false, s);
    mx8pf_act(B(x), K, M, K, q.data_ptr<uint8_t>(), qs.data_ptr<uint8_t>(), s);
  }, iters);
  uint8_t* b = buf.data_ptr<uint8_t>();
  const double on = timed([&](cudaStream_t s) {
    post_add_norm_mx8(B(a), K, wp, Bw(h), K, wn, nullptr, 0, b, 2 * K, b + K, 2 * K, M, false, s);
  }, iters);
  return {off, on};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("load", &load);
  m.def("free_h", &free_h);
  m.def("run_old", &run_old);
  m.def("run_new", &run_new);
  m.def("bench", &bench);
  m.def("path", &path);
  m.def("pf_force", &pf_force);
  m.def("bench_rot", &bench_rot);
  m.def("bnd_act", &bnd_act);
  m.def("bndm", &bndm);
  m.def("run_q", &run_q);
  m.def("bench_bnd", &bench_bnd);
}
