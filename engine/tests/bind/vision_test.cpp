// Test binding (vision_test: model/vision.cc would clash with a vision.o) for the vision path (engine/src/model/
// vision.{h,cc}, kernels/vision/tower.cu): the tower on this GPU from a table of the vision tensors, an encode (the
// processor's bf16 rows → the output rows), the stage taps, the window order, the rope tables, the staging copy and the
// put_rows hook, an encode's wall time.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <chrono>
#include <memory>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "model/patches.h"
#include "model/vision.h"

namespace {
using namespace PLUS_NS;
std::unique_ptr<Weights> g_w;
std::unique_ptr<Vision> g_v;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

double init(const std::string& model_dir, const std::string& table, int stage_rows) {
  g_v.reset(), g_w.reset();
  g_w = std::make_unique<Weights>(model_dir, table, 0, 1);
  TORCH_CHECK(Vision::present(*g_w), "the table places no model.vision_tower.* on rank 0");
  Vision::Init in;
  in.w = g_w.get(), in.s = cur(), in.stage_rows = stage_rows;
  g_v = std::make_unique<Vision>(in);
  return double(g_v->own_bytes()) / double(1 << 30);
}
void release() { g_v.reset(), g_w.reset(); }

std::vector<VisItem> items_of(const std::vector<std::tuple<torch::Tensor, int, int, int, bool>>& it) {
  std::vector<VisItem> v;
  for (auto& [t, gt, h, w, video] : it) {
    const bool by = t.dtype() == torch::kUInt8;
    TORCH_CHECK(t.device().is_cpu() && (by || t.dtype() == torch::kBFloat16) && t.dim() == 2 &&
                    t.size(1) == vis::kPatchFeat && t.size(0) == long(gt) * h * w && t.is_contiguous(),
                "items: uint8 or bf16 [t·h·w, 1176] contiguous on the cpu");
    VisItem x;
    if (by)
      x.bytes = t.data_ptr<uint8_t>();
    else
      x.pix = reinterpret_cast<const uint16_t*>(t.data_ptr());
    x.t = gt, x.h = h, x.w = w, x.video = video;
    v.push_back(x);
  }
  return v;
}

// items: (rows uint8 / bf16, t, h, w, video) → (out rows [Σ L_i, 6656] bf16 (a device copy), each item's first row)
std::tuple<torch::Tensor, std::vector<int>> encode(std::vector<std::tuple<torch::Tensor, int, int, int, bool>> it,
                                                   bool taps) {
  auto v = items_of(it);
  g_v->set_taps(taps);
  g_v->encode(v);
  auto out = torch::empty({g_v->out_rows(), vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(out.data_ptr(), g_v->out(), out.numel() * 2, cudaMemcpyDeviceToDevice));
  std::vector<int> off;
  for (int i = 0; i < int(v.size()); i++) off.push_back(g_v->out_offset(i));
  return {out, off};
}

// reps encodes of the same items (no taps) → each one's wall ms (host to host, the stream synchronized by encode)
std::vector<double> time_encode(std::vector<std::tuple<torch::Tensor, int, int, int, bool>> it, int reps) {
  auto v = items_of(it);
  g_v->set_taps(false);
  std::vector<double> ms;
  for (int r = 0; r < reps; r++) {
    const auto t0 = std::chrono::steady_clock::now();
    g_v->encode(v);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return ms;
}

// reps encodes with the stage profile on (the encodes before: none) → (stage, ms an encode: the sums / reps)
std::vector<std::tuple<std::string, double>> prof_encode(std::vector<std::tuple<torch::Tensor, int, int, int, bool>> it,
                                                         int reps) {
  auto v = items_of(it);
  g_v->set_taps(false);
  g_v->set_prof(true);
  for (int r = 0; r < reps; r++) g_v->encode(v);
  g_v->set_prof(false);
  std::vector<std::tuple<std::string, double>> out;
  for (auto& [n, ms] : g_v->prof()) out.push_back({n, ms / reps});
  return out;
}

void set_patch(const std::string& name, bool on) { patch::set(name, on); }
double bench_fc1(int form, int M, int reps) { return g_v->bench_fc1(form, M, reps); }
bool patch_on(const std::string& name) { return patch::on(name); }

std::vector<std::tuple<std::string, torch::Tensor>> taps() {
  std::vector<std::tuple<std::string, torch::Tensor>> v;
  for (auto& [n, p] : g_v->taps()) {
    auto t = torch::empty({p.second[0], p.second[1]}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(t.data_ptr(), p.first, t.numel() * 2, cudaMemcpyDeviceToDevice));
    v.push_back({n, t});
  }
  return v;
}

std::vector<int> window_order() { return g_v->window_order(); }

// (inv fp32 [24] cpu, cos [kRopeRows, 24] bf16 cuda, sin)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rope() {
  const auto& h = g_v->rope_inv();
  auto inv = torch::from_blob(const_cast<float*>(h.data()), {vis::kRopeSlots}, torch::kFloat32).clone();
  auto o = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
  auto c = torch::empty({vis::kRopeRows, vis::kRopeSlots}, o), s = torch::empty({vis::kRopeRows, vis::kRopeSlots}, o);
  CUDA_CHECK(cudaMemcpy(c.data_ptr(), g_v->rope_cos(), c.numel() * 2, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(s.data_ptr(), g_v->rope_sin(), s.numel() * 2, cudaMemcpyDeviceToDevice));
  return {inv, c, s};
}

// staging: out rows [r0, r0 + n) → staging rows [d0, d0 + n), then the first m staging rows (a device copy)
torch::Tensor stage(int r0, int n, int d0, int m) {
  g_v->stage(r0, n, d0);
  auto t = torch::empty({m, vis::kOut}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(t.data_ptr(), g_v->staging(), t.numel() * 2, cudaMemcpyDeviceToDevice, cur()));
  CUDA_CHECK(cudaStreamSynchronize(cur()));
  return t;
}

// e [M, H] bf16 (device, in place): e[rows[i]] = zero ? 0 : src[i] (vis::put_rows, the engine hook)
void put_rows(torch::Tensor e, torch::Tensor rows, torch::Tensor src, bool zero) {
  TORCH_CHECK(e.is_cuda() && rows.is_cuda() && src.is_cuda() && rows.dtype() == torch::kInt32);
  vis::put_rows(reinterpret_cast<bf16*>(e.data_ptr()), int(e.size(1)), rows.data_ptr<int>(), int(rows.size(0)),
                reinterpret_cast<const bf16*>(src.data_ptr()), zero, cur());
  CUDA_CHECK(cudaStreamSynchronize(cur()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &release);
  m.def("encode", &encode);
  m.def("time_encode", &time_encode);
  m.def("prof_encode", &prof_encode);
  m.def("set_patch", &set_patch);
  m.def("bench_fc1", &bench_fc1);
  m.def("patch_on", &patch_on);
  m.def("taps", &taps);
  m.def("window_order", &window_order);
  m.def("rope", &rope);
  m.def("stage", &stage);
  m.def("put_rows", &put_rows);
}
