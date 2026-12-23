// dfl2.cpp — engine/tests/test_dfl2.py: Muse Glimmer 1.5's DFlash-2 drafter (model/dflash.h on the common core/drafter.h,
// Markov kind kSelector) on one GPU, its own ring caches and the target's pieces the test gives (its raw NVFP4 embedding
// as a bf16 table, its NVFP4 head). From GLM-5.3's binding (git f122f28^ models/glm-5.3/engine/tests/bind/dfl2.cpp).
// World 1 (one instance, the whole file); world W with every rank in this process (threads; each rank cuts the whole
// file at load; the collectives by an in-process stand-in: fp32 rank-order sums with one rounding, row gathers); or rank
// 0 of world W alone with no-op collectives (a rank's work, for timing). Reads of the last draft call: drafts / q
// probabilities, the final-norm rows, the merged candidates (ids, unary), the selector scores S, the hidden_projection
// rows, the q rows kept for the accept, the cache rows.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/drafter.h"
#include "core/log.h"
#include "core/program.h"
#include "core/spec.h"
#include "kernels/dsk/dfl2.h"
#include "kernels/dsk/dsk.h"
#include "kernels/linear/linear.h"
#include "model/dflash.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

constexpr int kV = kDflVocab, kH = kDflHidden;

float bf2f(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf(float f) {  // round to nearest even (finite values)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

struct Hub {
  std::mutex m;
  std::condition_variable cv;
  int n = 0, W = 1;
  long gen = 0;
  void* p[8] = {};
  AgPiece pc[8][kAgMaxPieces];
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const long g = gen;
    if (++n == W) {
      n = 0, gen++;
      cv.notify_all();
    } else {
      cv.wait(l, [&] { return gen != g; });
    }
  }
};
class HubComm final : public PComm {
 public:
  HubComm(int r, Hub* h) : r_(r), h_(h) {}
  int rank() const override { return r_; }
  int world() const override { return h_->W; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool) override {
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->p[r_] = buf;
    h_->wait();
    if (r_ == 0) {  // fp32 sums in rank order, one rounding (bf16; f32: none), written to every rank's buffer
      const size_t es = f32 ? 4 : 2;
      std::vector<uint8_t> x(n * es);
      std::vector<float> a(n, 0.f);
      for (int q = 0; q < h_->W; q++) {
        CUDA_CHECK(cudaMemcpy(x.data(), h_->p[q], n * es, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
          float v;
          if (f32) std::memcpy(&v, x.data() + i * 4, 4);
          else v = bf2f(reinterpret_cast<const uint16_t*>(x.data())[i]);
          a[i] += v;
        }
      }
      for (size_t i = 0; i < n; i++) {
        if (f32) std::memcpy(x.data() + i * 4, &a[i], 4);
        else reinterpret_cast<uint16_t*>(x.data())[i] = f2bf(a[i]);
      }
      for (int q = 0; q < h_->W; q++) CUDA_CHECK(cudaMemcpy(h_->p[q], x.data(), n * es, cudaMemcpyHostToDevice));
    }
    h_->wait();
    return -1;
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("hub", "reduce_scatter"); }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool) override {
    if (np < 1 || np > kAgMaxPieces) qlog::fail("hub", "gather of %d pieces", np);
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int i = 0; i < np; i++) h_->pc[r_][i] = p[i];
    h_->wait();
    for (int i = 0; i < np; i++)
      for (int q = 0; q < h_->W; q++) {
        const AgPiece& a = h_->pc[q][i];
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(p[i].dst) + p[i].off + q * p[i].stride, p[i].dst_ld, a.src,
                                     a.src_ld, a.width, M, cudaMemcpyDeviceToDevice, s));
      }
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->wait();
    return -1;
  }
  void join(int, cudaStream_t) override {}

 private:
  int r_;
  Hub* h_;
};
class NullComm final : public PComm {  // rank 0 of world W alone: the collectives do nothing (timing)
 public:
  explicit NullComm(int W) : W_(W) {}
  int rank() const override { return 0; }
  int world() const override { return W_; }
  int all_reduce(void*, size_t, bool, cudaStream_t, bool) override { return -1; }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { return -1; }
  int gather_rows(const AgPiece*, int, int, cudaStream_t, bool) override { return -1; }
  void join(int, cudaStream_t) override {}

 private:
  int W_;
};

struct Inst {
  Dflash2 e;
  std::unique_ptr<Spec> sp;
  std::unique_ptr<PComm> comm;
  Lin head;
  std::vector<uint8_t*> kv;
  cudaStream_t s = nullptr;
};
struct Group {
  std::vector<std::unique_ptr<Inst>> r;
  Hub hub;
  bool null = false;
  int W = 1, slots = 0, lastB = 0;  // lastB: sequences of the last draft call (the dbg reads' row count)
  dsk::Switches sw;
};
std::vector<std::unique_ptr<Group>> G;
bool g_zlab = false;  // set_zlab: the next make()s at z-lab's forms (Config::muse_round off)

// file: the assistant's model.safetensors (every rank cuts its part at load; the ring bf16 — Dflash2 12-21); embed:
// cuda bf16 [V][H] (shared, the target's raw embedding rows); hc / hs: cpu uint8 NVFP4 head codes [V][H/2] / scales
// [V][H/16], global scale g
int make(const std::string& file, int world, bool null, int slots, int ctx_rows, torch::Tensor embed, torch::Tensor hc,
         torch::Tensor hs, double g) {
  TORCH_CHECK(embed.is_cuda() && embed.is_contiguous() && embed.size(0) == kV && embed.size(1) == kH);
  TORCH_CHECK(hc.is_cpu() && hc.is_contiguous() && hc.size(0) == kV && hc.size(1) == kH / 2 && hs.is_cpu() &&
              hs.is_contiguous() && hs.size(0) == kV && hs.size(1) == kH / 16);
  auto gr = std::make_unique<Group>();
  gr->W = world, gr->null = null, gr->slots = slots, gr->hub.W = world;
  const int Vp = kV / world;
  const bf16* table = reinterpret_cast<const bf16*>(embed.data_ptr());
  for (int rk = 0; rk < (null ? 1 : world); rk++) {
    auto in = std::make_unique<Inst>();
    CUDA_CHECK(cudaStreamCreateWithFlags(&in->s, cudaStreamNonBlocking));
    if (null) in->comm = std::make_unique<NullComm>(world);
    else if (world > 1) in->comm = std::make_unique<HubComm>(rk, &gr->hub);
    in->head = lin_load_nvfp4(Vp, kH, hc.data_ptr<uint8_t>() + size_t(rk) * Vp * kH / 2,
                              hs.data_ptr<uint8_t>() + size_t(rk) * Vp * kH / 16, float(g));
    dsk::Hooks hk;
    hk.embed = [table](const int* tok, int B, bf16* out, cudaStream_t s) { dsk::take_rows(table, kH, tok, B, out, s); };
    const Lin* hp = &in->head;
    // the model's head hook (S3 model.cc: lin_forward_f32 at the whole M — kernels/linear's NVFP4 paths, every row the
    // decode kernel's bits; before 12-19 u3 this binding ran 64-row passes: the same values)
    hk.head = [hp](const bf16* h, int M, float* out, cudaStream_t s) { lin_forward_f32(*hp, h, out, M, s); };
    Dflash2::Init ei;
    ei.file = file, ei.rank = rk, ei.world = world, ei.comm = in->comm.get(), ei.slots = slots, ei.ctx_rows = ctx_rows;
    ei.zlab = g_zlab;
    in->e.load(ei, hk, in->s);
    dsk::Drafter& d = in->e.d;
    const long long R = d.ring_rows(), row = (long long)d.row_bytes();
    std::vector<dsk::Cache> v(kDflLayers);
    for (int l = 0; l < kDflLayers; l++) {
      uint8_t* p = nullptr;
      CUDA_CHECK(cudaMalloc(&p, size_t(slots) * R * row));
      CUDA_CHECK(cudaMemset(p, 0, size_t(slots) * R * row));
      in->kv.push_back(p);
      v[l] = dsk::Cache{p, R * row, int(R)};
    }
    d.caches(v.data());
    in->sp = std::make_unique<Spec>(slots, slots * kDflBlock, d.drafts(), kV, in->s, world > 1 ? world : 2);
    gr->r.push_back(std::move(in));
  }
  G.push_back(std::move(gr));
  return int(G.size()) - 1;
}
void set_zlab(bool on) { g_zlab = on; }
// the dfl2 kernels alone (all cuda, contiguous): conv2 — x [M][H] bf16, coef [M][4 · H / group] bf16, base [2][H] bf16
// (the side's base_kernel) → y [M][H] bf16; sel_edges — prow / srow [B · N · 16][rank] bf16, x [M][16] fp32, hp [M][rank]
// bf16 (M = B · block) → S [B · N][16][16] fp32. muse: Meta muse-inference's rounding points (Config::muse_round)
torch::Tensor k_conv2(torch::Tensor x, torch::Tensor coef, int side, torch::Tensor base, int block, int group, bool muse) {
  const int M = int(x.size(0)), H = int(x.size(1));
  auto y = torch::empty_like(x);
  const auto st = c10::cuda::getCurrentCUDAStream().stream();
  dsk::conv2(reinterpret_cast<const bf16*>(x.data_ptr()), reinterpret_cast<const bf16*>(coef.data_ptr()), side,
             reinterpret_cast<const bf16*>(base.data_ptr()), M, block, H, group, reinterpret_cast<bf16*>(y.data_ptr()),
             st, false, muse);
  return y;
}
torch::Tensor k_edges(torch::Tensor prow, torch::Tensor srow, torch::Tensor x, torch::Tensor hp, int B, int block,
                      int row0, int N, bool muse) {
  const int rank = int(hp.size(1));
  auto S = torch::empty({int64_t(B) * N, dsk::kSelTop, dsk::kSelTop}, x.options());
  const auto st = c10::cuda::getCurrentCUDAStream().stream();
  dsk::sel_edges(reinterpret_cast<const bf16*>(prow.data_ptr()), reinterpret_cast<const bf16*>(srow.data_ptr()),
                 x.data_ptr<float>(), reinterpret_cast<const bf16*>(hp.data_ptr()), B, block, row0, N, rank,
                 S.data_ptr<float>(), st, false, muse);
  return S;
}
// cand_pack alone: records ids int32 / x fp32 [M][kSparseK] (cuda; sorted as sample_cands writes them) → (ids int32,
// x fp32) [M][kSelTop]. muse: ranked by the bf16 value (Config::muse_round)
py::tuple k_cands(torch::Tensor rid, torch::Tensor rx, bool muse) {
  const int M = int(rid.size(0));
  TORCH_CHECK(rid.size(1) == kSparseK && rx.size(1) == kSparseK && rid.is_cuda() && rx.is_cuda());
  auto rec = torch::zeros({M, kSparseRec, 2}, rid.options());  // SparseCand {id, x} as two 4-byte words
  rec.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, kSparseK), 0}, rid);
  rec.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, kSparseK), 1}, rx.view(torch::kInt32));
  auto out = torch::empty({M, dsk::kSelTop, 2}, rid.options());
  const auto st = c10::cuda::getCurrentCUDAStream().stream();
  dsk::cand_pack(reinterpret_cast<const SparseCand*>(rec.data_ptr()), M, reinterpret_cast<dsk::Cand*>(out.data_ptr()),
                 st, false, muse);
  return py::make_tuple(out.select(2, 0).contiguous(), out.select(2, 1).contiguous().view(torch::kFloat32));
}
// a patch's switch in this process (patch::set) — e.g. P3340 dfl_whole_m before make(): Dflash2::load reads it
void set_patch(const std::string& name, bool on) { patch::set(name, on); }
void set_sw(int h, bool graph, bool pdl, bool agree, bool ctx_pin, bool lengths, bool greedy) {
  Group& g = *G.at(h);
  g.sw.graph = graph, g.sw.pdl = pdl, g.sw.agree = agree, g.sw.ctx_pin = ctx_pin;
  g.sw.lengths = lengths, g.sw.greedy = greedy;
}
// (ring rows a slot, bytes a cache row, drafts, vocabulary part, weight GiB, buffer GiB, context K / V by layer) of rank 0
py::tuple info(int h) {
  const dsk::Drafter& d = G.at(h)->r.at(0)->e.d;
  return py::make_tuple(d.ring_rows(), (long long)d.row_bytes(), d.drafts(), d.vocab_part(), d.weight_gib(),
                        d.buffer_gib(), d.ctx_by_layer());
}
template <typename F>
void each(Group& g, F f) {  // every rank (threads when the collectives pair up)
  if (g.r.size() == 1) {
    f(*g.r[0]);
    return;
  }
  std::vector<std::thread> th;
  for (auto& in : g.r) th.emplace_back([&f, p = in.get()] { f(*p); });
  for (auto& t : th) t.join();
}
// taps: cuda bf16 [M][5 · 6656] (M ≤ ctx_rows)
void ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot) {
  TORCH_CHECK(taps.is_cuda() && taps.is_contiguous() && taps.size(1) == kDflTaps * kH &&
              taps.size(0) == long(pos.size()));
  Group& g = *G.at(h);
  dsk::Switches sw = g.sw;
  if (g.W > 1 && !g.null) sw.graph = false;
  each(g, [&](Inst& in) {
    in.e.d.ctx(reinterpret_cast<const bf16*>(taps.data_ptr()), pos, slot, in.s, sw);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
  });
}
// a sequence: (slot, pos, last, temp, top_k, top_p, min_p, seed)
using SeqT = std::tuple<int, int, int, float, int, float, float, int64_t>;
std::vector<SpecSeq> seqs_of(const std::vector<SeqT>& v) {
  std::vector<SpecSeq> q(v.size());
  for (size_t b = 0; b < v.size(); b++) {
    q[b].slot = std::get<0>(v[b]), q[b].pos = std::get<1>(v[b]), q[b].last = std::get<2>(v[b]);
    q[b].temp = std::get<3>(v[b]), q[b].top_k = std::get<4>(v[b]), q[b].top_p = std::get<5>(v[b]);
    q[b].min_p = std::get<6>(v[b]), q[b].seed = uint64_t(std::get<7>(v[b])), q[b].src_ok = true;
  }
  return q;
}
using Out = std::vector<std::tuple<std::vector<std::vector<int>>, std::vector<std::vector<float>>>>;
Out run(Group& g, const std::vector<SeqT>& v, bool adapt, long max_pos) {
  std::vector<std::vector<SpecSeq>> q(g.r.size());
  dsk::Switches sw = g.sw;
  sw.adapt = adapt;
  if (g.W > 1 && !g.null) sw.graph = false;  // (the stand-in's collectives wait on the host: not capturable)
  for (size_t rk = 0; rk < g.r.size(); rk++) q[rk] = seqs_of(v);
  auto f = [&](size_t rk) {
    Inst& in = *g.r[rk];
    std::vector<SpecSeq*> p;
    for (auto& x : q[rk]) p.push_back(&x);
    in.e.d.draft(p, in.sp.get(), max_pos, in.s, sw);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
  };
  if (g.r.size() == 1) {
    f(0);
  } else {
    std::vector<std::thread> th;
    for (size_t rk = 0; rk < g.r.size(); rk++) th.emplace_back(f, rk);
    for (auto& t : th) t.join();
  }
  g.lastB = int(v.size());
  Out out(g.r.size());
  for (size_t rk = 0; rk < g.r.size(); rk++)
    for (auto& x : q[rk]) std::get<0>(out[rk]).push_back(x.drafts), std::get<1>(out[rk]).push_back(x.qp);
  return out;
}
// per rank: (drafts [B][≤ 15], q probabilities [B][≤ 15])
py::object draft(int h, std::vector<SeqT> v, bool adapt, long max_pos) {
  auto o = run(*G.at(h), v, adapt, max_pos);
  py::list l;
  for (auto& r : o) l.append(py::make_tuple(std::get<0>(r), std::get<1>(r)));
  return l;
}
torch::Tensor dev_copy(const void* src, std::vector<int64_t> shape, torch::ScalarType t, size_t bytes) {
  TORCH_CHECK(src, "dbg read: null (no draft call yet, or the drafter keeps none)");
  auto x = torch::empty(shape, torch::dtype(t).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(x.data_ptr(), src, bytes, cudaMemcpyDefault));
  return x;
}
// rank `rank`'s final-norm rows of the last draft call: bf16 [rows][H]
torch::Tensor hrows(int h, int rank, int rows) {
  const dsk::Drafter& d = G.at(h)->r.at(rank)->e.d;
  return dev_copy(d.dbg_h(), {rows, kH}, torch::kBFloat16, size_t(rows) * kH * 2);
}
// the last draft call's merged candidates by block row (b · 16 + j; draft t: j = 1 + t): (ids int32 [16 · B][16],
// unary fp32 [16 · B][16])
py::tuple cands(int h, int rank) {
  Group& g = *G.at(h);
  const dsk::Drafter& d = g.r.at(rank)->e.d;
  const long n = long(g.lastB) * d.config().block, k = d.config().sel_topk;
  return py::make_tuple(dev_copy(d.dbg_ids(), {n, k}, torch::kInt32, size_t(n) * k * 4),
                        dev_copy(d.dbg_x(), {n, k}, torch::kFloat32, size_t(n) * k * 4));
}
// the last draft call's selector scores: fp32 [B · 15][16 (predecessor)][16] (row b · 15 + t)
torch::Tensor scores(int h, int rank) {
  Group& g = *G.at(h);
  const dsk::Drafter& d = g.r.at(rank)->e.d;
  const long n = long(g.lastB) * d.drafts(), k = d.config().sel_topk;
  return dev_copy(d.dbg_S(), {n, k, k}, torch::kFloat32, size_t(n) * k * k * 4);
}
// the last draft call's hidden_projection rows by block row: bf16 [16 · B][rank]
torch::Tensor hp(int h, int rank) {
  Group& g = *G.at(h);
  const dsk::Drafter& d = g.r.at(rank)->e.d;
  const long n = long(g.lastB) * d.config().block, r = d.config().mrank;
  return dev_copy(d.dbg_hp(), {n, r}, torch::kBFloat16, size_t(n) * r * 2);
}
// the q row kept for the accept: slot's draft i, fp32 [V] (Spec::qs)
torch::Tensor qrow(int h, int rank, int slot, int i) {
  Inst& in = *G.at(h)->r.at(rank);
  TORCH_CHECK(in.sp->qs, "Spec::qs not allocated");
  const int nd = in.sp->ndraft();
  return dev_copy(in.sp->qs + (size_t(slot) * nd + i) * kV, {kV}, torch::kFloat32, size_t(kV) * 4);
}
// rank `rank`'s cache rows of a layer: n positions from p0 of a slot (ring addressed) → uint8 [n][row bytes]
torch::Tensor cache_rows(int h, int rank, int layer, int slot, long p0, int n) {
  Inst& in = *G.at(h)->r.at(rank);
  const long long R = in.e.d.ring_rows(), row = (long long)in.e.d.row_bytes();
  auto t = torch::empty({n, long(row)}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
  for (int i = 0; i < n; i++)
    CUDA_CHECK(cudaMemcpy(t.data_ptr<uint8_t>() + size_t(i) * row,
                          in.kv[layer] + slot * R * row + (R ? (p0 + i) % R : p0 + i) * row, row,
                          cudaMemcpyDeviceToDevice));
  return t;
}
// rank `rank`'s whole ring of a layer (every slot's rows as stored): uint8 [slots · ring rows · row bytes]
torch::Tensor ring(int h, int rank, int layer) {
  Group& g = *G.at(h);
  Inst& in = *g.r.at(rank);
  const size_t n = size_t(g.slots) * in.e.d.ring_rows() * in.e.d.row_bytes();
  return dev_copy(in.kv.at(layer), {int64_t(n)}, torch::kUInt8, n);
}
// ms of each of `iters` draft calls (after a key's eager and capturing calls and one replay)
std::vector<double> time_draft(int h, std::vector<SeqT> v, int iters, long max_pos) {
  Group& g = *G.at(h);
  run(g, v, false, max_pos), run(g, v, false, max_pos), run(g, v, false, max_pos);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ms;
  for (int k = 0; k < iters; k++) {
    const auto t0 = std::chrono::steady_clock::now();
    run(g, v, false, max_pos);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return ms;
}
// ms of each of `iters` ctx calls on rank 0 (after one)
std::vector<double> time_ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot, int iters) {
  Group& g = *G.at(h);
  Inst& in = *g.r.at(0);
  const bf16* tp = reinterpret_cast<const bf16*>(taps.data_ptr());
  in.e.d.ctx(tp, pos, slot, in.s, g.sw);
  CUDA_CHECK(cudaStreamSynchronize(in.s));
  std::vector<double> ms;
  for (int k = 0; k < iters; k++) {
    const auto t0 = std::chrono::steady_clock::now();
    in.e.d.ctx(tp, pos, slot, in.s, g.sw);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return ms;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("set_sw", &set_sw);
  m.def("set_patch", &set_patch);
  m.def("set_zlab", &set_zlab);
  m.def("k_conv2", &k_conv2);
  m.def("k_edges", &k_edges);
  m.def("k_cands", &k_cands);
  m.def("ring", &ring);
  m.def("info", &info);
  m.def("ctx", &ctx);
  m.def("draft", &draft);
  m.def("hrows", &hrows);
  m.def("cands", &cands);
  m.def("scores", &scores);
  m.def("hp", &hp);
  m.def("qrow", &qrow);
  m.def("cache_rows", &cache_rows);
  m.def("time_draft", &time_draft);
  m.def("time_ctx", &time_ctx);
}
