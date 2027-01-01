// Test binding for the attention family (engine/src/kernels/attn/attn.cu): every entry of attn.h on caller-owned
// tensors (empty tensor = null pointer), both worlds (kvh 1 / 2) and a layer's row forms (fmt 0 bf16 — S layers, and G at
// kv_dtype bf16 —, 1 fp8 and 3 nvfp4 — G layers). Caches: G = a page pool [pages, page_rows, row] + a page table
// [slots, np] (int64 device addresses); S = a ring [slots, kAttnRing, row] (rows as uint8); row = attn_row_bytes(kvh,
// fmt): 512·kvh (bf16), 256·kvh (e4m3) or 144·kvh (the NVFP4 record) bytes.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstring>
#include <torch/extension.h>

#include "kernels/attn/attn.h"
#include "model/patches.h"

namespace PLUS_NS {
extern int g_attn_dec_nw;  // attn.cu: test override of P2910's warps (0: the rule)
extern int g_attn_dec_cl;  // attn.cu: test override of P2931's cluster form (0: the rule, 1: always, −1: never)
int attn_dec_cl_max(int fmt);  // attn.cu: the cluster form's resident clusters (cudaOccupancyMaxActiveClusters)
}

namespace {
namespace E = PLUS_NS;
using E::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool has(const torch::Tensor& t) { return t.defined() && t.numel(); }
bf16* B(const torch::Tensor& t) { return has(t) ? reinterpret_cast<bf16*>(t.data_ptr()) : nullptr; }
long L(const torch::Tensor& t) { return has(t) ? long(t.stride(0)) : 0; }
uint8_t* U(const torch::Tensor& t) { return has(t) ? reinterpret_cast<uint8_t*>(t.data_ptr()) : nullptr; }
float* F(const torch::Tensor& t) { return has(t) ? t.data_ptr<float>() : nullptr; }

int g_pmax = -1;
torch::Tensor g_cs;  // the rotary table core() passes (P4792's S layers; set by core_cs(), empty: null)  // the rows' pmax (attn_dec_long; −1: not given — the long-context form), set by pmax()
torch::Tensor g_wpos;  // P813: every call's rows' cache positions (AttnRows::wpos; set by wpos(), empty: null)
torch::Tensor g_src;   // P2994: every call's sequences' key sources (AttnRows::src; set by src(), empty: null)
E::AttnRows rows_of(const torch::Tensor& pos, const torch::Tensor& slot, const torch::Tensor& seq, int est = 0) {
  TORCH_CHECK(pos.dtype() == torch::kInt32 && slot.dtype() == torch::kInt32 && seq.dtype() == torch::kInt32);
  E::AttnRows r;
  r.pos = pos.data_ptr<int>(), r.slot = slot.data_ptr<int>(), r.seq = seq.data_ptr<int>();
  r.M = int(pos.numel()), r.B = int(seq.numel()) - 1, r.est = est, r.pmax = g_pmax;
  if (has(g_wpos)) {
    TORCH_CHECK(g_wpos.dtype() == torch::kInt32 && g_wpos.numel() == pos.numel(), "wpos: int32 [M]");
    r.wpos = g_wpos.data_ptr<int>();
  }
  if (has(g_src)) {
    TORCH_CHECK(g_src.dtype() == torch::kInt32 && g_src.numel() == seq.numel(), "src: int32 [B + 1]");
    r.src = g_src.data_ptr<int>();
  }
  return r;
}
E::AttnKv kv_of(const torch::Tensor& table, int page_rows, const torch::Tensor& ring, int kvh, int fmt) {
  E::AttnKv kv;
  kv.fmt = fmt;
  const int rb = E::attn_row_bytes(kvh, fmt);
  if (has(table)) {
    TORCH_CHECK(table.dtype() == torch::kInt64 && table.dim() == 2);
    kv.pages.table = reinterpret_cast<const uint8_t* const*>(table.data_ptr());
    kv.pages.pages = int(table.size(1)), kv.pages.page_rows = page_rows, kv.pages.row = rb;
    kv.pages.page_bytes = (long long)page_rows * rb;
  }
  if (has(ring)) {
    TORCH_CHECK(ring.dim() == 3 && ring.size(1) == E::kAttnRing && ring.size(2) == rb);
    kv.ring = U(ring), kv.ring_stride = ring.stride(0);
  }
  return kv;
}

torch::Tensor inv_freq() {  // the engine's table (muse's host-built inv_freq), on the device as the model uploads it
  auto t = torch::empty({E::kAttnFreqs}, torch::TensorOptions().dtype(torch::kFloat32));
  E::attn_inv_freq(t.data_ptr<float>());
  return t.to(torch::kCUDA);
}

void rope(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor invf, torch::Tensor cs, int kind) {
  TORCH_CHECK(cs.dtype() == torch::kFloat32 && cs.numel() >= pos.numel() * 2 * E::kAttnFreqs);
  E::attn_rope(rows_of(pos, slot, seq), F(invf), reinterpret_cast<float2*>(cs.data_ptr()), E::AttnKind(kind), st());
}

// q, k, v: bf16 views with row strides; qo may alias q
void prep(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor q, torch::Tensor k, torch::Tensor v,
          bool full, int kvh, int fmt, torch::Tensor table, int page_rows, torch::Tensor ring, torch::Tensor cs,
          torch::Tensor qo, torch::Tensor kvw, int kind) {
  E::AttnIn in;
  in.q = B(q), in.ldq = L(q), in.k = B(k), in.ldk = L(k), in.v = B(v), in.ldv = L(v);
  E::AttnW w;
  w.full = full, w.kvh = kvh;
  E::attn_prep(rows_of(pos, slot, seq), in, w, kv_of(table, page_rows, ring, kvh, fmt),
               has(cs) ? reinterpret_cast<const float2*>(cs.data_ptr()) : nullptr, B(qo), L(qo), U(kvw),
               E::AttnKind(kind), st());
}

int64_t ws_bytes(int M, int kvh) { return int64_t(E::attn_ws_bytes(M, kvh)); }

void core(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, int est, torch::Tensor q, torch::Tensor g, bool full,
          int kvh, int fmt, torch::Tensor table, int page_rows, torch::Tensor ring, torch::Tensor kvw, torch::Tensor ws,
          torch::Tensor y, int kind) {
  E::AttnW w;
  w.full = full, w.kvh = kvh;
  E::attn_core(rows_of(pos, slot, seq, est), B(q), L(q), B(g), L(g), w, kv_of(table, page_rows, ring, kvh, fmt), U(kvw),
               has(ws) ? ws.data_ptr() : nullptr, B(y), L(y), E::AttnKind(kind), st(),
               has(g_cs) ? reinterpret_cast<const float2*>(g_cs.data_ptr()) : nullptr);
}

void ring_store(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, int kvh, int fmt, torch::Tensor ring,
                torch::Tensor kvw) {
  E::AttnW w;
  w.kvh = kvh;
  E::attn_ring_store(rows_of(pos, slot, seq), w, kv_of({}, 0, ring, kvh, fmt), U(kvw), st());
}

// an L2 flush for cold timings: read + write a 64 MiB buffer
torch::Tensor g_flush;
void flush() {
  if (!g_flush.defined()) g_flush = torch::empty({64 << 20}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
  g_flush.add_(1);
}
void patch(std::string name, bool on) { E::patch::set(name, on); }
void dec_nw(int nw) { E::g_attn_dec_nw = nw; }
void dec_cl(int cl) { E::g_attn_dec_cl = cl; }
int cl_max(int fmt) { return E::attn_dec_cl_max(fmt); }
void pmax(int p) { g_pmax = p; }
void core_cs(torch::Tensor cs) { g_cs = cs; }
void wpos(torch::Tensor w) { g_wpos = w; }
void src(torch::Tensor w) { g_src = w; }
// P813 tree_commit's moves: moves [n, 3] int32 (slot, from, to) over the given layer views (G: a page table; S: a ring)
void kv_move(std::vector<torch::Tensor> tables, int page_rows, std::vector<torch::Tensor> rings, int kvh, int fmt,
             torch::Tensor moves) {
  std::vector<E::AttnKv> v;
  for (auto& t : tables) v.push_back(kv_of(t, page_rows, {}, kvh, fmt));
  for (auto& r : rings) v.push_back(kv_of({}, 0, r, kvh, 0));
  auto d = torch::empty({int64_t(v.size() * sizeof(E::AttnKv))}, torch::TensorOptions().dtype(torch::kUInt8));
  std::memcpy(d.data_ptr(), v.data(), v.size() * sizeof(E::AttnKv));
  auto dd = d.to(torch::kCUDA);
  TORCH_CHECK(moves.dtype() == torch::kInt32 && moves.is_cuda());
  E::attn_kv_move(reinterpret_cast<const E::AttnKv*>(dd.data_ptr()), int(v.size()), kvh, moves.data_ptr<int>(),
                  int(moves.numel() / 3), st());
  C10_CUDA_CHECK(cudaStreamSynchronize(st()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("inv_freq", &inv_freq);
  m.def("rope", &rope);
  m.def("prep", &prep);
  m.def("ws_bytes", &ws_bytes);
  m.def("core", &core);
  m.def("ring_store", &ring_store);
  m.def("flush", &flush);
  m.def("patch", &patch);
  m.def("dec_nw", &dec_nw);
  m.def("dec_cl", &dec_cl);
  m.def("cl_max", &cl_max);
  m.def("pmax", &pmax);
  m.def("core_cs", &core_cs);
  m.def("wpos", &wpos);
  m.def("src", &src);
  m.def("kv_move", &kv_move);
  m.attr("DEC_LONG_BF16_W2") = E::kAttnDecLongBf16W2;
  m.attr("RING") = E::kAttnRing;
  m.attr("MAXCH") = E::kAttnMaxCh;
}
