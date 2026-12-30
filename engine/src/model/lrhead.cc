// lrhead.cc — the drafter's head hook (model.h draft_head) and P3370 dfl_lrhead, Mistral 5 Flash P3241 mtp_lrhead's
// design (models/mistral-5-flash model/mtp.cc head_step, tools/draft_lowrank.py, server/lrbuild.py) on the FITQ head:
//   factor  lr_b.bin = B [R][6656] bf16 (the draft states' R principal directions, tools/draft_lowrank.py); A
//           [vocab_r_][R] = this rank's head logits of B's rows (fitq_linear: W · Pᵀ — no decoding of the head
//           outside the engine, one file for every world and rank), kept as its NVFP4 copy (MG15_DRAFT_LR_A=bf16: bf16 —
//           the scores only rank, their values are not used); the head's code bytes as a row-major copy (common
//           kernels/fitq fitq_rows_make). Attached by draft_lr (server/lrbuild.py at the first start, every rank or
//           none) or at load by the test hook MG15_DRAFT_LR=<dir>
//   pass    u = bf16(B · g), scores = A · u (fp32), each row's top K (lr_k: 16,384 list entries a pass over the rows,
//           1,024 … 256 a row — B 1 1,024, B 2 512, B ≥ 4 256 — or MG15_DRAFT_LR_K at every M; common
//           kernels/lrhead lr_topsel — the row −inf), then the listed columns' logits for the draft block's 16 rows
//           (fitq_rerank after fitq_rotate: each bitwise fitq_head's). A draft block's rows share the union of rows 1 …
//           15's lists (row 0, the anchor, is not drafted from: its list is not taken).
// The factor's states (draft_gdump, server/lrbuild.py): the draft rows' g (rows 1 … 15 of each block) appended on the
// device to a ring (lr_rows_append — graph-safe), written to <prefix>.r<rank>.bin when the dump is turned off.
// Test-only (eager draft passes: P751 draft_graph off): MG15_PROF_LRCHK=1 runs the full head beside the shortlist and
// prints a [lrchk] line every 32 passes: rows whose head top 16 (bf16 values, ties to the lower id — cand_pack's muse
// rule) all came through with the head's exact bits, mismatching values, and for both score forms (bf16 A, NVFP4 A) the
// share of rows whose top 16 lies in the own row's top K and in the block's union, and the union's size, K 64 … 1024.
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/mem.h"
#include "kernels/exl3/exl3_dense.h"  // (kExl3Dec: the FITQ library's step kinds)
#include "kernels/fitq/fitq_dense.h"
#include "kernels/lrhead/lrhead.h"
#include "model/model.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
constexpr int kLrK = 1024;    // a row's shortlist at most (lr_topsel's K; the list buffer's width)
constexpr int kLrEnt = 16384;  // list entries a pass (the rows' K by the pass's rows: lr_k)
int lr_k(int M, int fixed) { return fixed ? fixed : std::max(256, std::min(kLrK, kLrEnt / std::max(1, M))); }
template <class T>
T* lr_alloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
const char* env(const char* k) {
  const char* v = std::getenv(k);
  return v && *v ? v : nullptr;
}
bool capturing(cudaStream_t s) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(s, &st));
  return st != cudaStreamCaptureStatusNone;
}
}  // namespace

void Engine::draft_head(const bf16* h, int M, float* out, cudaStream_t s) {
  if (lr_gring_) lr_rows_append(h, M, kHidden, kDflBlock, 1, lr_gring_, lr_gcnt_, lr_gcap_, s);
  if (!W_.fitq) {
    lin_forward_f32(W_.head, h, out, M, s);
    return;
  }
  if (lr_.R && patch::on(patch::dfl_lrhead) && M <= lr_.cap) {
    lin_forward(lr_.b, h, lr_.u, M, s);
    lin_forward_f32(lr_.nv4 ? lr_.a4 : lr_.a, lr_.u, lr_.sc, M, s);
    const int K = lr_k(M, lr_.K);
    lr_topsel(lr_.sc, M, vocab_r_, K, lr_.idx, out, s);
    fitq_rotate(W_.head8, h, M, kHidden, lr_.xh, s);
    fitq_rerank(W_.head8, lr_.rows, lr_.xh, M, kDflBlock, 1, lr_.idx, K, out, vocab_r_, s);
    if (lr_.full) lr_check(h, M, out, s);
    return;
  }
  fitq_head(h, kHidden, M, out, s);  // (the FITQ form: the pack's head, A16)
}

std::string Engine::lr_load(const std::string& dir, bool commit) {
  if (!W_.fitq) return "no FITQ draft head (the NVFP4 checkpoint: its head as it is)";
  if (!dfl_) return "no drafter";
  if (lr_.R) return "a factor is attached already";
  const std::string bf = dir + "/lr_b.bin";
  struct stat stb {};
  if (::stat(bf.c_str(), &stb) != 0) return bf + ": missing";
  const long n = long(stb.st_size), row = long(kHidden) * 2;
  const int R = int(n / row);
  if (n % row || R < 16 || R > 1024 || R % 256) return bf + ": not [R][6656] bf16 (R a multiple of 256)";
  if (!commit) return "";
  std::vector<bf16> B(size_t(R) * kHidden);
  {
    FILE* f = std::fopen(bf.c_str(), "rb");
    const bool ok = f && std::fread(B.data(), 1, size_t(n), f) == size_t(n);
    if (f) std::fclose(f);
    if (!ok) return bf + ": not read";
  }
  const char* ks = env(PLUS_ENV("DRAFT_LR_K"));
  const int K = ks ? std::atoi(ks) : 0;  // (0: lr_k's rule)
  if (ks && (K < 16 || K > kLrK)) qlog::fail("lrhead", "P3370: K %d (16 … 1024)", K);
  const char* af = env(PLUS_ENV("DRAFT_LR_A"));
  const bool nv4 = !(af && std::string(af) == "bf16");
  if (af && nv4 && std::string(af) != "nvfp4") qlog::fail("lrhead", "P3370: MG15_DRAFT_LR_A %s (nvfp4 | bf16)", af);
  const bool chk = env(PLUS_ENV("PROF_LRCHK")) != nullptr;
  const int V = vocab_r_;
  CUDA_CHECK(cudaDeviceSynchronize());  // (no step or draft call in flight)
  // A = this rank's head logits of B's rows: [R][V] fp32 → [V][R] bf16 — the head's calls without a workspace (draft_load
  // runs before the step workspace exists; the same bits by the decode kernel), 64 rows at a time
  bf16* Bd = lr_alloc<bf16>(size_t(R) * kHidden);
  float* Y = lr_alloc<float>(size_t(R) * V);
  CUDA_CHECK(cudaMemcpyAsync(Bd, B.data(), size_t(n), cudaMemcpyHostToDevice, s_));
  for (int r0 = 0; r0 < R; r0 += 64)
    fitq_linear(W_.head8, kExl3Dec, Bd + size_t(r0) * kHidden, std::min(64, R - r0), kHidden, Y + size_t(r0) * V, s_,
                nullptr, V);
  std::vector<float> y(size_t(R) * V);
  CUDA_CHECK(cudaMemcpyAsync(y.data(), Y, y.size() * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  CUDA_CHECK(cudaFree(Bd));
  CUDA_CHECK(cudaFree(Y));
  std::vector<bf16> A(size_t(V) * R);
  for (int r = 0; r < R; r++)
    for (int v = 0; v < V; v++) A[size_t(v) * R + r] = __float2bfloat16(y[size_t(r) * V + v]);
  lr_.b = lin_make(WMat::BF16, R, kHidden, reinterpret_cast<const uint8_t*>(B.data()), nullptr);
  if (!nv4 || chk) lr_.a = lin_make(WMat::BF16, V, R, reinterpret_cast<const uint8_t*>(A.data()), nullptr);
  if (nv4 || chk) lr_.a4 = lin_make_nvfp4(V, R, A.data(), 0);
  lr_.nv4 = nv4;
  lr_.rows = lr_alloc<uint8_t>(fitq_rows_bytes(W_.head8));
  fitq_rows_make(W_.head8, lr_.rows, s_);
  const int cap = c_.slots * kDflBlock;
  lr_.xh = lr_alloc<half>(size_t(cap) * kHidden), lr_.u = lr_alloc<bf16>(size_t(cap) * R);
  lr_.sc = lr_alloc<float>(size_t(cap) * V), lr_.idx = lr_alloc<int>(size_t(cap) * kLrK);
  if (chk) lr_.full = lr_alloc<float>(size_t(cap) * V), lr_.sc2 = lr_alloc<float>(size_t(cap) * V);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  lr_.R = R, lr_.K = K, lr_.cap = cap;
  const double gib = (fitq_rows_bytes(W_.head8) + size_t(V) * R * (nv4 ? 0.5625 : 2.0) + size_t(R) * kHidden * 2 +
                      size_t(cap) * (kHidden * 2 + R * 2 + V * 4 + kLrK * 4)) / double(1 << 30);
  qlog::ok("lrhead", "rank %d · P3370 draft head shortlist · %s: rank-%d factor (A %s [%d][%d], B bf16) · top %d a row (−1: 16,384 entries a pass, 256 … 1,024 a row) "
           "· the head's rows copy %.2f GiB · %.2f GiB in all%s", c_.rank, dir.c_str(), R, nv4 ? "NVFP4" : "bf16", V, R,
           K ? K : -1, fitq_rows_bytes(W_.head8) / double(1 << 30), gib, chk ? " · MG15_PROF_LRCHK (both A forms, the full head)" : "");
  return "";
}

void Engine::lr_attach_env() {
  const char* dir = env(PLUS_ENV("DRAFT_LR"));  // (the test hook: the factor at load)
  if (!dir || !patch::on(patch::dfl_lrhead)) return;
  const std::string why = lr_load(dir, true);
  if (!why.empty()) qlog::fail("lrhead", "P3370 (MG15_DRAFT_LR): %s", why.c_str());
}

std::string Engine::draft_lr(const std::string& dir, long tag) {
  std::string why = dir.empty() ? "no factor files" : lr_load(dir, false);
  const auto ok = all_ranks(*comm_, why.empty() ? 1.f : 0.f, s_);
  const auto tg = all_ranks(*comm_, float(tag & 0xffffff), s_);
  for (size_t r = 0; r < ok.size(); r++)
    if (ok[r] < 0.5) return why.empty() ? "rank " + std::to_string(r) + ": no factor files of its own" : why;
  why = lr_load(dir, true);
  if (!why.empty()) qlog::fail("lrhead", "P3370: %s (after every rank checked its files)", why.c_str());
  if (*std::min_element(tg.begin(), tg.end()) != *std::max_element(tg.begin(), tg.end()))
    qlog::warn("lrhead", "rank%d · P3370: the ranks' factors differ (each built from its own draft states)", c_.rank);
  return "";
}

long Engine::draft_gdump_rows() {
  if (!lr_gcnt_) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&n, lr_gcnt_, 4, cudaMemcpyDeviceToHost));
  return std::min<long>(n, lr_gcap_);
}

void Engine::draft_gdump(const std::string& prefix, int cap) {
  CUDA_CHECK(cudaDeviceSynchronize());  // (no draft call in flight)
  if (lr_gring_) {  // off (or a new dump): the ring's rows to <prefix>.r<rank>.bin, the ring freed
    const long n = draft_gdump_rows();
    std::vector<bf16> h(size_t(n) * kHidden);
    if (n) CUDA_CHECK(cudaMemcpy(h.data(), lr_gring_, h.size() * 2, cudaMemcpyDeviceToHost));
    const std::string f = lr_gpath_ + ".r" + std::to_string(c_.rank) + ".bin";
    if (FILE* fh = std::fopen(f.c_str(), "wb")) std::fwrite(h.data(), 2, h.size(), fh), std::fclose(fh);
    else qlog::warn("lrhead", "draft_gdump: %s not writable", f.c_str());
    CUDA_CHECK(cudaFree(lr_gring_));
    CUDA_CHECK(cudaFree(lr_gcnt_));
    lr_gring_ = nullptr, lr_gcnt_ = nullptr;
  }
  lr_gpath_ = prefix;
  if (prefix.empty() || cap <= 0) return;
  lr_gcap_ = cap;
  lr_gring_ = lr_alloc<bf16>(size_t(cap) * kHidden);
  lr_gcnt_ = lr_alloc<unsigned>(1);
  if (dfl_) dfl_->d.drop_graphs();  // (draft graphs captured before: without the ring's kernel)
}

void Engine::lr_check(const bf16* h, int M, const float* out, cudaStream_t s) {
  if (capturing(s)) qlog::fail("lrhead", "MG15_PROF_LRCHK: eager draft passes only (P751 draft_graph off)");
  const int V = vocab_r_;
  fitq_head(h, kHidden, M, lr_.full, s);
  lin_forward_f32(lr_.nv4 ? lr_.a : lr_.a4, lr_.u, lr_.sc2, M, s);  // (the other form's scores)
  const size_t n = size_t(M) * V;
  std::vector<float> full(n), mine(n), sa(n), sb(n);
  CUDA_CHECK(cudaMemcpyAsync(full.data(), lr_.full, n * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(mine.data(), out, n * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync((lr_.nv4 ? sb : sa).data(), lr_.sc, n * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync((lr_.nv4 ? sa : sb).data(), lr_.sc2, n * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  constexpr int NK = 5, KS[NK] = {64, 128, 256, 512, 1024};
  static double rows = 0, exact = 0, bad = 0, finite = 0, own[2][NK] = {}, uni[2][NK] = {}, usz[2][NK] = {}, blocks = 0;
  static long calls = 0;
  auto bfv = [](float x) { return __bfloat162float(__float2bfloat16(x)); };
  std::vector<int> ord(V);
  std::vector<char> mark(V);
  for (int g0 = 0; g0 < M; g0 += kDflBlock) {
    const int R = std::min(kDflBlock, M - g0);
    if (R < 2) continue;
    // the K-th largest score of each list row (both forms), for own / union membership
    std::vector<float> thr[2];
    for (int f = 0; f < 2; f++) {
      thr[f].assign(size_t(R) * NK, 0.f);
      const std::vector<float>& S = f ? sb : sa;
      for (int r = 1; r < R; r++) {
        std::vector<float> c(S.begin() + size_t(g0 + r) * V, S.begin() + size_t(g0 + r + 1) * V);
        std::partial_sort(c.begin(), c.begin() + std::min(KS[NK - 1], V), c.end(), std::greater<float>());
        for (int k = 0; k < NK; k++) thr[f][size_t(r) * NK + k] = c[std::min(KS[k], V) - 1];
      }
      for (int k = 0; k < NK; k++) {  // the block's union size
        std::fill(mark.begin(), mark.end(), 0);
        long u = 0;
        for (int r = 1; r < R; r++) {
          const float* sr = S.data() + size_t(g0 + r) * V;
          const float t = thr[f][size_t(r) * NK + k];
          for (int v = 0; v < V; v++)
            if (sr[v] >= t && !mark[v]) mark[v] = 1, u++;
        }
        usz[f][k] += double(u);
      }
    }
    blocks++;
    for (int r = 1; r < R; r++) {
      const float* fr = full.data() + size_t(g0 + r) * V;
      const float* mr = mine.data() + size_t(g0 + r) * V;
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(), [&](int a, int b) {
        const float x = bfv(fr[a]), y = bfv(fr[b]);
        return x > y || (x == y && a < b);
      });
      bool ok = true;
      for (int j = 0; j < 16; j++) ok &= std::memcmp(&fr[ord[j]], &mr[ord[j]], 4) == 0;
      exact += ok;
      for (int v = 0; v < V; v++)
        if (std::isfinite(mr[v])) finite++, bad += std::memcmp(&fr[v], &mr[v], 4) != 0;
      for (int f = 0; f < 2; f++) {
        const std::vector<float>& S = f ? sb : sa;
        for (int k = 0; k < NK; k++) {
          bool o = true, u = true;
          for (int j = 0; j < 16; j++) {
            const int id = ord[j];
            o &= S[size_t(g0 + r) * V + id] >= thr[f][size_t(r) * NK + k];
            bool any = false;
            for (int q = 1; q < R && !any; q++) any = S[size_t(g0 + q) * V + id] >= thr[f][size_t(q) * NK + k];
            u &= any;
          }
          own[f][k] += o, uni[f][k] += u;
        }
      }
      rows++;
    }
  }
  if (++calls % 32) return;
  std::string line;
  char b[160];
  for (int f = 0; f < 2; f++) {
    line += f ? " · A nvfp4" : " · A bf16";
    for (int k = 0; k < NK; k++) {
      std::snprintf(b, sizeof b, " K%d own %.4f union %.4f (%.0f)", KS[k], own[f][k] / rows, uni[f][k] / rows,
                    usz[f][k] / std::max(1.0, blocks));
      line += b;
    }
  }
  qlog::info("lrchk", "rank %d · %ld passes %.0f rows · K %d (%s): top 16 exact %.4f · values off %.0f of %.0f%s", c_.rank,
             calls, rows, lr_.K, lr_.nv4 ? "nvfp4" : "bf16", exact / std::max(1.0, rows), bad, finite, line.c_str());
}

}  // namespace PLUS_NS
