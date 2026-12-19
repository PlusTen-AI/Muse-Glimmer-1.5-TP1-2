// vision.cc — Muse Glimmer 1.5's vision path on this rank (vision.h has the forward and its sources; the ops' float
// operations in kernels/vision/tower.h). Skeleton after Mistral 5 Nano's model/vision.cc (donor buffers, taps, staging)
// with GLM-5.3-Flash's vision loading (MXFP8 attention projections on kernels/gemm, NVFP4 W4A16 packing).
#include "model/vision.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
const std::string V = "model.vision_tower.", L = "model.vision_tower.layers.";
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
constexpr int kTileCap = Vision::kMaxPatches / vit::kQTile + Vision::kMaxPatches / 4 + 16;
// config vision_config.layer_types: window ×3 then full, 12 times, then window, full (layers 3, 7, …, 47, 49 full)
bool full_layer(int i) { return i == vis::kDepth - 1 || i % 4 == 3; }

// fp32 operations one at a time, rounded as torch / numpy round them (no contraction into a fused multiply-add)
float f_mul(float a, float b) {
  volatile float r = a * b;
  return r;
}
float f_add(float a, float b) {
  volatile float r = a + b;
  return r;
}
float f_sub(float a, float b) {
  volatile float r = a - b;
  return r;
}

// SGLang muse_glimmer_bilinear_pos_embed_lookup (ij order, use_ij_pos_encoding) for an h × w grid, one axis:
// g = (i + 0.5) · fp32(side / n) − 0.5, floor, frac = g − floor, validity before the clamp
struct Axis {
  std::vector<int> lo, hi;
  std::vector<float> frac;
  std::vector<char> vlo, vhi;
};
Axis axis(int n) {
  Axis a;
  const float sc = float(double(vis::kPosSide) / double(n));
  for (int i = 0; i < n; i++) {
    const float g = f_sub(f_mul(f_add(float(i), 0.5f), sc), 0.5f);
    const float fl = std::floor(g);
    const int lo = int(fl), hi = lo + 1;
    a.frac.push_back(f_sub(g, fl));
    a.vlo.push_back(lo >= 0 && lo <= vis::kPosSide - 1);
    a.vhi.push_back(hi >= 0 && hi <= vis::kPosSide - 1);
    a.lo.push_back(std::min(std::max(lo, 0), vis::kPosSide - 1));
    a.hi.push_back(std::min(std::max(hi, 0), vis::kPosSide - 1));
  }
  return a;
}
}  // namespace

bool Vision::present(const Weights& w) {
  const std::string n = V + "patch_embedder.patch_embedding.weight";
  return w.has(n) && w.local_bytes(n) > 0;
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

void* Vision::wdev(const void* host, size_t bytes) {
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(bytes, 16)));
  allocs_.push_back(d);
  wbytes_ += bytes;
  CUDA_CHECK(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
  return d;
}

const bf16* Vision::vec(const Weights& W, const std::string& name, size_t elems) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  const auto& ti = W.info(name);
  if (ti.dtype != "BF16") qlog::fail("vision", "%s: dtype %s (bf16 expected)", name.c_str(), ti.dtype.c_str());
  const auto b = W.slice(name);
  if (b.size() != elems * 2)
    qlog::fail("vision", "%s: %zu bytes on this rank, expected %zu (whole)", name.c_str(), b.size(), elems * 2);
  return static_cast<const bf16*>(wdev(b.data(), b.size()));
}

// a bf16 [n][k] weight (no bias), K zero-padded to k_pad
vis::VLin Vision::bf16_lin(const Weights& W, const std::string& name, int n, int k, int k_pad) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  std::vector<int64_t> sh;
  const auto b = W.slice(name, &sh);
  if (W.info(name).dtype != "BF16" || sh != std::vector<int64_t>{n, k})
    qlog::fail("vision", "%s: shape / dtype (bf16 [%d, %d] expected, whole on this rank)", name.c_str(), n, k);
  vis::VLin Lw;
  Lw.fmt = vis::kWBf16, Lw.n = n, Lw.k = k_pad;
  std::vector<uint8_t> pk(vis::vlin_wbytes(vis::kWBf16, n, k_pad));
  vis::vlin_pack_bf16(n, k_pad, k, reinterpret_cast<const uint16_t*>(b.data()), pk.data());
  const std::vector<float> al(n, 1.f), bi(n, 0.f);
  Lw.w = static_cast<uint8_t*>(wdev(pk.data(), pk.size()));
  Lw.alpha = static_cast<float*>(wdev(al.data(), size_t(n) * 4));
  Lw.bias = static_cast<float*>(wdev(bi.data(), size_t(n) * 4));
  return Lw;
}

// a W4A16 NVFP4 linear: pre.weight U8 [n][k/2], pre.weight_scale e4m3 [n][k/16], pre.weight_scale_2 F32, pre.bias BF16
vis::VLin Vision::nvfp4_lin(const Weights& W, const std::string& pre, int n, int k) {
  auto get = [&](const std::string& nm, const char* dt, size_t want) {
    if (!W.has(nm)) qlog::fail("vision", "%s: not in the tensor table", nm.c_str());
    if (W.info(nm).dtype != dt) qlog::fail("vision", "%s: dtype %s, want %s", nm.c_str(), W.info(nm).dtype.c_str(), dt);
    auto b = W.slice(nm);
    if (b.size() != want) qlog::fail("vision", "%s: %zu bytes, want %zu (whole on this rank)", nm.c_str(), b.size(), want);
    return b;
  };
  const auto c = get(pre + ".weight", "U8", size_t(n) * k / 2);
  const auto sc = get(pre + ".weight_scale", "F8_E4M3", size_t(n) * k / 16);
  const auto s2 = get(pre + ".weight_scale_2", "F32", 4);
  const auto bb = get(pre + ".bias", "BF16", size_t(n) * 2);
  float g;
  std::memcpy(&g, s2.data(), 4);
  vis::VLin Lw;
  Lw.fmt = vis::kWNvfp4, Lw.n = n, Lw.k = k;
  std::vector<uint8_t> w(vis::vlin_wbytes(Lw.fmt, n, k)), s(vis::vlin_sbytes(Lw.fmt, n, k));
  vis::vlin_pack_nvfp4(n, k, c.data(), sc.data(), w.data(), s.data());
  std::vector<float> al(n, 128.f * g), bi(n);  // the 2^7 the dequant leaves on the sum (exact)
  for (int f = 0; f < n; f++) {
    uint16_t u;
    std::memcpy(&u, bb.data() + 2 * size_t(f), 2);
    const uint32_t x = uint32_t(u) << 16;
    std::memcpy(&bi[f], &x, 4);
  }
  Lw.w = static_cast<uint8_t*>(wdev(w.data(), w.size()));
  Lw.s = static_cast<uint8_t*>(wdev(s.data(), s.size()));
  Lw.alpha = static_cast<float*>(wdev(al.data(), size_t(n) * 4));
  Lw.bias = static_cast<float*>(wdev(bi.data(), size_t(n) * 4));
  return Lw;
}

Vision::Vision(const Init& in) : s_(in.s), stage_rows_(in.stage_rows) {
  using namespace vis;
  const Weights& W = *in.w;
  if (!present(W)) qlog::fail("vision", "the tensor table does not place model.vision_tower.* on this rank");
  if (stage_rows_ <= 0) qlog::fail("vision", "init: stage rows %d", stage_rows_);
  patch_ = bf16_lin(W, V + "patch_embedder.patch_embedding.weight", kDim, kPatchFeat, kPatchLd);
  pos_tab_ = vec(W, V + "patch_embedder.position_embedding_table.weight", size_t(kPosSide) * kPosSide * kDim);
  pre_w_ = vec(W, V + "ln_pre.weight", kDim), pre_b_ = vec(W, V + "ln_pre.bias", kDim);
  post_w_ = vec(W, V + "ln_post.weight", kDim), post_b_ = vec(W, V + "ln_post.bias", kDim);
  B_.resize(kDepth);
  for (int i = 0; i < kDepth; i++) {
    const std::string p = L + std::to_string(i) + ".";
    Block& b = B_[i];
    b.n1w = vec(W, p + "norm1.weight", kDim), b.n1b = vec(W, p + "norm1.bias", kDim);
    b.n2w = vec(W, p + "norm2.weight", kDim), b.n2b = vec(W, p + "norm2.bias", kDim);
    b.qkv = gemm_upload(W, {p + "attn.q_proj.weight", p + "attn.k_proj.weight", p + "attn.v_proj.weight"});
    b.proj = gemm_upload(W, {p + "attn.proj.weight"});
    b.fc2 = gemm_upload(W, {p + "mlp.fc2.weight"});
    if (b.qkv.fmt != kGemmMxfp8A8 || b.qkv.n != kQkv || b.qkv.k != kDim || b.proj.fmt != kGemmMxfp8A8 ||
        b.proj.n != kDim || b.fc2.fmt != kGemmMxfp8A8 || b.fc2.n != kDim || b.fc2.k != kInter)
      qlog::fail("vision", "block %d: MXFP8 q/k/v, proj, fc2 expected (fmt %d / %d / %d)", i, b.qkv.fmt, b.proj.fmt,
                 b.fc2.fmt);
    wbytes_ += size_t(b.qkv.npad) * b.qkv.k * 33 / 32 + size_t(b.proj.npad) * b.proj.k * 33 / 32 +
               size_t(b.fc2.npad) * b.fc2.k * 33 / 32;
    {  // q ‖ k ‖ v bias [4608]
      std::vector<uint8_t> qb;
      for (const char* x : {"q_proj", "k_proj", "v_proj"}) {
        const std::string n = p + "attn." + x + ".bias";
        if (!W.has(n) || W.info(n).dtype != "BF16") qlog::fail("vision", "%s: missing or not bf16", n.c_str());
        const auto v = W.slice(n);
        if (v.size() != size_t(kDim) * 2) qlog::fail("vision", "%s: %zu bytes", n.c_str(), v.size());
        qb.insert(qb.end(), v.begin(), v.end());
      }
      b.qkv_b = static_cast<const bf16*>(wdev(qb.data(), qb.size()));
    }
    b.proj_b = vec(W, p + "attn.proj.bias", kDim);
    b.fc2_b = vec(W, p + "mlp.fc2.bias", kDim);
    b.fc1 = nvfp4_lin(W, p + "mlp.fc1", kInter, kDim);
  }
  if (W.has(L + std::to_string(kDepth) + ".norm1.weight"))
    qlog::fail("vision", "more than %d tower layers in the table", kDepth);
  a1_ = bf16_lin(W, "model.vision_adapter.fc1.weight", kProj, kShuf, kShuf);
  a2_ = bf16_lin(W, "model.vision_adapter.fc2.weight", kProj, kProj, kProj);
  prj_ = bf16_lin(W, "model.vision_projection.weight", kOut, kProj, kProj);

  // the call's buffers: donors first (largest first, first fit), the rest of its own. Aliases: the processor rows
  // [P][1176] in Q3, the packed patch rows [P][1216] and the attention output in N; the shuffle [L][6144] at Q3's start
  // and the projection [L][6656] after kMaxPatches · 1536 of Q3; the adapter's fc1 in A, its fc2 in R.
  const size_t P = kMaxPatches;
  static_assert(kPatchLd <= kDim, "patch rows in N");
  static_assert(size_t(kMaxOut) * kShuf <= size_t(kMaxPatches) * kDim, "shuffle rows at Q3's start");
  static_assert(size_t(kMaxPatches) * kDim + size_t(kMaxOut) * kOut <= size_t(kMaxPatches) * kQkv, "projection in Q3");
  static_assert(size_t(kMaxOut) * kProj <= size_t(kMaxPatches) * kDim, "adapter rows in A / R");
  struct Need {
    void** p;
    size_t bytes;
  };
  std::vector<Need> need = {{reinterpret_cast<void**>(&R_), P * kDim * 2},
                            {reinterpret_cast<void**>(&A_), P * kDim * 2},
                            {reinterpret_cast<void**>(&N_), P * kDim * 2},
                            {reinterpret_cast<void**>(&Q3_), P * kQkv * 2},
                            {reinterpret_cast<void**>(&H_), size_t(kMlpRows) * kInter * 2}};
  std::sort(need.begin(), need.end(), [](const Need& a, const Need& b) { return a.bytes > b.bytes; });
  std::vector<std::pair<char*, size_t>> dn;
  for (auto& [p, b] : in.donors) {
    char* a = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
    const size_t skip = size_t(a - static_cast<char*>(p));
    if (p && b > skip) dn.push_back({a, b - skip});
  }
  std::sort(dn.begin(), dn.end(), [](auto& a, auto& b) { return a.second > b.second; });
  size_t in_donors = 0, own_calls = 0;
  for (auto& x : need) {
    bool placed = false;
    for (auto& d : dn)
      if (d.second >= x.bytes) {
        *x.p = d.first;
        const size_t u = std::min(d.second, up(x.bytes));
        d.first += u, d.second -= u, in_donors += x.bytes, placed = true;
        break;
      }
    if (!placed) *x.p = own(x.bytes), own_calls += x.bytes;
  }
  ws_att_ = gemm_ws_alloc(kMaxPatches, kDim, 0);
  ws_fc2_ = gemm_ws_alloc(kMlpRows, kInter, 0);
  obytes_ += (P * kDim + size_t(kMlpRows) * kInter) * 33 / 32;
  // persistent: the row maps, the tiles, the output, the staging rows, the rope tables
  orig_ = static_cast<int*>(own(P * sizeof(int)));
  pidx_ = static_cast<int4*>(own(P * sizeof(int4)));
  pwt_ = static_cast<float4*>(own(P * sizeof(float4)));
  pos_ = static_cast<short2*>(own(P * sizeof(short2)));
  shuf_ = static_cast<int*>(own(P * sizeof(int)));  // ≤ 4 ints an image row (P/4 rows), 16 a video row (P/16 rows)
  tiles_full_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  tiles_win_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  out_ = static_cast<bf16*>(own(size_t(kMaxOut) * kOut * 2));
  stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * kOut * 2));
  {  // 1 / theta^(arange(0, 48, 2) / 48), fp32 — MuseGlimmerVisionRotaryEmbedding's buffer as torch computes it on the
     // cpu (aarch64, torch 2.15: its pow differs from libm's powf in 1 of the 24 values, j = 10 — so the values, not
     // the formula; engine/tests/test_vision.py checks them against the module's)
    static const uint32_t kInv[kRopeSlots] = {
        0x3f800000u, 0x3f2e6928u, 0x3eeda63cu, 0x3ea1e89bu, 0x3e5c9d35u, 0x3e164d7au,
        0x3dcccccdu, 0x3d8b8754u, 0x3d3e1e95u, 0x3d0186e3u, 0x3cb07dc7u, 0x3c707bf6u,
        0x3c23d70au, 0x3bdf3ee9u, 0x3b98187au, 0x3b4f3e38u, 0x3b0d3169u, 0x3ac0632eu,
        0x3a83126fu, 0x3a3298bau, 0x39f35a5cu, 0x39a5cb60u, 0x3961e8a7u, 0x3919e8f2u};
    inv_h_.resize(kRopeSlots);
    std::memcpy(inv_h_.data(), kInv, sizeof(kInv));
  }
  norm_ = static_cast<float*>(own(3 * 256 * 4));
  {
    std::vector<float> t(3 * 256);
    for (int c = 0; c < 3; c++)  // media.py norm_table: (v − f32(0.5 · 255)) / f32(0.5 · 255)
      for (int v = 0; v < 256; v++) t[c * 256 + v] = (float(v) - 127.5f) / 127.5f;
    set_norm(t.data());
  }
  float* inv_d = static_cast<float*>(own(kRopeSlots * 4));
  CUDA_CHECK(cudaMemcpy(inv_d, inv_h_.data(), kRopeSlots * 4, cudaMemcpyHostToDevice));
  cos_ = static_cast<bf16*>(own(size_t(kRopeRows) * kRopeSlots * 2));
  sin_ = static_cast<bf16*>(own(size_t(kRopeRows) * kRopeSlots * 2));
  rope_table(inv_d, cos_, sin_, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const double G = 1073741824.0;
  qlog::ok("vision", "perception tower %d layers + adapter + projection · weights %.3f GiB · own buffers %.3f GiB (out, "
           "staging %d rows, GEMM scratch%s) · %.3f GiB of the call's buffers in the prefill activations", kDepth,
           wbytes_ / G, obytes_ / G, stage_rows_,
           own_calls ? (", " + std::to_string(own_calls >> 20) + " MiB of the call's").c_str() : "", in_donors / G);
}

void Vision::set_norm(const float* table) {
  norm_h_.assign(table, table + 3 * 256);
  CUDA_CHECK(cudaMemcpy(norm_, norm_h_.data(), 3 * 256 * 4, cudaMemcpyHostToDevice));
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (cudaEvent_t e : ev_) cudaEventDestroy(e);
  for (auto& b : B_) gemm_free(b.qkv), gemm_free(b.proj), gemm_free(b.fc2);
  gemm_ws_free(ws_att_), gemm_ws_free(ws_fc2_);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
}

void Vision::tap(const std::string& name, const bf16* src, long rows, long cols) {
  if (!taps_on_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
  const size_t bytes = size_t(rows) * cols * 2;
  if (t->cap < bytes) {
    if (t->d) CUDA_CHECK(cudaFree(t->d));
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
    t->cap = bytes;
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::set_prof(bool on) {
  prof_on_ = on;
  ev_n_ = 0;
  if (on) prof_acc_.clear();
}

float Vision::bench_fc1(int form, int M, int reps) {
  if (M <= 0 || M > kMlpRows) throw std::invalid_argument("vision: bench_fc1 rows");
  const float ms = vis::bench_gemm(B_[0].fc1, N_, vis::kDim, M, H_, ws_fc2_.q, static_cast<uint8_t*>(ws_fc2_.qs),
                                   form, reps, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return ms;
}

void Vision::mark(const char* stage) {
  if (!prof_on_) return;
  if (ev_n_ == ev_.size()) {
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e));
    ev_.push_back(e), ev_name_.push_back(nullptr);
  }
  CUDA_CHECK(cudaEventRecord(ev_[ev_n_], s_));
  ev_name_[ev_n_++] = stage;
}

void Vision::prof_add(const std::string& stage, double ms) {
  for (auto& [n, v] : prof_acc_)
    if (n == stage) {
      v += ms;
      return;
    }
  prof_acc_.push_back({stage, ms});
}

void Vision::encode(const std::vector<VisItem>& items) {
  using namespace vis;
  const auto t_host = std::chrono::steady_clock::now();
  // P2934 vit_q128 (attention CTAs of 128 query rows), P2935 vis_fc1_q8 (fc1's GELU written as fc2's MXFP8 activation),
  // P2936 vis_ln_q8 (norm1 written as the qkv GEMM's MXFP8 activation) — each the same bits as the base
  // P2937 vis_fc1_w4 (fc1 in kernels/linear P004's schedule), P2938 vis_rope_v (rope 8 pairs a thread), P2939 vit_turns
  // (the attention's two 4-warp halves taking turns: q_rows 128)
  const bool q128 = patch::on(patch::vit_q128), fc1q = patch::on(patch::vis_fc1_q8),
             lnq = patch::on(patch::vis_ln_q8), w4 = patch::on(patch::vis_fc1_w4),
             ropev = patch::on(patch::vis_rope_v), turns = patch::on(patch::vit_turns),
             q8out = turns && patch::on(patch::vit_q8out);  // P2940 (with P2939): the attention writes proj's MXFP8
  const int qrows = q128 || turns ? 128 : vit::kQTile;
  out_n_ = 0;
  off_.clear();
  if (items.empty() || int(items.size()) > kMaxItems)
    throw std::invalid_argument("vision: " + std::to_string(items.size()) + " items a call (1 … " +
                                std::to_string(kMaxItems) + ")");
  long P = 0;
  for (const auto& it : items) {
    const int m = it.video ? 4 : 2;
    if (!it.pix == !it.bytes || it.t < 1 || (!it.video && it.t != 1) || it.h < m || it.w < m || it.h % m || it.w % m ||
        it.h > kMaxSide || it.w > kMaxSide)
      throw std::invalid_argument("vision: " + std::string(it.video ? "video" : "image") + " grid " +
                                  std::to_string(it.t) + "×" + std::to_string(it.h) + "×" + std::to_string(it.w) +
                                  " (one of bytes / pix; image: t 1, h and w even; video: h and w multiples of 4; "
                                  "sides ≤ 8192)");
    P += long(it.t) * it.h * it.w;
  }
  if (P > kMaxPatches)
    throw std::invalid_argument("vision: " + std::to_string(P) + " patches a call (at most " +
                                std::to_string(kMaxPatches) + ")");
  // the row maps (host): window order, its inverse, positions, the position-table corners, the sequences, the shuffle
  const int Pi = int(P);
  std::vector<int> orig, inv(P), seq_full, seq_win, shuf;
  std::vector<int4> pidx(P);
  std::vector<float4> pwt(P);
  std::vector<short2> pos(P);
  std::vector<int> shuf_at;  // each item's first int of the shuffle map
  orig.reserve(P);
  {
    int base = 0;
    for (const auto& it : items) {
      const Axis ah = axis(it.h), aw = axis(it.w);
      const int nwh = (it.h + kWin - 1) / kWin, nww = (it.w + kWin - 1) / kWin;
      for (int f = 0; f < it.t; f++) {
        const int fb = base + f * it.h * it.w;
        seq_full.push_back(it.h * it.w);
        for (int wh = 0; wh < nwh; wh++)
          for (int ww = 0; ww < nww; ww++) {
            const int r1 = std::min(it.h, (wh + 1) * kWin), c1 = std::min(it.w, (ww + 1) * kWin);
            seq_win.push_back((r1 - wh * kWin) * (c1 - ww * kWin));
            for (int r = wh * kWin; r < r1; r++)
              for (int c = ww * kWin; c < c1; c++) {
                const int j = int(orig.size());
                orig.push_back(fb + r * it.w + c);
                pos[j] = make_short2(short(c + 1), short(r + 1));  // (width, height) + 1
                const float hf = ah.frac[r], wf = aw.frac[c], h1 = f_sub(1.f, hf), w1 = f_sub(1.f, wf);
                pidx[j] = make_int4(ah.lo[r] * kPosSide + aw.lo[c], ah.lo[r] * kPosSide + aw.hi[c],
                                    ah.hi[r] * kPosSide + aw.lo[c], ah.hi[r] * kPosSide + aw.hi[c]);
                pwt[j] = make_float4(f_mul(h1, w1) * float(ah.vlo[r] && aw.vlo[c]),
                                     f_mul(h1, wf) * float(ah.vlo[r] && aw.vhi[c]),
                                     f_mul(hf, w1) * float(ah.vhi[r] && aw.vlo[c]),
                                     f_mul(hf, wf) * float(ah.vhi[r] && aw.vhi[c]));
              }
          }
      }
      base += it.t * it.h * it.w;
    }
    for (int j = 0; j < Pi; j++) inv[orig[j]] = j;
    base = 0;
    int out = 0;
    for (const auto& it : items) {
      off_.push_back(out);
      shuf_at.push_back(int(shuf.size()));
      for (int f = 0; f < it.t; f++) {
        const int fb = base + f * it.h * it.w;
        if (!it.video) {  // 2 × 2 blocks of patches, k = 2·ir + ic
          for (int bi = 0; bi < it.h / 2; bi++)
            for (int bj = 0; bj < it.w / 2; bj++, out++)
              for (int k = 0; k < 4; k++) shuf.push_back(inv[fb + (2 * bi + k / 2) * it.w + 2 * bj + k % 2]);
        } else {  // 2 × 2 blocks of pooled cells, each the mean of its 2 × 2 patches (row-major)
          for (int bi = 0; bi < it.h / 4; bi++)
            for (int bj = 0; bj < it.w / 4; bj++, out++)
              for (int k = 0; k < 4; k++) {
                const int ph = 2 * bi + k / 2, pw = 2 * bj + k % 2;
                for (int q = 0; q < 4; q++) shuf.push_back(inv[fb + (2 * ph + q / 2) * it.w + 2 * pw + q % 2]);
              }
        }
      }
      base += it.t * it.h * it.w;
    }
    out_n_ = out;
  }
  orig_h_ = orig;
  std::vector<int> tf(size_t(kTileCap) * 4), tw(size_t(kTileCap) * 4);
  const int ntf = vit::attn_tiles(seq_full.data(), int(seq_full.size()), tf.data(), kTileCap, qrows);
  const int ntw = vit::attn_tiles(seq_win.data(), int(seq_win.size()), tw.data(), kTileCap, qrows);
  if (prof_on_)
    prof_add("host maps", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host).count());
  mark(nullptr);
  CUDA_CHECK(cudaMemcpyAsync(orig_, orig.data(), P * sizeof(int), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(pidx_, pidx.data(), P * sizeof(int4), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(pwt_, pwt.data(), P * sizeof(float4), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(pos_, pos.data(), P * sizeof(short2), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(shuf_, shuf.data(), shuf.size() * sizeof(int), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(tiles_full_, tf.data(), size_t(ntf) * 16, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(tiles_win_, tw.data(), size_t(ntw) * 16, cudaMemcpyHostToDevice, s_));
  {  // the processor's rows (in their order) into Q3 — bf16 rows at its start, byte rows after kMaxPatches bf16 rows
     // (row r of the call at r either way) —, then packed in the window order into N, item by item (an item's window
     // rows are contiguous)
    static_assert(size_t(kMaxPatches) * kPatchFeat * 3 <= size_t(kMaxPatches) * kQkv * 2, "both stagings in Q3");
    uint8_t* by = reinterpret_cast<uint8_t*>(Q3_ + size_t(kMaxPatches) * kPatchFeat);
    size_t r = 0;
    for (const auto& it : items) {
      const size_t n = size_t(it.t) * it.h * it.w;
      if (it.bytes)
        CUDA_CHECK(cudaMemcpyAsync(by + r * kPatchFeat, it.bytes, n * kPatchFeat, cudaMemcpyHostToDevice, s_));
      else
        CUDA_CHECK(cudaMemcpyAsync(Q3_ + r * kPatchFeat, it.pix, n * kPatchFeat * 2, cudaMemcpyHostToDevice, s_));
      if (it.bytes)
        pack_bytes(by, norm_, orig_ + r, int(n), N_ + r * kPatchLd, s_);
      else
        pack(Q3_, orig_ + r, int(n), N_ + r * kPatchLd, s_);
      r += n;
    }
  }
  mark("upload+pack");
  gemm(patch_, N_, kPatchLd, Pi, A_, kDim, kVBf16, s_);
  mark("patch");
  tap("patch", A_, P, kDim);
  pos_ln(A_, pidx_, pwt_, pos_tab_, pre_w_, pre_b_, R_, Pi, s_);
  mark("pos_ln");
  tap("embed", R_, P, kDim);
  vit::AttnShape sh{kHeads, kQkv, kDim, 2 * kDim, kDim};
  sh.head_dim = kHeadDim;
  sh.q_rows = qrows;
  sh.turns = turns;
  if (q8out) sh.q8 = ws_att_.q, sh.q8s = static_cast<uint8_t*>(ws_att_.qs);  // (qkv's activation, read before)
  // an MXFP8 W8A8 projection with its bias (kEpiAdd, lde 0): the activation quantized into ws (ActMxBc — what gemm()
  // does with a bf16 activation: the same two launches), or already quantized there (P2935 / P2936)
  auto mxq = [&](const bf16* x, int ldx, int M, int k, GemmWs& ws, const char* stage) {
    gemm_act_quant(kGemmMxfp8A8, x, ldx, M, k, ws.q, k, ws.qs, s_);
    mark(stage);
  };
  auto mx = [&](const GemmLin& Lw, int M, bf16* y, const bf16* bias, GemmWs& ws, const char* stage) {
    GemmOut o;
    o.L = &Lw, o.y = y, o.ldy = Lw.n, o.epi = kEpiAdd, o.e = bias, o.lde = 0;
    PLUS_NS::gemm(kGemmPrefill, o, gemm_aq(ws.q, ws.qs, Lw.k), M, ws, s_);
    mark(stage);
  };
  for (int i = 0; i < kDepth; i++) {
    const Block& b = B_[i];
    if (lnq) {  // r += the previous block's MLP, then norm1 (as qkv's MXFP8 activation)
      add_ln_q8(R_, i ? A_ : nullptr, b.n1w, b.n1b, ws_att_.q, static_cast<uint8_t*>(ws_att_.qs), Pi, s_);
      mark("ln1");
    } else {
      add_ln(R_, i ? A_ : nullptr, b.n1w, b.n1b, N_, Pi, s_);
      mark("ln1");
      mxq(N_, kDim, Pi, kDim, ws_att_, "qkv.q");
    }
    if (taps_on_ && i) tap("block" + std::to_string(i - 1), R_, P, kDim);
    mx(b.qkv, Pi, Q3_, b.qkv_b, ws_att_, "qkv");
    rope(Q3_, Pi, pos_, cos_, sin_, s_, ropev);
    mark("rope");
    if (full_layer(i)) {
      vit::attn(sh, Q3_, N_, tiles_full_, ntf, s_);  // (n is consumed by qkv: the attention output takes its place)
      mark("attn.full");
    } else {
      vit::attn(sh, Q3_, N_, tiles_win_, ntw, s_);
      mark("attn.win");
    }
    if (!q8out) mxq(N_, kDim, Pi, kDim, ws_att_, "proj.q");
    mx(b.proj, Pi, A_, b.proj_b, ws_att_, "proj");
    add_ln(R_, A_, b.n2w, b.n2b, N_, Pi, s_);
    mark("ln2");
    for (int r0 = 0; r0 < Pi; r0 += kMlpRows) {  // the MLP in passes (the fc1 buffer)
      const int m = std::min(kMlpRows, Pi - r0);
      if (fc1q) {
        gemm_q8(b.fc1, N_ + size_t(r0) * kDim, kDim, m, ws_fc2_.q, kInter, static_cast<uint8_t*>(ws_fc2_.qs), s_, w4);
        mark("fc1");
      } else {
        gemm(b.fc1, N_ + size_t(r0) * kDim, kDim, m, H_, kInter, kVGelu, s_, w4);
        mark("fc1");
        mxq(H_, kInter, m, kInter, ws_fc2_, "fc2.q");
      }
      mx(b.fc2, m, A_ + size_t(r0) * kDim, b.fc2_b, ws_fc2_, "fc2");
    }
  }
  add_ln(R_, A_, post_w_, post_b_, N_, Pi, s_);  // r += the last MLP, then ln_post
  mark("ln2");
  if (taps_on_) tap("block" + std::to_string(kDepth - 1), R_, P, kDim), tap("post", N_, P, kDim);
  // pixel shuffle (pooled first for a video) → the adapter → the projection → perception_emb_norm
  const int Lr = out_n_;
  for (size_t k = 0; k < items.size(); k++) {
    const int n = (k + 1 < items.size() ? off_[k + 1] : Lr) - off_[k];
    shuffle(N_, shuf_ + shuf_at[k], n, items[k].video, Q3_ + size_t(off_[k]) * kShuf, s_);
  }
  mark("shuffle");
  tap("shuffled", Q3_, Lr, kShuf);
  gemm(a1_, Q3_, kShuf, Lr, A_, kProj, kVGelu, s_);
  gemm(a2_, A_, kProj, Lr, R_, kProj, kVGelu, s_);
  mark("adapter");
  tap("adapter", R_, Lr, kProj);
  bf16* pj = Q3_ + size_t(kMaxPatches) * kDim;
  gemm(prj_, R_, kProj, Lr, pj, kOut, kVBf16, s_);
  mark("projection");
  tap("proj", pj, Lr, kOut);
  rms(pj, out_, Lr, s_);
  mark("rms");
  tap("out", out_, Lr, kOut);
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the caller's rows, the host maps above)
  if (prof_on_) {
    for (size_t e = 1; e < ev_n_; e++) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev_[e - 1], ev_[e]));
      prof_add(ev_name_[e], ms);
    }
    ev_n_ = 0;
  }
}

void Vision::stage(int r0, int n, int d0) {
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > stage_rows_)
    throw std::invalid_argument("vision: stage rows [" + std::to_string(r0) + ", +" + std::to_string(n) + ") → " +
                                std::to_string(d0) + " (out " + std::to_string(out_n_) + " rows, staging " +
                                std::to_string(stage_rows_) + ")");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * vis::kOut, out_ + size_t(r0) * vis::kOut,
                               size_t(n) * vis::kOut * 2, cudaMemcpyDeviceToDevice, s_));
}

}  // namespace PLUS_NS
