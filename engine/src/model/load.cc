// load.cc — Muse Glimmer 1.5's text-model weights on this rank (model/load.h: the forms; tools/tensor_table.py: the
// placement). Shapes are checked against consts.h; a check that fails stops the start (qlog::fail).
#include "model/load.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "core/drafter.h"  // StFile (load_ablit's side file)
#include "core/log.h"
#include "kernels/gemm/mx8pf.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

const std::string P = "model.language_model.";

float bf16_value(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
// fp32 → the nearest bf16 (ties to even), as fp32 (a bf16 tensor op's rounding; finite inputs)
float bf16_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

// Meta muse-inference's global scales of an NVFP4 group (the linears sharing one weight_scale_2: q ‖ k ‖ v ‖ gate,
// o_proj, gate ‖ up, down, lm_head, embed_tokens) — MU loaders/convert_hf_checkpoint.py:433-452 _nvfp4_amax, :323-327
// nvfp4_global_scale, :474-483: the BF16 amax ModelOpt stored as ws2 = amax / 2688, amax = bf16(fl(ws2 · 2688)), its
// fl(fl32(amax) / 2688) within 8 fp32 ulps of ws2 (else ws2 is not a BF16 amax / 2688: the start fails, as muse's
// converter does); gs = fl(fl(1 / amax) · 2688) (CudaNVFP4Tensor.global_scale: the 16-bit decode's e4m3 / gs), pts =
// fl(fl32(amax) / 2688) (per_tensor_scale: the W4A4 epilogue's α = fl(fl(1 / gs_a) · pts)). Host fp32 arithmetic, each
// operation one IEEE rounding (torch's CPU ops: tensor ⊙ Python scalar in fp32, torch.reciprocal, the IEEE quotient).
struct MuseScale {
  float amax = 0.f, gs = 0.f, pts = 0.f;
  int ulps = 0;  // fl(amax / 2688) − ws2 in fp32 ulps (|·| ≤ 8)
};
MuseScale muse_scale(float ws2, const std::string& group) {
  if (!(ws2 > 0.f) || !std::isfinite(ws2))
    qlog::fail("load", "%s: weight_scale_2 %g (a positive finite F32)", group.c_str(), double(ws2));
  const float k2688 = 2688.f;  // NVFP4_GLOBAL_SCALE_NUMERATOR (6 · 448)
  MuseScale m;
  const float prod = ws2 * k2688;  // fl(ws2 · 2688)
  m.amax = bf16_rn(prod);
  if (!(m.amax >= 1e-12f)) qlog::fail("load", "%s: weight_scale_2 %g is below 1e-12 / 2688", group.c_str(), double(ws2));
  const float restored = m.amax / k2688;
  int32_t ri, wi;
  std::memcpy(&ri, &restored, 4);
  std::memcpy(&wi, &ws2, 4);
  const long long d = (long long)ri - (long long)wi;
  if (d > 8 || d < -8)
    qlog::fail("load", "%s: weight_scale_2 %.9g is not a BF16 amax / 2688 (%lld ulps from bf16(ws2 · 2688) / 2688)",
               group.c_str(), double(ws2), d);
  m.ulps = int(d);
  const float rcp = 1.f / m.amax;  // torch.reciprocal (clamp(min = 1e-12): amax ≥ 1e-12 here)
  m.gs = rcp * k2688;
  m.pts = m.amax / k2688;
  return m;
}

struct Loader {
  const Weights& W;
  size_t bytes = 0;
  int groups = 0, max_ulps = 0;  // muse_scale's groups and their largest |ulps| (the load line)

  MuseScale scale(float ws2, const std::string& group) {
    const MuseScale m = muse_scale(ws2, group);
    groups++, max_ulps = std::max(max_ulps, m.ulps < 0 ? -m.ulps : m.ulps);
    return m;
  }

  template <class T>
  T* dev(const void* h, size_t nb) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(nb, 16)));
    CUDA_CHECK(cudaMemcpy(d, h, nb, cudaMemcpyHostToDevice));
    bytes += nb;
    return static_cast<T*>(d);
  }
  void want(const std::string& n, const char* dt) {
    if (!W.has(n)) qlog::fail("load", "%s: not in the tensor table", n.c_str());
    if (W.info(n).dtype != dt) qlog::fail("load", "%s: dtype %s, want %s", n.c_str(), W.info(n).dtype.c_str(), dt);
  }
  float scalar(const std::string& n) {
    want(n, "F32");
    auto b = W.slice(n);
    if (b.size() != 4) qlog::fail("load", "%s: %zu bytes, want one F32", n.c_str(), b.size());
    float f;
    std::memcpy(&f, b.data(), 4);
    return f;
  }
  // one NVFP4 linear's parts on this rank: codes [n][k/2] U8, scales [n][k/16] F8_E4M3, weight_scale_2
  struct Part {
    std::vector<uint8_t> c, s;
    int n = 0, k = 0;
    float g = 1.f;
  };
  Part part(const std::string& p) {
    want(p + ".weight", "U8");
    want(p + ".weight_scale", "F8_E4M3");
    std::vector<int64_t> sc, ss;
    Part r;
    r.c = W.slice(p + ".weight", &sc);
    r.s = W.slice(p + ".weight_scale", &ss);
    if (sc.size() != 2 || ss.size() != 2 || sc[0] != ss[0] || sc[1] * 2 != ss[1] * 16)
      qlog::fail("load", "%s: NVFP4 parts disagree on this rank (codes %ldx%ld, scales %ldx%ld)", p.c_str(),
                 long(sc.size() > 0 ? sc[0] : -1), long(sc.size() > 1 ? sc[1] : -1),
                 long(ss.size() > 0 ? ss[0] : -1), long(ss.size() > 1 ? ss[1] : -1));
    r.n = int(sc[0]), r.k = int(sc[1] * 2);
    r.g = scalar(p + ".weight_scale_2");
    return r;
  }
  // the parts concatenated along n (vLLM's local order); every part's k must agree
  static void cat(const std::vector<Part>& v, std::vector<uint8_t>& c, std::vector<uint8_t>& s, int& n, int& k) {
    n = 0, k = v[0].k;
    for (const auto& x : v) {
      if (x.k != k) qlog::fail("load", "fused NVFP4 parts with k %d and %d", k, x.k);
      c.insert(c.end(), x.c.begin(), x.c.end());
      s.insert(s.end(), x.s.begin(), x.s.end());
      n += x.n;
    }
  }
  // W4A16: one global scale for the fused linear (the parts must share it — the checkpoint's QAT rule; muse's converter
  // fails on unequal ones too), then muse-inference's 16-bit decode (kernels/linear lin_nvfp4_muse, div: each weight
  // bf16(fl(e2m1 · fl(e4m3 / gs))), the sums not scaled — CB triton/kernels/nvfp4_quantized_gemm.py:334-385
  // _block_factor / _decode_pair with DIV_PTS, nvfp4_small_m_gemm.py)
  Lin a16(const std::vector<std::string>& ps) {
    std::vector<Part> v;
    for (const auto& p : ps) v.push_back(part(p));
    for (const auto& x : v)
      if (x.g != v[0].g)
        qlog::fail("load", "%s: the fused parts' weight_scale_2 differ (%g vs %g) — one Lin takes one global scale",
                   ps[0].c_str(), double(v[0].g), double(x.g));
    std::vector<uint8_t> c, s;
    int n, k;
    cat(v, c, s, n, k);
    Lin L = lin_load_nvfp4(n, k, c.data(), s.data(), v[0].g);
    lin_nvfp4_muse(L, scale(v[0].g, ps[0]).gs, true);
    bytes += size_t(L.npad) * (k / 2 + k / 16);
    return L;
  }
  // W4A4: the common format library's NVFP4 W4A4 (gemm_upload: the codes, scales and gs = fl(1 / max(input_scale)),
  // rgs = fl(1 / gs)); the parts' scales checked equal here (the checkpoint's QAT rule for gate ‖ up — glim-s1: every
  // layer; muse's converter fails on a difference, here it is said and the max used), then muse-inference's arithmetic
  // (CB triton/kernels/nvfp4_quantized_gemm.py:411-466 _fused_activation, :700-778 _w4a4 / _global_scale,
  // nvfp4_gated_gemm.py:40-45, 150-156): α = fl(g · pts) with g = fl(1 / gs) (= rgs, checked) and the group's pts
  // (muse_scale), the quantizer's os = gs / e4m3 (GemmLin::os_div), glu: SwiGLU on the fp32 halves (GemmLin::glu_f32)
  GemmLin a4(const std::vector<std::string>& ps, int glu) {
    float isc = -1.f, w2 = -1.f;
    for (const auto& p : ps) {
      want(p + ".weight", "U8");
      want(p + ".weight_scale", "F8_E4M3");
      const float i = scalar(p + ".input_scale"), ws2 = scalar(p + ".weight_scale_2");
      if (isc >= 0.f && (i != isc || ws2 != w2))
        qlog::info("load", "%s: the fused parts' scales differ (input_scale %g / %g, weight_scale_2 %g / %g) — the "
                   "max is used", p.c_str(), double(isc), double(i), double(w2), double(ws2));
      isc = std::max(isc, i), w2 = std::max(w2, ws2);
    }
    if (!(isc > 0.f) || !(w2 > 0.f)) qlog::fail("load", "%s: input_scale %g, weight_scale_2 %g", ps[0].c_str(), isc, w2);
    std::vector<std::string> names;
    for (const auto& p : ps) names.push_back(p + ".weight");
    GemmLin L = gemm_upload(W, names, glu);
    if (L.fmt != kGemmNv4A4) qlog::fail("load", "%s: format %d, want NVFP4 W4A4 (%d)", ps[0].c_str(), L.fmt, kGemmNv4A4);
    const float gsa = 1.f / isc, g = 1.f / gsa;  // muse: gs_a = div_rn(1, input_scale), G = div_rn(1, gs_a)
    if (L.gs != gsa || L.rgs != g)
      qlog::fail("load", "%s: gemm_upload's gs %.9g / rgs %.9g, want fl(1 / input_scale) %.9g / its reciprocal %.9g",
                 ps[0].c_str(), double(L.gs), double(L.rgs), double(gsa), double(g));
    const float al = g * scale(w2, ps[0]).pts;  // α = fl(g · pts) (_global_scale: g · pts in fp32 first)
    if (!(al >= 1.17549435e-38f) || !(al <= 3.40282347e38f))
      qlog::fail("load", "%s: α %g leaves fp32's normal range (muse scales twice there — not built)", ps[0].c_str(),
                 double(al));
    L.alpha[0] = L.alpha[1] = al;
    L.os_div = 1;
    L.glu_f32 = glu ? 1 : 0;
    bytes += size_t(L.npad) * (size_t(L.k) / 2 + size_t(L.k) / 16);
    return L;
  }
  // a per-layer norm as fp32 of bf16(w + 1) — muse's gain (MU loaders/convert_hf_checkpoint.py:301-308 norm_gain: "the
  // reference adds the gain center to the BF16 weight in BF16", held in fp32)
  float* norm1p(const std::string& n) {
    want(n, "BF16");
    auto b = W.slice(n);
    if (b.size() != size_t(kHidden) * 2) qlog::fail("load", "%s: %zu bytes", n.c_str(), b.size());
    std::vector<float> v(kHidden);
    for (int i = 0; i < kHidden; i++) {
      uint16_t x;
      std::memcpy(&x, b.data() + 2 * i, 2);
      v[i] = bf16_rn(bf16_value(x) + 1.f);
    }
    return dev<float>(v.data(), v.size() * 4);
  }
  // a norm's weight as fp32 w (no offset: the final norm)
  float* norm_f32(const std::string& n) {
    want(n, "BF16");
    auto b = W.slice(n);
    if (b.size() != size_t(kHidden) * 2) qlog::fail("load", "%s: %zu bytes", n.c_str(), b.size());
    std::vector<float> v(kHidden);
    for (int i = 0; i < kHidden; i++) {
      uint16_t x;
      std::memcpy(&x, b.data() + 2 * i, 2);
      v[i] = bf16_value(x);
    }
    return dev<float>(v.data(), v.size() * 4);
  }
};

}  // namespace

ModelW load_model(const Weights& W) {
  if (W.has(P + "layers.0.self_attn.q_proj.streams")) return load_model_fitq(W);  // the FITQ form (load_fitq.cc)
  const int world = W.world(), rank = W.rank();
  if (world != 1 && world != 2) qlog::fail("load", "world %d: the tensor table's placement is world 1 or 2", world);
  const auto t0 = std::chrono::steady_clock::now();
  Loader ld{W};
  ModelW M;
  M.world = world, M.rank = rank;
  const int qr = kQHeads * kHeadDim / world, kvr = kKvHeads * kHeadDim / world, fr = kFfn / world;
  for (int l = 0; l < kLayers; l++) {
    qlog::where_layer() = l;
    const std::string p = P + "layers." + std::to_string(l) + ".";
    LayerW B;
    B.global = is_global(l);
    B.n_in = ld.norm1p(p + "input_layernorm.weight");
    B.n_pa = ld.norm1p(p + "post_attention_layernorm.weight");
    B.n_pf = ld.norm1p(p + "pre_feedforward_layernorm.weight");
    B.n_pff = ld.norm1p(p + "post_feedforward_layernorm.weight");
    const std::string a = p + "self_attn.";
    B.qkvg = ld.a16({a + "q_proj", a + "k_proj", a + "v_proj", a + "gate_proj"});
    B.o = ld.a16({a + "o_proj"});
    if (B.qkvg.n != 2 * qr + 2 * kvr || B.qkvg.k != kHidden || B.o.n != kHidden || B.o.k != qr)
      qlog::fail("load", "%s: attention shapes q‖k‖v‖gate %d×%d, o %d×%d (world %d)", a.c_str(), B.qkvg.n, B.qkvg.k,
                 B.o.n, B.o.k, world);
    if (patch::on(patch::proj_mx8)) {  // P4734: the MXFP8 copies of the prompt rows' projections (same bytes as
                                       // lin_forward_mx8's conversion)
      B.qkvg8 = mx8pf_pack(B.qkvg, 0), B.o8 = mx8pf_pack(B.o, 0);
      ld.bytes += (size_t(B.qkvg8.npad) * B.qkvg8.k + size_t(B.o8.npad) * B.o8.k) * 33 / 32;
    }
    B.gu = ld.a4({p + "mlp.gate_proj", p + "mlp.up_proj"}, 1);
    B.down = ld.a4({p + "mlp.down_proj"}, 0);
    if (B.gu.n != 2 * fr || B.gu.k != kHidden || B.down.n != kHidden || B.down.k != fr)
      qlog::fail("load", "%smlp shapes gate‖up %d×%d, down %d×%d (world %d)", p.c_str(), B.gu.n, B.gu.k, B.down.n,
                 B.down.k, world);
    M.L.push_back(B);
  }
  qlog::where_layer() = -1;
  {
    Loader::Part e = ld.part(P + "embed_tokens");
    if (e.n != kVocab / world || e.k != kHidden) qlog::fail("load", "embed_tokens: %d×%d on this rank", e.n, e.k);
    M.embed.rows = e.n, M.embed.row0 = rank * (kVocab / world), M.embed.k = e.k;
    M.embed.g = ld.scale(e.g, P + "embed_tokens").gs;  // (the gather's e4m3 / gs: muse's _embedding with DIV_PTS)
    M.embed.codes = ld.dev<uint8_t>(e.c.data(), e.c.size());
    M.embed.scales = ld.dev<uint8_t>(e.s.data(), e.s.size());
  }
  M.head = ld.a16({"lm_head"});
  if (M.head.n != kVocab / world || M.head.k != kHidden) qlog::fail("load", "lm_head: %d×%d on this rank", M.head.n, M.head.k);
  M.norm = ld.norm_f32(P + "norm.weight");
  M.bytes = ld.bytes;
  qlog::info("load", "rank%d · world %d · text weights %.2f GiB on the device · muse global scales: %d groups, "
             "weight_scale_2 within %d ulps of bf16 amax / 2688 · %.0f s", rank, world, M.bytes / double(1 << 30),
             ld.groups, ld.max_ulps, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return M;
}

void load_ablit(ModelW& M, const std::string& path) {
  if (int(M.L.size()) != kLayers) qlog::fail("ablit", "the model's layers are not loaded");
  const auto t0 = std::chrono::steady_clock::now();
  const StFile f(path, "ablit");
  int nv = 0;
  for (const auto& kv : f.tensors()) nv += kv.first.rfind("V.", 0) == 0;
  if (nv != 4 * kLayers)
    qlog::fail("ablit", "%s: %d entries under V., want %d (V and s of o_proj and down_proj, layers 0 … %d) — not "
               "Muse Glimmer 1.5's edit file", path.c_str(), nv, 4 * kLayers, kLayers - 1);
  std::vector<float> host(size_t(kLayers) * 2 * kHidden);
  float smin = 1e30f, smax = -1e30f;
  for (int l = 0; l < kLayers; l++) {
    for (int k = 0; k < 2; k++) {
      const std::string p = "V.layers." + std::to_string(l) + (k ? ".mlp." : ".attn.");
      const auto v = f.get(p + "V", "F32", {kHidden, 1});
      const auto sb = f.get(p + "s", "F32", {1});
      float* dst = host.data() + (size_t(l) * 2 + k) * kHidden;
      std::memcpy(dst, v.data(), size_t(kHidden) * 4);
      float s;
      std::memcpy(&s, sb.data(), 4);
      double nn = 0;
      for (int c = 0; c < kHidden; c++) nn += double(dst[c]) * dst[c];
      if (!(std::fabs(std::sqrt(nn) - 1.0) <= 1e-4))
        qlog::fail("ablit", "%s: %sV has length %.6f (a unit vector expected)", path.c_str(), p.c_str(), std::sqrt(nn));
      if (!(s > 0.f && s <= 2.f)) qlog::fail("ablit", "%s: %ss = %g (0 < s ≤ 2 expected)", path.c_str(), p.c_str(), s);
      smin = std::min(smin, s), smax = std::max(smax, s);
      if (k) M.L[l].ab_s_pff = s;
      else M.L[l].ab_s_pa = s;
    }
  }
  const size_t nb = host.size() * 4;
  CUDA_CHECK(cudaMalloc(&M.ablit, nb));
  CUDA_CHECK(cudaMemcpy(M.ablit, host.data(), nb, cudaMemcpyHostToDevice));
  M.bytes += nb;
  for (int l = 0; l < kLayers; l++)
    M.L[l].ab_pa = M.ablit + size_t(l) * 2 * kHidden, M.L[l].ab_pff = M.ablit + (size_t(l) * 2 + 1) * kHidden;
  qlog::ok("ablit", "rank%d · on · %s · %d writers (o_proj and down_proj of layers 0 … %d), s %.3g … %.3g · a − s·v·(vᵀa) "
           "on the branch rows before the post norms (weights as stored) · %.0f ms", M.rank, path.c_str(), 2 * kLayers,
           kLayers - 1, smin, smax,
           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void free_model(ModelW& M) {
  if (M.ablit) cudaFree(M.ablit), M.ablit = nullptr;
  for (auto& B : M.L) {
    for (float* p : {B.n_in, B.n_pa, B.n_pf, B.n_pff})
      if (p) cudaFree(p);
    lin_free(B.qkvg), lin_free(B.o);
    gemm_free(B.qkvg8), gemm_free(B.o8);
    gemm_free(B.gu), gemm_free(B.down);
  }
  M.L.clear();
  if (M.embed.codes) cudaFree(M.embed.codes), M.embed.codes = nullptr;
  if (M.embed.scales) cudaFree(M.embed.scales), M.embed.scales = nullptr;
  lin_free(M.head);
  if (M.norm) cudaFree(M.norm), M.norm = nullptr;
  for (void* p : M.fdev) cudaFree(p);  // (the FITQ form: every part, the embedding, the head)
  M.fdev.clear();
  M.emb8 = I8Rows{}, M.head8 = FitqLin{};
}

}  // namespace PLUS_NS
