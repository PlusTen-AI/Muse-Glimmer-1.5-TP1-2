// load_fitq.cc — the FITQ form's weights on this rank (model/load.h "The FITQ form"; tools/tensor_table.py module doc
// "FITQ": the rows and their placement). A FitqLin per trunk linear and the head after Mistral 5 Flash's fitq_upload
// (models/mistral-5-flash model/load.cc, the verified FITQ loader) with two differences: the code, unit and rotations
// come from the .streams row's part column ("fitq:<code>:<unit hex>:<rot_in>:<rot_out>" — FORMAT.md §1.3: decoders use
// each record's stored unit), and the head (rot_out 1: no output rotation) takes its vocabulary rows as they are (the
// library: out a multiple of 16 there — 101,024 / 202,048). The norms as model/load.cc takes them (the four per-layer norms fp32 of
// bf16(1 + w), the final norm fp32 w). The vision tower (rank 0) and the drafter: their own loaders.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

#include "core/log.h"
#include "model/load.h"

namespace PLUS_NS {

namespace {

const std::string P = "model.language_model.";

float bf16_value(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
float bf16_rn(float f) {  // model/load.cc's: the nearest bf16 (ties to even) as fp32
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  std::memcpy(&f, &u, 4);
  return f;
}
}  // namespace
const char* fitq_code_name(int code) {
  static const char* nm[] = {"fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"};
  for (const char* n : nm)
    if (fitq_code(n) == code) return n;
  return "?";
}
namespace {

struct FLoader {
  const Weights& W;
  ModelW& M;
  FitqLoader fl{W, M.fdev};
  size_t bytes = 0;  // the norms' device bytes (the FITQ parts: fl.bytes)
  void* put(const void* h, size_t n) { return fl.put(h, n); }
  std::vector<uint8_t> get(const std::string& n, const char* dt, size_t want) { return fl.get(n, dt, want); }
  FitqLin lin(const std::string& k, int in, int out) { return fl.lin(k, in, out); }
  float* norm(const std::string& n, bool one_plus) {  // model/load.cc norm1p / norm_f32 (their own allocation:
                                                      // free_model frees the norms)
    auto b = get(n, "BF16", size_t(kHidden) * 2);
    std::vector<float> v(kHidden);
    for (int i = 0; i < kHidden; i++) {
      uint16_t x;
      std::memcpy(&x, b.data() + 2 * i, 2);
      v[i] = one_plus ? bf16_rn(bf16_value(x) + 1.f) : bf16_value(x);
    }
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, v.size() * 4));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    bytes += v.size() * 4;
    return static_cast<float*>(d);
  }
};

}  // namespace

// ---- FitqLoader (model/load.h): one FITQ linear's slice from the table's rows ----------------------------------------
void* FitqLoader::put(const void* h, size_t n) {
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(n, 16)));
  CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
  dev.push_back(d);
  bytes += n;
  return d;
}
std::vector<uint8_t> FitqLoader::get(const std::string& n, const char* dt, size_t want) {
  if (!W.has(n)) qlog::fail("load", "%s: not in the tensor table (a FITQ 2.0 pack's row)", n.c_str());
  if (W.info(n).dtype != dt) qlog::fail("load", "%s: dtype %s, want %s", n.c_str(), W.info(n).dtype.c_str(), dt);
  auto b = W.slice(n);
  if (b.size() != want) qlog::fail("load", "%s: %zu bytes on this rank, expected %zu", n.c_str(), b.size(), want);
  return b;
}
const half* FitqLoader::signs(const std::string& n, int count, size_t* acc) {  // a rank's sign words (from a 128-block) → ±1
  const TensorInfo& ti = W.info(n);
  const std::string key = ti.file + ":" + std::to_string(ti.offset) + ":" + ti.tp + ":" + std::to_string(count);
  auto it = sins.find(key);
  if (it != sins.end()) return it->second;  // (q / k / v / gate share one, gate / up another: fitq_linear_n's
                                            // prompt chunks then make their operand once — same values)
  auto b = get(n, "U32", size_t(count / 32) * 4);
  std::vector<half> v(count);
  fitq_signs(reinterpret_cast<const uint32_t*>(b.data()), 0, count, v.data());
  *acc += size_t(count) * 2;
  return sins[key] = static_cast<const half*>(put(v.data(), size_t(count) * 2));
}
FitqLin FitqLoader::lin(const std::string& k, int in, int out) {
  const std::string st = k + ".streams";
  if (!W.has(st)) qlog::fail("load", "%s: not in the tensor table (every trunk linear and the head a FITQ record)",
                             st.c_str());
  // the record's fields (tools/tensor_table.py: the .streams row's part column)
  const std::string& meta = W.info(st).part;
  char cn[16] = {0};
  unsigned uh = 0;
  int rin = 0, rout = 0;
  if (std::sscanf(meta.c_str(), "fitq:%15[^:]:%x:%d:%d", cn, &uh, &rin, &rout) != 4)
    qlog::fail("load", "%s: part \"%s\" is not fitq:<code>:<unit hex>:<rot_in>:<rot_out> — rebuild the table with "
               "tools/tensor_table.py", st.c_str(), meta.c_str());
  FitqLin f;
  f.code = fitq_code(cn);
  if (!f.code)
    qlog::fail("load", "%s: code %s is not in this build's FITQ library (common kernels/fitq/fitq_dense.h "
               "fitq_code)", k.c_str(), cn);
  std::memcpy(&f.unit, &uh, 4);
  if (rin != 128 || (rout != 128 && rout != 1) || !(std::isfinite(f.unit) && f.unit > 0.f))
    qlog::fail("load", "%s: rot_in %d, rot_out %d, unit %g (the library: 128 in, 128 or 1 out)", k.c_str(), rin,
               rout, double(f.unit));
  f.rot_out = rout;
  const auto ts = W.local_shape(st);
  const int words = fitq_words(f.code);
  if (ts.size() != 3 || ts[2] != words || ts[0] * 16 != in || ts[1] * 16 != out)
    qlog::fail("load", "%s: local streams [%ld, %ld, %ld] on rank %d, expected [%d, %d, %d]", k.c_str(),
               long(ts.size() > 0 ? ts[0] : -1), long(ts.size() > 1 ? ts[1] : -1), long(ts.size() > 2 ? ts[2] : -1),
               W.rank(), in / 16, out / 16, words);
  if ((rout > 1) != W.has(k + ".out_signs"))
    qlog::fail("load", "%s: rot_out %d but out_signs %s", k.c_str(), rout, W.has(k + ".out_signs") ? "present" : "absent");
  if (in % 128 || out % (rout > 1 ? 128 : 16))
    qlog::fail("load", "%s: %d × %d is not whole blocks (in 128, out %d)", k.c_str(), in, out, rout > 1 ? 128 : 16);
  f.in = in, f.out = out;
  size_t acc = 0;
  {
    auto b = get(st, "U32", size_t(in / 16) * (out / 16) * words * 4);
    f.streams = static_cast<const uint32_t*>(put(b.data(), b.size()));
    acc += b.size();
  }
  {
    auto b = get(k + ".s_row", "F32", size_t(out) * 4);
    f.s_row = static_cast<const float*>(put(b.data(), b.size()));
    acc += b.size();
  }
  f.sin = signs(k + ".sign_in", in, &acc);
  if (rout > 1) {
    auto b = get(k + ".out_signs", "U32", size_t(out / 32) * 4);
    std::vector<half> v(out);
    fitq_signs(reinterpret_cast<const uint32_t*>(b.data()), 0, out, v.data());
    f.sout = static_cast<const half*>(put(v.data(), size_t(out) * 2));
    acc += size_t(out) * 2;
  }
  auto& c = by_code[f.code];
  c.first++, c.second += acc;
  return f;
}

ModelW load_model_fitq(const Weights& W) {
  const int world = W.world(), rank = W.rank();
  if (world != 1 && world != 2) qlog::fail("load", "world %d: the tensor table's placement is world 1 or 2", world);
  const auto t0 = std::chrono::steady_clock::now();
  ModelW M;
  M.world = world, M.rank = rank, M.fitq = true;
  FLoader ld{W, M};
  const int qr = kQHeads * kHeadDim / world, kvr = kKvHeads * kHeadDim / world, fr = kFfn / world;
  for (int l = 0; l < kLayers; l++) {
    qlog::where_layer() = l;
    const std::string p = P + "layers." + std::to_string(l) + ".";
    LayerW B;
    B.global = is_global(l);
    B.n_in = ld.norm(p + "input_layernorm.weight", true);
    B.n_pa = ld.norm(p + "post_attention_layernorm.weight", true);
    B.n_pf = ld.norm(p + "pre_feedforward_layernorm.weight", true);
    B.n_pff = ld.norm(p + "post_feedforward_layernorm.weight", true);
    const std::string a = p + "self_attn.";
    B.f.q = ld.lin(a + "q_proj", kHidden, qr);
    B.f.k = ld.lin(a + "k_proj", kHidden, kvr);
    B.f.v = ld.lin(a + "v_proj", kHidden, kvr);
    B.f.g = ld.lin(a + "gate_proj", kHidden, qr);
    B.f.o = ld.lin(a + "o_proj", qr, kHidden);
    B.f.gate = ld.lin(p + "mlp.gate_proj", kHidden, fr);
    B.f.up = ld.lin(p + "mlp.up_proj", kHidden, fr);
    B.f.down = ld.lin(p + "mlp.down_proj", fr, kHidden);
    for (const FitqLin* x : {&B.f.q, &B.f.k, &B.f.v, &B.f.g, &B.f.o, &B.f.gate, &B.f.up, &B.f.down})
      if (x->rot_out != 128) qlog::fail("load", "%s: a trunk linear with rot_out %d (128 expected)", p.c_str(), x->rot_out);
    M.L.push_back(B);
  }
  qlog::where_layer() = -1;
  {  // the int8row embedding: this rank's vocabulary rows
    const int rows = kVocab / world;
    auto q = ld.get(P + "embed_tokens.q", "U8", size_t(rows) * kHidden);
    auto sc = ld.get(P + "embed_tokens.scales", "F16", size_t(rows) * 2);
    M.emb8.rows = rows, M.emb8.row0 = rank * rows, M.emb8.k = kHidden;
    M.emb8.q = static_cast<uint8_t*>(ld.put(q.data(), q.size()));
    M.emb8.scales = static_cast<const half*>(ld.put(sc.data(), sc.size()));
  }
  {  // the head: this rank's vocabulary rows (rot_out 1)
    M.head8 = ld.lin("lm_head", kHidden, kVocab / world);
    if (M.head8.rot_out != 1) qlog::fail("load", "lm_head: rot_out %d (the pack's head: 1)", M.head8.rot_out);
  }
  M.norm = ld.norm(P + "norm.weight", false);
  M.bytes = ld.bytes + ld.fl.bytes;
  std::string codes;
  for (const auto& [c, v] : ld.fl.by_code) {
    char b[96];
    std::snprintf(b, sizeof b, "%s%s %.3f GiB (%d)", codes.empty() ? "" : " · ", fitq_code_name(c), v.second / double(1 << 30),
                  v.first);
    codes += b;
  }
  M.form = "FITQ 2.0 pack (act " + fitq_act() + ")";
  qlog::info("load", "rank%d · world %d · %s · text weights %.2f GiB on the device · by code (this rank, streams + "
             "s_row + signs; linears): %s · head %s, %d rows · embedding int8row %.3f GiB · %.0f s", rank,
             world, M.form.c_str(), M.bytes / double(1 << 30), codes.c_str(), fitq_code_name(M.head8.code), kVocab / world,
             (size_t(kVocab / world) * (kHidden + 2)) / double(1 << 30),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return M;
}

}  // namespace PLUS_NS
