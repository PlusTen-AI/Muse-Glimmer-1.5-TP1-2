// engine.cpp — binding of the whole Muse Glimmer 1.5 engine (engine/src), iface 1 (docs/iface.md): init(cfg), step
// (logits copied out), fill, verify / commit, reset, taps — and the server's calls: run (a step whose last row of each
// sequence is sampled on the GPU; kernels/sample), penalty state per slot, the speculative round loop (core/spec with
// the model's target and its DFlash-2 drafter), the vision tower's feed, the memory calls. Built by tests/ext.py (family
// "engine": every source under src/). Every rank makes the same calls (tools/tp2.sh runs both; the server mirrors rank
// 0's). cfg.world 2 (the pair) or 1 (one GPU: the table's --world 1). Mistral 5 Nano's binding (world 1 | 2, the
// memory calls, the warm-up's serving rounds, vision) with Ergo's drafter calls (core/drafter: spec_begin drafts at the
// prompt's end from the context rows the prompt wrote; draft_init's round-cost table).
// Kinds → kernels (docs/iface.md §1.3): PROMPT, LAST, INJECT → the prefill kernels (any rows; several sequences too);
// DECODE → the decode kernels; VERIFY → the decode kernels, commit() keeps a prefix (histories: every cache row is
// positional).
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/mem.h"
#include "core/names.h"
#include "core/spec.h"
#include "core/stage.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"
#include "disk_bind.h"
#include "iface_bind.h"
#include "lp_bind.h"
#include "spec_bind.h"

using namespace PLUS_NS;

namespace {
std::unique_ptr<Engine> g_e;
std::unique_ptr<Spec> g_spec;
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;  // per slot
// slots whose spec_begin(draft false) left their first drafts to spec_draft (server.prefill_gather_ms)
std::set<int> g_first;
spb::Pens g_pen;
spb::Samp g_s;
const float* g_last_verify = nullptr;
int g_last_verify_rows = 0;
// P813: the last verify was a tree step — spec_logits gives its kept rows (each sequence's path, in round order: the
// rows of the emitted positions, as a chain round's first rows are)
bool g_last_tree = false;
std::vector<int> g_tree_ss, g_tree_kept;
int g_ndraft = 0;  // drafts a round (0: no drafter)
torch::Tensor rows_out(const float* lg, int R) { return spb::rows_out(lg, R, kVocab, g_e->stream()); }
// *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; lp_bind.h, kernels/lp/tok_lp.h): each draw call's
// records of the tokens it drew for the asking slots (the engine's kept raw rows of the last step)
lpb::Glp g_glp;
LpOut glp_rec(const std::vector<int>& rows, const std::vector<int>& t, int top) { return g_e->tok_lp_rows(rows, t, top); }

bool off_word(const std::string& v) { return v.empty() || v == "off" || v == "False" || v == "false" || v == "0"; }
template <class T, class F>
T num(const ifb::Cfg& k, const char* key, T def, F parse) {
  const std::string v = k.get(key);
  if (v.empty() || v == "None") return def;
  try {
    return parse(v);
  } catch (...) {
    qlog::fail("init", "cfg.extra %s = \"%s\"", key, v.c_str());
  }
}

// iface 1 init(cfg) → facts. cfg.draft: {kind "dflash2", n 15} — the drafter is made here (its rings with the target's
// caches) when P3301 dflash2 is on and every rank has its files; None: no drafter. cfg.extra: draft_dir, graph_cap,
// kv_dtype, ablit (server/model.py init_extra), fitq_act, the server's memory floors.
py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != 1 && k.world != 2)
    qlog::fail("init", "world %d: Muse Glimmer 1.5's engine runs on 2 ranks or 1 GPU (server/model.py WORLDS)", k.world);
  if (k.draft && k.draft_kind != "dflash2") qlog::fail("init", "drafter %s (this engine: dflash2)", k.draft_kind.c_str());
  // (P3390 dfl_block32: the 32-row block's 31 — server/model.py DRAFTS follows the patch)
  const int nd_want = patch::on(patch::dfl_block32) ? kDflBlockMax - 1 : kDflDrafts;
  if (k.draft && k.draft_n != nd_want)
    qlog::fail("init", "%d drafts a round (the DFlash-2 block makes %d: server/model.py DRAFTS)", k.draft_n, nd_want);
  if (!off_word(k.get("prefill_8bit", "off")))
    qlog::fail("init", "prefill_8bit \"%s\": no 8-bit prompt chunks in this engine (server/model.py PREFILL_8BIT)",
               k.get("prefill_8bit").c_str());
  if (!off_word(k.get("prefill_attn_fp8", "False")))
    qlog::fail("init", "prefill_attn_fp8: no FP8 prompt attention in this engine (server/model.py PREFILL_ATTN_FP8)");
  // serve.toml server.fitq_act (cfg.extra["fitq_act"], server/model.py FITQ_ACT): the FITQ library's activation form —
  // read by the FITQ form only (a FITQ 2.0 pack in paths.weights); set before the engine loads (its workspaces)
  fitq_set_act(k.get("fitq_act", "a16"));
  const std::string kd = k.get("kv_dtype", "fp8");  // (the G layers' KV; the S layers' and the drafter's: bf16)
  if (kd != "fp8" && kd != "nvfp4" && kd != "bf16")
    qlog::fail("init", "cfg.extra kv_dtype \"%s\" (fp8 | nvfp4 | bf16)", kd.c_str());
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.world = k.world, c.rank = k.rank, c.head_ip = k.head_ip, c.port = k.port;
  c.links = k.links;
  c.slots = k.slots, c.ctx = k.ctx, c.max_rows = k.max_rows, c.logit_rows = std::max(k.logit_rows, k.slots);
  c.draft = k.draft && patch::on(patch::dflash2);
  c.draft_dir = k.get("draft_dir", "");
  c.kv_fmt = kd == "bf16" ? kAttnKvBf16 : kd == "nvfp4" ? kAttnKvNvfp4 : kAttnKvFp8;
  c.graph_cap = std::max(32, num<int>(k, "graph_cap", 128, [](const std::string& v) { return std::stoi(v); }));
  {  // [model] ablit (server/model.py ablit(): the edit file in this container, checked there; off: "")
    const std::string ab = k.get("ablit", "");
    c.ablit = off_word(ab) || ab == "None" ? "" : ab;
  }
  const auto gib = [](const std::string& v) { return std::stod(v); };
  c.mem_hard_gib = num<double>(k, "memory_hard_floor_gib", 0.0, gib);
  c.mem_rank0_gib = num<double>(k, "memory_rank0_gib", 0.0, gib);
  c.mem_dip_gib = num<double>(k, "memory_dip_gib", 0.0, gib);
  if (k.draft && !c.draft) qlog::warn("init", "rank %d · patch dflash2 off: plain decoding", k.rank);
  {
    py::gil_scoped_release nogil;
    g_e = std::make_unique<Engine>(c);
    g_s.init(g_e->cfg().logit_rows);
    g_pen.init(k.slots, kVocab);
  }
  g_ndraft = g_e->drafts();
  py::dict f = ifb::facts(k.world, kVocab, kMaxSeqRows, g_ndraft);
  f["kv_dtype"] = kd;
  return f;
}
void slot_reset(int s) { g_sq.erase(s), g_first.erase(s), g_e->reset(s), g_glp.drop(s); }
void engine_close() {
  dkb::shutdown();  // ([prefix]: its threads and pinned buffers before the engine)
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_sq.clear(), g_first.clear(), g_glp = lpb::Glp{};
  g_spec.reset();
  g_s.free_all(), g_pen.free_all();
  g_e.reset();
}

bool pf_kind(int kind) { return kind == kPrompt || kind == kLast || kind == kInject; }
torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows,
                   const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  (void)next;  // (the DFlash-2 context needs no next tokens: its rows are the target's taps)
  const float* lg = g_e->step(ids, pos, slot, ss, all_logits, rows, pf_kind(kind), kind == kVerify);
  return rows_out(lg, g_e->logit_rows_last());
}
void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>& next) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  (void)next;
  g_e->step(ids, pos, slot, ss, false, {}, true, false);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  float* lg = const_cast<float*>(g_e->step(ids, pos, slot, ss, false, {}, pf_kind(kind), false));
  const bool pen = g_s.put(g_pen, slot, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, s);
  std::vector<int> t = g_s.draw(lg, B, kVocab, pen, s);
  if (g_glp.on()) {  // (*opt* tok_lp: sequence b's token from logit row b)
    std::vector<std::vector<int>> lr(static_cast<size_t>(B)), tk(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) lr[size_t(b)] = {b}, tk[size_t(b)] = {t[size_t(b)]};
    g_glp.after(glp_rec, slot, lr, tk);
  }
  return t;
}
void pen_begin(int slot, const std::vector<int>& prompt) { g_pen.begin(slot, prompt, g_e->stream()); }
void pen_add(int slot, const std::vector<int>& toks) { g_pen.add(slot, toks, g_e->stream()); }

// ---- speculative rounds (core/spec + the model's target) --------------------------------------------------------
void make_tg();
void draft_make() {
  if (g_spec) return;
  const EngineCfg& c = g_e->cfg();
  g_spec = std::make_unique<Spec>(c.slots, c.logit_rows, std::max(1, g_ndraft), kVocab, g_e->stream(), c.world);
  g_spec->agree = patch::on(patch::spec_agree);  // P816: rank 0's verify counts / drafts on every rank
  if (g_ndraft) g_spec->qs_alloc();  // drawn drafts' q rows (PROB_DRAFTS) at start: no growth while serving
  g_spec->rule.fixed = std::max(1, g_ndraft);
  g_e->spec = g_spec.get();
  make_tg();
}
// the round's target with the binding's hooks (draft_make; again when a test switches P812 dist_sample, which the
// engine's target() reads: its part / full / xchg hooks)
void make_tg() {
  g_tg = g_e->target();
  auto verify = g_tg.verify;
  g_tg.verify = [verify](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                         const std::vector<int>& ss, bool copy) {
    const float* lg = verify(ids, pos, sl, ss, copy);
    g_last_verify = lg, g_last_verify_rows = int(ids.size()), g_last_tree = false;
    return lg;
  };
  if (g_tg.tree_verify) {  // P813 (the engine's hooks: model.cc target())
    auto tv = g_tg.tree_verify;
    g_tg.tree_verify = [tv](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                            const std::vector<int>& ss, const SpecTree& tr) {
      const float* lg = tv(ids, pos, sl, ss, tr);
      g_last_verify = lg, g_last_verify_rows = int(ids.size()), g_last_tree = true, g_tree_ss = ss;
      return lg;
    };
    auto tc = g_tg.tree_commit;
    g_tg.tree_commit = [tc](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>& n,
                            const std::vector<int>& keep, const std::vector<std::vector<int>>& path) {
      g_tree_kept.clear();
      for (size_t b = 0; b < q.size() && b + 1 < g_tree_ss.size(); b++)
        for (int r : path[b]) g_tree_kept.push_back(g_tree_ss[b] + r);
      tc(q, p0, n, keep, path);
    };
  }
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) { return spb::seqs_of(g_sq, slots); }
// the first token from the last step's logit row lrow (its position = the slot's history), then the first drafts at
// that anchor (the drafter's context rows of the prompt are in: every step writes them)
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  draft_make();
  g_first.erase(slot);
  SpecSeq q = spb::seq_of(g_pen, slot, temp, seed, top_k, top_p, min_p, rep, freq, pres, "spec");
  q.pos = int(g_e->history(slot));
  g_sq[slot] = q;
  SpecSeq& r = g_sq[slot];
  if (lrow < 0 || lrow >= g_e->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, g_e->logit_rows_last());
  float* row = const_cast<float*>(g_e->step_logits()) + size_t(lrow) * kVocab;
  const int tok = g_spec->first(r, row);
  g_glp.after(glp_rec, {slot}, {{lrow}}, {{tok}});  // (*opt* tok_lp: the first token's record)
  r.src_ok = true;
  if (draft && g_e->drafter()) g_tg.draft({&r});
  else if (g_e->drafter()) g_first.insert(slot);
  return tok;
}
void spec_draft(const std::vector<int>& slots) {
  draft_make();
  for (int s : slots) g_first.erase(s);
  auto v = seqs_of(slots);
  if (g_e->drafter() && !v.empty()) g_tg.draft(v);
}
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  draft_make();
  auto v = spb::round_seqs(g_sq, slots, caps, spb::kCapsSet);
  auto out = g_spec->round(g_tg, v, draft_next, false, 0.f);
  g_glp.round(glp_rec, *g_spec, v, out);  // (*opt* tok_lp: each emitted token's verify row)
  return out;
}
// *opt* decode.copy_shared (P168 copy drafts in shared rounds; docs/iface.md — ERNIE / Qwen3.8's form): spec_round with
// copies[i] (not empty) verified in place of sequence i's drafts — under the round's accept as a one-token draft (a
// one-hot q: greedy sequences keep plain decoding's tokens, sampled ones its distribution), no q probabilities (the
// verify lengths, model/dfl_len.h, take a copy whole, ≤ cap − 1, its rows counted in the round), ≤ kMaxSeqRows − 1
// of them (a sequence's verify rows); every sequence's next drafts as spec_round makes them
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  if (!patch::on(patch::copy_draft)) qlog::fail("spec", "spec_round_copy with P168 copy_draft off");
  if (copies.size() != slots.size()) qlog::fail("spec", "spec_round_copy: %zu copies for %zu slots", copies.size(), slots.size());
  draft_make();
  auto v = seqs_of(slots);
  long rows = 0;
  for (size_t i = 0; i < v.size(); i++) {
    SpecSeq& q = *v[i];
    if (!copies[i].empty()) {
      const int k = int(copies[i].size());
      if (g_spec->gm_on(q.slot)) qlog::fail("spec", "spec_round_copy: slot %d is constrained (P808)", q.slot);
      if (k > kMaxSeqRows - 1 || (i < caps.size() && caps[i] > 0 && k > caps[i] - 1) || q.pos + k >= g_e->cfg().ctx)
        qlog::fail("spec", "spec_round_copy: slot %d: %d copied tokens (cap %d, ≤ %d, position %d of %d)", q.slot, k,
                   i < caps.size() ? caps[i] : 0, kMaxSeqRows - 1, q.pos, g_e->cfg().ctx);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      g_spec->qd.at(q.slot) = Spec::QDraw{};  // (one-hot q: not drawn)
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > g_e->cfg().logit_rows) qlog::fail("spec", "spec_round_copy: %ld rows > logit_rows %d", rows, g_e->cfg().logit_rows);
  return spec_round(slots, draft_next, caps);
}
std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)},
          {"tree_seqs", double(s.tree_seqs)}, {"side_rows", double(s.side_rows)}, {"side_kept", double(s.side_kept)}};
}
// iface 1 draft_init(kind, args) → facts: kind must be the drafter init made. args (server/model.py draft_args, the
// same on every rank): round_cost (ms of a round by B sequences and R verify rows, flattened [B][rmax + 1]) + rmax +
// rate (r_1 … r_15, the conditional acceptance rates; the last repeated) → the round's verify rows by model/dfl_len.h
// (none: the per-sequence rule); th (P684's thresholds of drafts 2 …, P809's greedy ones the same — one rule for every
// temperature; XX_SPEC_TH / XX_SPEC_THG override).
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!g_e->drafter()) qlog::fail("draft_init", "no drafter: init's cfg.draft was None, or patch dflash2 off");
  if (kind != "dflash2") qlog::fail("draft_init", "drafter %s (this engine: dflash2)", kind.c_str());
  DflCost c;
  if (args.contains("round_cost")) {
    c.ms = args["round_cost"].cast<std::vector<float>>();
    c.rmax = args["rmax"].cast<int>();
    const auto r = args["rate"].cast<std::vector<float>>();
    if (r.empty() || r.size() > size_t(kDflLenMax)) qlog::fail("draft_init", "rate: %zu values (1 … %d)", r.size(), kDflLenMax);
    for (int j = 1; j <= kDflLenMax; j++) c.rate[j] = r[size_t(std::min<int>(j, int(r.size())) - 1)];
    if (c.rmax < 1 || c.ms.empty() || c.ms.size() % size_t(c.rmax + 1))
      qlog::fail("draft_init", "round_cost: %zu values, not B rows of rmax %d + 1", c.ms.size(), c.rmax);
  }
  const std::vector<double> th = args.contains("th") ? args["th"].cast<std::vector<double>>() : std::vector<double>{};
  {
    py::gil_scoped_release nogil;
    draft_make();
    g_e->set_cost(c);
    SpecRule& r = g_spec->rule;
    const char* e1 = std::getenv(PLUS_ENV("SPEC_TH"));
    const char* e2 = std::getenv(PLUS_ENV("SPEC_THG"));
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) {
      if (!(e1 && *e1)) r.th[i + 2] = float(th[i]);
      if (!(e2 && *e2)) r.thg[i + 2] = float(th[i]);
    }
  }
  py::dict f;
  f["drafts"] = g_ndraft;
  f["rmax"] = c.rmax;
  return f;
}
// tests (gate.py C): the drafts of a round at the slot's anchor (bonus `last` at position pos = its history) → drafts,
// their q probabilities
std::pair<std::vector<int>, std::vector<float>> draft_at(int slot, int last, int pos, int n) {
  if (!g_e->drafter()) qlog::fail("draft_at", "no drafter in this init");
  draft_make();
  (void)n;
  SpecSeq q;
  q.slot = slot, q.last = last, q.pos = pos;
  g_tg.draft({&q});
  return {q.drafts, q.qp};
}

// ---- the warm-up's serving rounds (kv_pool_init's warm, after Engine::warm's decode / verify shapes) ----------------
// Mistral 5 Nano's: what the server's first requests run once, in its call order — a prompt (fill PROMPT, the LAST
// step), its first token and first drafts (spec_begin) and draft rounds — for B 1, 4 and every slot at once, at the
// serving sampling (T 1) and greedy (T 0), three rounds each (a shape's first sight runs eagerly, the second is
// captured, the third replays); without a drafter run(LAST) and run(DECODE) the same way; then one long prompt past
// 16K positions (the prefill lanes at world 2, the global layers' long keys). Every slot reset after (nothing of it is
// served), the round counters zeroed; Engine::warm_end pins the graphs held as the kept set.
double rss_anon_gib() {
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0.0;
  char ln[256];
  double kb = 0;
  while (std::fgets(ln, sizeof ln, f))
    if (std::strncmp(ln, "RssAnon:", 8) == 0) kb = std::atof(ln + 8);
  std::fclose(f);
  return kb / (1024.0 * 1024.0);
}
double dev_free_gib() {
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  return double(fr) / double(1ull << 30);
}
void warm_serving() {
  const auto t0 = std::chrono::steady_clock::now();
  const EngineCfg& c = g_e->cfg();
  const int S = c.slots, n = 24;
  std::vector<int> Bs{1};
  for (int b : {4, S})
    if (b > Bs.back() && b <= S) Bs.push_back(b);
  auto draft_held = [] { return g_e->drafter() ? long(g_e->dflash()->d.graphs_held()) : 0L; };
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  double cap_gib = 0;  // the capture rounds' MemAvailable (each group's second round) …
  long cap_n = 0;      // … and the draft graphs they made: a draft graph's size at most
  std::string parts;
  int rounds = 0;
  for (double temp : {1.0, 0.0}) {
    for (int B : Bs) {
      CUDA_CHECK(cudaDeviceSynchronize());
      const double a = mem_available_gib(), dv = dev_free_gib(), ra = rss_anon_gib();
      const long dg = draft_held();
      std::vector<int> sl;
      for (int b = 0; b < B; b++) {
        std::vector<int> ids, pos;
        for (int j = 0; j < n; j++) ids.push_back(1000 + 37 * b + 11 * j), pos.push_back(j);
        fill(kPrompt, std::vector<int>(ids.begin(), ids.end() - 1), std::vector<int>(pos.begin(), pos.end() - 1), {b},
             {0, n - 1}, {ids.back()});
        if (g_ndraft) {
          step(kLast, {ids.back()}, {n - 1}, {b}, {0, 1}, false, {}, {});
          spec_begin(b, temp, 7 + b, 0, -1, 1.0, temp > 0 ? 0.005 : 0.0, 1.0, 0.0, 0.0, true);
        } else {
          run(kLast, {ids.back()}, {n - 1}, {b}, {0, 1}, {temp}, {-1}, {1.0}, {0.0}, {7 + b}, {n - 1}, {1.0}, {0.0},
              {0.0});
        }
        sl.push_back(b);
      }
      for (int r = 0; r < 3; r++, rounds++) {
        double ca = 0;
        long cg = 0;
        if (r == 1) {
          CUDA_CHECK(cudaDeviceSynchronize());
          ca = mem_available_gib(), cg = draft_held();
        }
        if (g_ndraft) {
          spec_round(sl, true, std::vector<int>(size_t(B), 64));
        } else {
          std::vector<int> ids, pos, ss{0};
          for (int b = 0; b < B; b++) ids.push_back(2000 + b), pos.push_back(n + r), ss.push_back(b + 1);
          run(kDecode, ids, pos, sl, ss, std::vector<double>(size_t(B), temp), std::vector<int>(size_t(B), -1),
              std::vector<double>(size_t(B), 1.0), std::vector<double>(size_t(B), 0.0),
              std::vector<int64_t>(size_t(B), 7), std::vector<int64_t>(size_t(B), n + r),
              std::vector<double>(size_t(B), 1.0), std::vector<double>(size_t(B), 0.0),
              std::vector<double>(size_t(B), 0.0));
        }
        if (r == 1) {
          CUDA_CHECK(cudaDeviceSynchronize());
          cap_gib += ca - mem_available_gib(), cap_n += draft_held() - cg;
        }
      }
      for (int b : sl) g_sq.erase(b), g_first.erase(b), g_e->reset(b);
      CUDA_CHECK(cudaDeviceSynchronize());
      char buf[160];
      std::snprintf(buf, sizeof buf, "%sT %g B %d %+.2f (device %+.2f · anon %+.2f · %ld draft graphs)",
                    parts.empty() ? "" : " · ", temp, B, mem_available_gib() - a, dev_free_gib() - dv,
                    rss_anon_gib() - ra, draft_held() - dg);
      parts += buf;
    }
  }
  {  // the long positions once: a prompt past 16K positions in steps of the engine's rows, its last row, first token,
     // drafts and 3 rounds (T 1, B 1) — their kernels' modules load here, before the pool sizes itself
    const int L = 16384 + 1024 + 1;
    const bool fits = c.ctx >= L + 64 && (!g_e->caches().pooled() || g_e->kv_free() >= g_e->kv_need(L + 64));
    if (!fits) {
      parts += " · long prompt skipped (context or warm-up pool room)";
    } else {
      CUDA_CHECK(cudaDeviceSynchronize());
      const double a = mem_available_gib(), dv = dev_free_gib(), ra = rss_anon_gib();
      const long dg = draft_held();
      const auto t1 = std::chrono::steady_clock::now();
      std::vector<int> ids(L);
      for (int j = 0; j < L; j++) ids[j] = 1000 + int((long(j) * 7919) % 190000);
      for (int p0 = 0; p0 < L - 1; p0 += c.max_rows) {
        const int p1 = std::min(L - 1, p0 + c.max_rows);
        std::vector<int> pos(p1 - p0);
        for (int j = p0; j < p1; j++) pos[j - p0] = j;
        fill(kPrompt, std::vector<int>(ids.begin() + p0, ids.begin() + p1), pos, {0}, {0, p1 - p0}, {ids[p1]});
      }
      if (g_ndraft) {
        step(kLast, {ids[L - 1]}, {L - 1}, {0}, {0, 1}, false, {}, {});
        spec_begin(0, 1.0, 7, 0, -1, 1.0, 0.005, 1.0, 0.0, 0.0, true);
        for (int r = 0; r < 3; r++, rounds++) spec_round({0}, true, {64});
      } else {
        run(kLast, {ids[L - 1]}, {L - 1}, {0}, {0, 1}, {1.0}, {-1}, {1.0}, {0.0}, {7}, {L - 1}, {1.0}, {0.0}, {0.0});
      }
      g_sq.erase(0), g_first.erase(0), g_e->reset(0);
      CUDA_CHECK(cudaDeviceSynchronize());
      char buf[200];
      std::snprintf(buf, sizeof buf, " · long prompt %d positions %.1f s %+.2f (device %+.2f · anon %+.2f · %ld draft "
                    "graphs)", L, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(),
                    mem_available_gib() - a, dev_free_gib() - dv, rss_anon_gib() - ra, draft_held() - dg);
      parts += buf;
    }
  }
  if (g_spec) g_spec->stats = SpecStats{};
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m1 = mem_available_gib();
  g_e->warm_end(cap_gib, cap_n);
  qlog::ok("engine", "rank%d · warm-up · serving rounds (prompt %d rows, first token, %d rounds) · %.1f s · MemAvailable "
           "%.2f → %.2f GiB: %s · capture rounds %.3f GiB for %ld draft graphs", c.rank, n, rounds,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, m1, parts.c_str(), cap_gib,
           cap_n);
}

// ---- vision (model/vision.h; server/media.py feed): the tower's rows into a prompt step's media rows -----------------
// patches uint8 [Σ t·h·w][1176] on the cpu (server/media.py: per temporal group the patch grid row-major, a patch
// (frame 2, channel 3, 14, 14)), grids [[t, h, w], …] (one item each), video 0 / 1 → the tower's rows (the rank that
// holds it; the other: none). A call the tower does not take (a grid not as vision.h says) raises ValueError.
void vision_encode(torch::Tensor pix, const std::vector<std::vector<int>>& grids, int video) {
  Vision* v = g_e->vision();
  if (!v) return;  // (the rank without the tower: its rows are zeros)
  TORCH_CHECK(pix.device().is_cpu() && pix.dtype() == torch::kUInt8 && pix.dim() == 2 && pix.size(1) == 1176,
              "vision: patches uint8 [P, 1176] on the cpu");
  pix = pix.contiguous();
  std::vector<VisItem> items;
  size_t off = 0;
  for (const auto& g : grids) {
    TORCH_CHECK(g.size() == 3 && g[0] > 0 && g[1] > 0 && g[2] > 0, "vision: a grid is [t, h, w]");
    VisItem it;
    it.bytes = pix.data_ptr<uint8_t>() + off * 1176, it.t = g[0], it.h = g[1], it.w = g[2], it.video = video != 0;
    off += size_t(g[0]) * g[1] * g[2];
    items.push_back(it);
  }
  TORCH_CHECK(off == size_t(pix.size(0)), "vision: the grids hold ", off, " patches, the tensor ", pix.size(0));
  py::gil_scoped_release nogil;
  v->encode(items);
}
void vision_stage(int r0, int n, int d0) {  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n)
  if (Vision* v = g_e->vision()) v->stage(r0, n, d0);
}
void set_input_embeds(const std::vector<int>& rows) {
  Vision* v = g_e->vision();
  g_e->set_input_embeds(rows, v ? v->staging() : nullptr);
}
// tests (gate.py, media prompts): given rows bf16 [n][6656] (the reference's vision rows) → staging rows [0, n) on the
// tower's rank (the other: nothing) — then set_input_embeds(rows) as the server does
void vision_put(torch::Tensor rows) {
  Vision* v = g_e->vision();
  if (!v) return;
  TORCH_CHECK(rows.is_cuda() && rows.dtype() == torch::kBFloat16 && rows.dim() == 2 && rows.size(1) == kHidden,
              "vision_put: bf16 [n, 6656] on the GPU");
  TORCH_CHECK(rows.size(0) <= v->stage_rows(), "vision_put: more rows than the staging holds");
  rows = rows.contiguous();
  CUDA_CHECK(cudaMemcpy(const_cast<bf16*>(v->staging()), rows.data_ptr(), size_t(rows.numel()) * 2,
                        cudaMemcpyDeviceToDevice));
}

// ---- tests --------------------------------------------------------------------------------------------------------
py::dict taps() {
  py::dict d;
  for (const auto& t : g_e->taps()) {
    const auto dt = t.dtype == 1 ? torch::kFloat32 : torch::kBFloat16;
    const std::vector<int64_t> sh(t.shape.begin(), t.shape.end());
    auto x = torch::empty(sh, torch::dtype(dt).device(torch::kCUDA));
    CUDA_CHECK(cudaMemcpy(x.data_ptr(), t.d, x.numel() * x.element_size(), cudaMemcpyDeviceToDevice));
    d[py::str(t.name)] = x;
  }
  return d;
}
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));  // (reads the dict with the GIL, releases it around the load)
  m.def("close", &engine_close, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{}, py::arg("next") = std::vector<int>{}, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(g_e->step(ids, pos, slot, ss, true, {}, false, true), g_e->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { g_e->commit(slots, keep); }, nogil());
  m.def("run", &run, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("temp"), py::arg("top_k"), py::arg("top_p"), py::arg("min_p"), py::arg("seed"), py::arg("ctr"),
        py::arg("rep"), py::arg("freq"), py::arg("pres"), nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  m.def("reset", &slot_reset, nogil());
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, long n) { g_e->set_history(s, n); }, nogil());
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"),
        py::arg("copies"), nogil());  // *opt* decode.copy_shared
  m.def("spec_logits", []() {
    torch::Tensor t = rows_out(g_last_verify, g_last_verify_rows);
    if (!g_last_tree) return t;  // (P813: the kept rows first, then the rest — a chain round's order)
    std::vector<int64_t> ix(g_tree_kept.begin(), g_tree_kept.end());
    std::vector<char> in(size_t(g_last_verify_rows), 0);
    for (int r : g_tree_kept) in[size_t(r)] = 1;
    for (int r = 0; r < g_last_verify_rows; r++)
      if (!in[size_t(r)]) ix.push_back(r);
    return t.index_select(0, torch::tensor(ix, torch::TensorOptions().dtype(torch::kInt64)).to(t.device()));
  }, nogil());
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  m.def("spec_verified", []() { return g_spec ? g_spec->verified : std::vector<int>{}; });
  // iface *opt* spec_mask (P808 tool_grammar / response_format, server/grammar.py): the slot's next draw only among
  // the ids whose bit is set (rows of ⌈vocab / 32⌉ little-endian uint32 words; b"" clears) — core/spec gm_set
  m.def("spec_mask", [](int s, const py::bytes& mask) {
    const std::string v = mask;
    if (!g_spec) qlog::fail("spec_mask", "the rounds' Spec is not made yet");
    py::gil_scoped_release nogil;
    g_spec->gm_set(s, v.data(), v.size());
  }, py::arg("slot"), py::arg("mask"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // (DFlash-2 has no confidence head: empty)
  m.def("spec_rule", [](const std::vector<double>& th, int fixed, int solo) {
    draft_make();
    SpecRule& r = g_spec->rule;
    for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = float(th[i]);
    if (fixed > 0) r.fixed = fixed;
    if (solo > 0) r.solo = solo;
    std::vector<double> out{double(r.fixed), double(r.solo)};
    for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
    return out;
  }, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    q.last = tok, q.drafts.clear(), q.conf.clear(), q.qp.clear(), q.src_ok = false;
    g_first.erase(s);
  }, py::arg("slot"), py::arg("token"));
  m.def("spec_draft", &spec_draft, nogil());
  m.def("spec_copy", [](int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
    draft_make();
    auto v = seqs_of({slot});
    v[0]->cap = cap;
    auto out = g_spec->copy(g_tg, *v[0], copy, follow, draft_next);
    g_glp.round(glp_rec, *g_spec, v, {out});
    return out;
  }, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1, py::arg("draft_next") = true, nogil());
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  m.def("draft_at", &draft_at, py::arg("slot"), py::arg("last"), py::arg("pos"), py::arg("n") = 0, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return g_e->prompt_lp(row0, t, top); });
  // *opt* logit_bias(slot, ids, vals) M · tok_lp(slot, top) M (−1 off) · tok_lp_out(slot) P → (lp, rank, ids, lps)
  PLUS_NS::lpb::def_tok(m, g_glp, []() -> TokLp& { return g_e->tok_lp(); });
  // *opt* [prefix] disk_* (tests/bind/disk_bind.h): the caches' bytes on disk; a load's slot as ckpt_share leaves it
  PLUS_NS::dkb::def(m, [] {
    return PLUS_NS::dkb::caches_src(g_e->caches(), g_e->comm(), g_e->stream(), g_e->rank(), g_e->world(),
                                    [](int d, long q, const std::vector<int>&) {
                                      g_sq.erase(d), g_first.erase(d);
                                      g_e->disk_placed(d, q);
                                    }, &slot_reset);
  });
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return g_e->ckpt_save(s, id); }, nogil());
  m.def("ckpt_save_at", [](int s, int id, long q) { return g_e->ckpt_save_at(s, id, q); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = g_e->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s), g_first.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) { g_sq.erase(d), g_first.erase(d); return g_e->ckpt_share(d, id); }, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  // *opt* server.checkpoint_resend (model.h last_save / last_load): the state after a prompt's LAST step and its logit
  // row; restored → L with logit row 0 for spec_begin (the slot's round state starts over, as ckpt_restore)
  m.def("last_save", [](int s, int id) { return g_e->last_save(s, id); }, nogil());
  m.def("last_load", [](int s, int id) {
    const long q = g_e->last_load(s, id);
    if (q >= 0) g_sq.erase(s), g_first.erase(s);
    return q;
  }, nogil());
  m.def("last_logits", []() { return rows_out(g_e->step_logits(), g_e->logit_rows_last()); }, nogil());  // (tests)
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  m.def("ckpt_need", [](long q) { return g_e->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("vision_encode", &vision_encode, py::arg("patches"), py::arg("grids"), py::arg("video") = 0);
  m.def("vision_stage", &vision_stage, nogil());
  m.def("set_input_embeds", &set_input_embeds, nogil());
  m.def("vision_put", &vision_put);
  m.def("vision_here", []() { return g_e->vision() != nullptr; });
  m.def("set_taps", [](const std::vector<int>& rows) { g_e->set_taps(rows); }, nogil());
  m.def("taps", &taps);
  m.def("info", [](bool full) { return g_e->plan_info(full); }, py::arg("full") = false);
  m.def("table", []() { return g_e->table(); });
  m.def("weight_bytes", []() { return g_e->weight_bytes(); });
  m.def("patch", [](const std::string& n, bool on) {
    patch::set(n, on);
    if (g_spec && n == "dist_sample") make_tg();  // (P812: read by the engine's target())
  });
  // FNV-1a 64 of the last step's final-norm rows [rows][6656] bf16 (the same bits print the same)
  m.def("hidden_hash", [](int rows) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h(size_t(rows) * kHidden * 2);
    CUDA_CHECK(cudaMemcpy(h.data(), g_e->hidden(), h.size(), cudaMemcpyDeviceToHost));
    uint64_t x = 1469598103934665603ull;
    for (uint8_t c : h) x = (x ^ c) * 1099511628211ull;
    return x;
  }, nogil());
  m.def("patch_on", [](const std::string& n) { return patch::on(n); });
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("sync", []() {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
  }, nogil());
  m.def("prof", &prof);
  m.def("mem_free", []() { return g_e->mem_free(); }, nogil());
  // (the binding's part: torch's cached blocks — the logit rows' tensors)
  m.def("mem_reclaim", []() { return g_e->mem_reclaim([] { c10::cuda::CUDACachingAllocator::emptyCache(); }); },
        nogil());
  // P3352's factor at the first start (server/lrbuild.py): the draft states' dump on / off, its rows, the factor attached
  // on every rank or none (a collective)
  m.def("draft_gdump", [](const std::string& prefix, int cap) { g_e->draft_gdump(prefix, cap); }, nogil());
  m.def("draft_gdump_rows", []() { return g_e->draft_gdump_rows(); }, nogil());
  m.def("draft_lr", [](const std::string& dir, long tag) { return g_e->draft_lr(dir, tag); }, nogil());
  // the server's call (server/main.py): kv_pool_init(memory_free_gib, kv_pool_gib, warm) — warm: the serving shapes'
  // eager runs and graph captures first (their memory before the pool takes the room left), then the pool and the
  // post-load check
  m.def("kv_pool_init", [](double reserve, double max_gib, bool warm) {
    if (warm) {
      g_e->warm();
      g_sq.clear(), g_first.clear();  // (every slot was reset)
      warm_serving();
    }
    return g_e->kv_pool_init(reserve, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", []() { return g_e->caches().pooled(); });
  m.def("kv_need", [](long t) { return g_e->kv_need(t); });
  m.def("kv_held", [](int s) { return g_e->kv_held(s); });
  m.def("kv_sole", [](int s) { return g_e->kv_sole(s); });
  m.def("kv_shared", [](long q) { return g_e->kv_shared(q); });
  m.def("kv_copies", [](long q) { return g_e->kv_copies(q); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
}
