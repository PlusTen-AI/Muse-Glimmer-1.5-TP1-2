// test_dfl_len.cpp — model/dfl_len.h (the DFlash-2 verify lengths) on the host:
//   c++ -std=c++17 -O2 -DPLUS_NS=mg15 -I engine/src engine/tests/cpu/test_dfl_len.cpp -o /tmp/tdl && /tmp/tdl
// From Mistral 5 Nano's tests/cpu/test_mtp_len.cpp (the same loop), for 15 drafts and the per-sequence fallback.
// Cases: no table and no rule (every draft; a greedy sequence's cap; a drawn one's cap ignored) · the fallback ==
// core/spec.h SpecRule::next's loop (th / thg by temperature) over random rounds · free rows (every draft) · dear rows
// (none) · one sequence against the loop's brute force over its prefix lengths · two sequences (prefixes, the larger
// next value first) · the stopping-time property (draft j + 1's choice does not move when qp_{j+1} … change), table and
// fallback · a table with fewer rows than sequences (the fallback) · a dense model's table (rows cheap to 64, then a
// FLOP slope): 16 sequences take fewer drafts each than 1.
#include "model/dfl_len.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace PLUS_NS;
static int bad = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      bad++;                                            \
      std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

static std::vector<float> rates(float r0 = 0.8f, float step = 0.02f) {
  std::vector<float> r;
  for (int j = 0; j < kDflLenMax; j++) r.push_back(std::max(0.3f, r0 - step * j));
  return r;
}
// ms(B, R) = base + row · R, B ≤ Bmax, R ≤ rmax
static DflCost cost(float base, float row, std::vector<float> rate = rates(), int Bmax = 4, int rmax = 64) {
  DflCost c;
  c.rmax = rmax;
  for (int B = 1; B <= Bmax; B++)
    for (int R = 0; R <= c.rmax; R++) c.ms.push_back(base + row * R);
  for (size_t j = 0; j < rate.size() && j < size_t(kDflLenMax); j++) c.rate[j + 1] = rate[j];
  return c;
}
// core/spec.h SpecRule::next's loop (n = 1; while next(qp, n, kmax, greedy) n++), written out
static int rule_len(const float* qp, int kmax, const float* t) {
  if (kmax <= 0) return 0;
  int n = 1;
  for (;;) {
    if (n >= kmax || n >= 16) break;
    float pr = 1.f;
    for (int i = 0; i < n; i++) pr *= qp[i];
    if (!(pr >= t[n + 1])) break;
    n++;
  }
  return n;
}

int main() {
  unsigned st = 12345u;
  auto rnd = [&st] { st = st * 1664525u + 1013904223u; return float(st >> 8) / float(1 << 24); };
  std::vector<float> q1(15), q2(15);
  for (int i = 0; i < 15; i++) q1[i] = 0.95f - 0.02f * i, q2[i] = i == 1 ? 0.3f : 0.9f;
  auto seq = [](const std::vector<float>& q, int cap = 0, bool prob = false, int nd = -1) {
    return DflLenSeq{q.data(), nd < 0 ? int(q.size()) : nd, cap, prob};
  };
  float th[17], thg[17];
  for (int j = 0; j < 17; j++) th[j] = j < 2 ? 0.f : 0.45f, thg[j] = j < 2 ? 0.f : 0.30f;
  {  // no table, no rule: every draft; a greedy sequence's cap; a drawn one's cap ignored
    const auto k = dfl_lengths({seq(q1), seq(q2, 3), seq(q2, 3, true)}, DflCost{});
    CHECK(k == (std::vector<int>{15, 2, 15}), "no table: %d %d %d", k[0], k[1], k[2]);
  }
  {  // the fallback == SpecRule::next's loop, random rounds (greedy against thg, drawn against th; caps; no drafts)
    int n = 0;
    for (int t = 0; t < 20000; t++) {
      for (int j = 2; j < 17; j++) th[j] = 0.2f + 0.6f * rnd(), thg[j] = 0.1f + 0.6f * rnd();
      const int B = 1 + int(rnd() * 16) % 16;
      std::vector<std::vector<float>> qp(B, std::vector<float>(15));
      std::vector<DflLenSeq> q(B);
      for (int b = 0; b < B; b++) {
        for (float& x : qp[b]) x = rnd() < 0.3f ? 1.f : 0.5f + 0.5f * rnd();
        q[b] = DflLenSeq{qp[b].data(), rnd() < 0.1f ? 0 : 15, rnd() < 0.2f ? 1 + int(rnd() * 8) : 0, rnd() < 0.5f};
      }
      const auto k = dfl_lengths(q, DflCost{}, th, thg);
      for (int b = 0; b < B; b++) {
        int kmax = q[b].drafts;
        if (q[b].cap > 0 && !q[b].prob) kmax = std::max(0, std::min(kmax, q[b].cap - 1));
        const int want = rule_len(qp[b].data(), kmax, q[b].prob ? th : thg);
        CHECK(k[b] == want, "fallback: round %d seq %d: %d (SpecRule %d)", t, b, k[b], want);
        n += k[b] != want;
      }
      if (n) break;
    }
    for (int j = 0; j < 17; j++) th[j] = j < 2 ? 0.f : 0.45f, thg[j] = j < 2 ? 0.f : 0.30f;
  }
  {  // free / dear rows
    auto k = dfl_lengths({seq(q1), seq(q2)}, cost(20.f, 0.0001f));
    CHECK(k == (std::vector<int>{15, 15}), "free rows: %d %d", k[0], k[1]);
    k = dfl_lengths({seq(q1), seq(q2)}, cost(1.f, 100.f));
    CHECK(k == (std::vector<int>{0, 0}), "dear rows: %d %d", k[0], k[1]);
  }
  {  // one sequence: the loop's brute force over its prefix lengths
    const std::vector<float> rate = rates();
    for (float row : {0.05f, 0.5f, 2.f, 5.f, 8.f, 12.f}) {
      const DflCost c = cost(20.f, row, rate);
      const int k = dfl_lengths({seq(q1)}, c)[0];
      float E = 1.f, p = 1.f, best = E / c.ms[1];
      int kb = 0;
      bool up = true;
      for (int j = 0; j < 15 && up; j++) {
        const float g = p * rate[j];
        const float e = (E + g) / c.ms[2 + j];
        up = e > best;
        if (up) E += g, p *= q1[j], best = e, kb = j + 1;
      }
      CHECK(k == kb, "one sequence, row %g ms: %d (brute force %d)", row, k, kb);
    }
  }
  {  // two sequences: a prefix each; q2's drafts after its 0.3 worth little
    const auto k = dfl_lengths({seq(q1), seq(q2)}, cost(20.f, 1.5f));
    CHECK(k[0] >= 1 && k[1] >= 1 && k[0] > k[1], "two sequences: %d %d", k[0], k[1]);
  }
  {  // stopping time: the choice for draft j + 1 never reads qp_{j+1} (table and fallback)
    for (float x : {0.01f, 0.5f, 0.99f}) {
      std::vector<float> a = q1, a0 = q1;
      a[1] = x, a0[1] = 0.5f;
      const auto k = dfl_lengths({seq(a)}, cost(20.f, 3.f)), k0 = dfl_lengths({seq(a0)}, cost(20.f, 3.f));
      CHECK(std::min(k[0], 2) == std::min(k0[0], 2), "table: draft 2's choice moved with qp_2 = %g: %d vs %d", x, k[0],
            k0[0]);
      const auto f = dfl_lengths({seq(a)}, DflCost{}, th, thg), f0 = dfl_lengths({seq(a0)}, DflCost{}, th, thg);
      CHECK(std::min(f[0], 2) == std::min(f0[0], 2), "fallback: draft 2's choice moved with qp_2 = %g", x);
    }
  }
  {  // more sequences than the table's rows: the fallback
    DflCost c = cost(20.f, 1.f);
    c.ms.resize(size_t(c.rmax + 1) * 2);
    const auto k = dfl_lengths({seq(q1), seq(q1), seq(q1)}, c, th, thg);
    const int want = rule_len(q1.data(), 15, thg);
    CHECK(k == (std::vector<int>{want, want, want}), "3 sequences, table of 2: %d %d %d (rule %d)", k[0], k[1], k[2],
          want);
  }
  {  // a dense model's table: rows ~free to 64 (bytes), then 0.4 ms a row (FLOPs) — 16 sequences take fewer rows each
    DflCost c;
    c.rmax = 256;
    for (int B = 1; B <= 16; B++)
      for (int R = 0; R <= c.rmax; R++) c.ms.push_back(45.f + 0.6f * B + 0.02f * std::min(R, 64) + 0.4f * std::max(0, R - 64));
    const std::vector<float> r = rates(0.85f, 0.02f);
    for (int j = 0; j < 15; j++) c.rate[j + 1] = r[j];
    std::vector<DflLenSeq> one = {seq(q1)}, many(16, seq(q1));
    const int k1 = dfl_lengths(one, c)[0];
    const auto k16 = dfl_lengths(many, c);
    int sum = 0, mx = 0;
    for (int x : k16) sum += x, mx = std::max(mx, x);
    CHECK(k1 == 15 && mx < k1, "dense table: one sequence %d rows, 16 sequences Σ %d (max %d)",
          k1, sum, mx);
    std::printf("dense table: 1 sequence verifies %d drafts; 16 sequences %d drafts in all (max %d a sequence)\n", k1,
                sum, mx);
  }
  {  // a copy in a shared round (spec_round_copy): copied tokens, no qp — whole (≤ cap − 1 at any temperature), its
     // rows counted in the round; past the table's rows (or none) the others by their own rule
    DflLenSeq cp{nullptr, 40, 0, false};
    cp.copy = true;
    DflLenSeq cs = cp;
    cs.cap = 9, cs.prob = true;
    const DflCost c = cost(20.f, 0.3f);
    const auto k = dfl_lengths({seq(q1), cp}, c), k1 = dfl_lengths({seq(q1), seq(q1)}, c);
    CHECK(k[1] == 40, "copy: every copied token (%d)", k[1]);
    CHECK(k[0] <= k1[0] && 2 + k[0] + k[1] <= c.rmax, "copy rows in the round: %d (without %d)", k[0], k1[0]);
    CHECK(dfl_lengths({seq(q1), cs}, c)[1] == 8, "sampled copy at cap 9: 8");
    const auto kn = dfl_lengths({seq(q1), cp}, DflCost{}, th, thg), kr = dfl_lengths({seq(q1)}, DflCost{}, th, thg);
    CHECK(kn[1] == 40 && kn[0] == kr[0], "no table: copy whole, the other by its rule (%d / %d, alone %d)", kn[1], kn[0],
          kr[0]);
    DflLenSeq cl = cp;
    cl.drafts = 63;
    const auto kl = dfl_lengths({seq(q1), cl}, c, th, thg);
    CHECK(kl[1] == 63 && kl[0] == kr[0], "rows past the table: the rule (%d / %d)", kl[0], kl[1]);
  }
  std::printf("%s (%d failed)\n", bad ? "FAILED" : "OK", bad);
  return bad != 0;
}
