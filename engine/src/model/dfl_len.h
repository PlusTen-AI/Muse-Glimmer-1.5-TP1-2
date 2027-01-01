// dfl_len.h — how many of a round's DFlash-2 drafts each sequence verifies (SpecTarget::lengths), the common drafter rule
// of 12-13 (CLAUDE.md §4 ①–③) for a block drafter without a confidence head. Host only (engine/tests/cpu/test_dfl_len.cpp
// runs it on the Mac). From Mistral 5 Nano's model/mtp_len.h (mtp_lengths, verified 12-18: tests/cpu/test_mtp_len.cpp,
// served rounds), itself DSV4.1 / Ergo / ERNIE P805 verify_joint's loop; the per-sequence fallback is GLM-5.3-Flash's
// DFlash2 rule P3303 with P684 / P809 (P3310: every sequence of a larger round by its own stopping rule).
//
// The block makes its 15 drafts in one forward whatever is verified, so the verify rows are the only choice:
//   table (draft_init's round_cost: ms of a round of B sequences and R verify rows, R = Σ (1 + k_b)) — the round's rows
//     added one at a time, each the largest next value of any sequence, while each raises the round's expected emitted
//     tokens per ms(B, R); the first pick that does not ends the rows. The value of a sequence's draft j + 1 is the
//     token it is expected to add: Π_{i ≤ j} qp_i · r_{j+1} (the drafts already drawn accepted with their own q
//     probability, EAGLE-2; draft j + 1 with the measured conditional rate r_{j+1}, MODEL)
//   no table (before the first measurement, or more sequences than its rows) — each sequence by its own stopping rule
//     (core/spec.h SpecRule): draft j + 1 kept while Π_{i ≤ j} qp_i ≥ th[j + 1] (thg for a greedy sequence); th null
//     (P684 off): every draft
// qp_i: a drawn draft's probability under the q it came from (the walk's softmax(S / T) over the 16), a greedy draft's
// argmax probability at temperature 1 (greedy_conf_rows; core/drafter.h Switches::lengths) — greedy and sampled
// sequences run the same rule (②), and the round's size and its row cost decide the lengths (① ③).
// Exact: the choice for draft j + 1 reads qp_1 … qp_j of its own sequence (never draft j + 1 itself) and the other
// sequences' drafts (independent draws) — a stopping time of the drafts: standard speculative sampling keeps the target's
// distribution (core/spec.h SpecRule's argument); greedy: any length gives plain decoding's tokens. The cap: a greedy
// sequence verifies at most cap − 1 drafts; drawn drafts are verified whatever the cap (it cuts the emitted tokens only —
// core/spec.cc).
#pragma once
#include <algorithm>
#include <vector>

namespace PLUS_NS {

constexpr int kDflLenMax = 31;   // drafts a sequence at most (the block's mask rows — P3390's 32-row block; the rates' length)
constexpr int kDflProbMax = 15;  // a drawn (T > 0) sequence's verified drafts at most: the sampled accepts' depth
                                 // (common kernels/sample P016 kBvMax, P019 / P812 kSparseMaxK) — as the 16-row block
constexpr int kDflRuleMax = 15;  // the per-sequence stopping rule's drafts at most (core/spec.h SpecRule th: 16 entries)

struct DflLenSeq {
  const float* qp = nullptr;  // the drafts' q probabilities (drafts of them)
  int drafts = 0;
  int cap = 0;                // > 0: at most cap tokens this round
  bool prob = false;          // drawn drafts (temp > 0)
  // a copy in a shared round (P168, decode.copy_shared — the binding's spec_round_copy): its drafts are copied tokens
  // without q probabilities, verified whole (≤ cap − 1: one-hot drafts at any temperature); with a table its rows count
  // in the round (each copied token as one expected token) and the others' rows are picked beside them; without one the
  // others keep their own stopping rule
  bool copy = false;
};

// the engine's cost model (MODEL: measured — step_prof of the verify + the draft at B sequences and R rows; nothing set:
// the per-sequence rule)
struct DflCost {
  std::vector<float> ms;           // [B][rmax + 1]: ms of a round of B sequences and R verify rows (R ≤ rmax)
  int rmax = 0;
  float rate[kDflLenMax + 1] = {};  // r_j (j ≥ 1): draft j accepted after drafts < j were
  bool on() const { return rmax > 0 && !ms.empty(); }
};

// th / thg: SpecRule::th / thg (index j = the decision for draft j; null th: P684 off — every draft; null thg: greedy
// sequences by th)
inline std::vector<int> dfl_lengths(const std::vector<DflLenSeq>& q, const DflCost& c, const float* th = nullptr,
                                    const float* thg = nullptr) {
  const int B = int(q.size()), W = c.rmax + 1;
  std::vector<int> n(B);
  int R = B;
  float E = float(B);  // every sequence emits a token (its first verify row's); a copy's rows whole
  for (int b = 0; b < B; b++) {
    n[b] = std::max(0, q[b].copy ? q[b].drafts : std::min(q[b].drafts, q[b].prob ? kDflProbMax : kDflLenMax));
    if (q[b].cap > 0 && (q[b].copy || !q[b].prob)) n[b] = std::max(0, std::min(n[b], q[b].cap - 1));
    if (q[b].copy) R += n[b], E += float(n[b]);
  }
  if (!c.on() || !B || size_t(B) * W > c.ms.size() || R > c.rmax) {
    if (!th) return n;
    for (int b = 0; b < B; b++) {  // each sequence by its own stopping rule (draft 1 always)
      if (q[b].copy) continue;
      const float* t = !q[b].prob && thg ? thg : th;
      n[b] = std::min(n[b], kDflRuleMax);  // (th / thg: 16 entries; a 16-row block's drafts all fit)
      int k = std::min(n[b], 1);
      float pr = 1.f;
      while (k < n[b]) {
        pr *= q[b].qp[k - 1];
        if (!(pr >= t[k + 1])) break;
        k++;
      }
      n[b] = k;
    }
    return n;
  }
  const float* ms = c.ms.data() + size_t(B - 1) * W;
  std::vector<float> p(B, 1.f);  // Π_{i ≤ k_b} qp_i of the drafts picked so far
  std::vector<int> k(B, 0), pick;
  float best = E / ms[R];
  size_t bm = 0;
  while (R < c.rmax) {
    int s = -1;
    float g = -1.f;
    for (int b = 0; b < B; b++)
      if (!q[b].copy && k[b] < n[b]) {
        const float v = p[b] * c.rate[k[b] + 1];
        if (v > g) g = v, s = b;
      }
    if (s < 0) break;
    if (!((E + g) / ms[R + 1] > best)) break;  // the first pick that does not raise tokens / ms ends the rows
    p[s] *= q[s].qp[k[s]], k[s]++, R++, E += g;
    pick.push_back(s);
    best = E / ms[R], bm = pick.size();
  }
  std::vector<int> out(B, 0);
  for (int b = 0; b < B; b++)
    if (q[b].copy) out[b] = n[b];
  for (size_t i = 0; i < bm; i++) out[pick[i]]++;
  return out;
}

}  // namespace PLUS_NS
