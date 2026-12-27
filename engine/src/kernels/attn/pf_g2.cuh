// pf_g2.cuh — P4738 attn_pf_g2: the prefill-kind turns kernel (common kernels/gqa/pf_turns.cuh, P2911 + P2912) with
// a turn that has both halves (P·V of tile u − 1, QK of tile u) issued as one stream of 64 steps (32 P·V, 32 QK) whose
// B fragments are loaded PD steps before their MMAs, across the P·V → QK boundary (in pf_turns.cuh the halves are two
// loops: ptxas fills each loop's ldmatrix queue, but the QK loop starts on a drained queue and the turn's end waits on
// the softmax's first multiplies). Everything else is pf_turns.cuh's: items, rows, loads, conversion, softmax, out step.
// Glimmer's G layers take it (attn.cu: PD 3 at kvh 1, 1 at kvh 2), its S layers with P4790 (PD 1).
//
// X (attn.cu, from the patches; 0 = P4738's kernel as it was): bit 1 P4791 attn_pf_gate — the CTA's gate rows into L2
// three turns before the loop ends (prefetch.global.L2, a 128-B line a thread) and the out step's 32 gate words a thread
// loaded before its arithmetic (Pol::pf_out2; Pol::pf_out loads one word an element after the previous element's store:
// y may alias g for the compiler, so its 32 DRAM reads ran one after another — 17 µs of a CTA's out step at 8192 rows
// @0, B 12-28 probe); bit 2 P4792 attn_pf_qn — the q rows' prep arithmetic here (Pol::q_norm16: muse's weightless
// qk-norm, × 3.87, RoPE on local layers — attn.cu prep_k's norm_rope on the same lanes) on the projection's raw q,
// staged as bf16 rows in a buffer the prologue does not use yet (bf16 rows: stage 2, FP8 / NVFP4: converted buffer 1)
// and read as the A fragments by ldmatrix — prep then writes no q (no q row written and read again a layer).
// Both are the same bits: the same out arithmetic on the same words; q's bf16 values from the same function.
//
// Bitwise contract: pf_turns.cuh's (P2912 on) — every accumulator sees the same MMAs with the same operands in the same
// order (a fragment loaded earlier holds the same bytes: the tiles it reads are written before the turn's barrier and
// overwritten only after both groups' turns past it, as pf_turns.cuh's). Turns with one half only (the first, the last,
// a tile no row of the warp sees) take pf_turns.cuh's loops.
// Where the rest goes (test_attn --pf-g2 probes, B 12-23, 8192 rows @128K kvh 1 NVFP4, 1.30× the 103 TF floor): the
// MMA + ldmatrix stream alone 1.135× (2.097 GHz held; the same time a MMA with a turn's MMAs doubled — not the turn
// change), the softmax beside it +5 %, the loads + NVFP4 conversion +6 % (non-MMA instructions of the other group's warp
// on the same SP slow its MMA issue).
#pragma once
#include <cuda_runtime.h>

#include "kernels/gqa/pf_turns.cuh"

namespace PLUS_NS {
namespace gqa {
namespace pfg2 {

using pft::bar_arrive;
using pft::bar_sync;
using pft::KT;
using pft::NT;
using pft::NW;
using pft::RT;
using pft::TN;
using pft::kTileB;

template <class Pol, int KF, int PD, int X>
__global__ void __launch_bounds__(NW * 32, 1) g2_k(typename Pol::Args A) {
  static_assert(!Pol::kRel, "the turns kernel has no relative bias");
  static_assert(PD >= 1 && PD <= 3, "fragments 1 … 3 steps ahead");
  constexpr bool XG = X & 1, XQ = X & 2;  // P4791 the gate rows / out step, P4792 q's prep here
  using SM = pft::Smem<KF>;
  constexpr bool SL = SM::SL, NV = SM::NV;
  constexpr int kG = Pol::kG, kKvH = Pol::kKvH, kHd = 128, HB = SL ? 256 : NV ? 64 : 128, PPH = HB / 16;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, gt = tid & 127;
  const int me = 1 + grp, other = 2 - grp;
  const auto& R = A.R;
  const bool local = Pol::kLocalBf16 ? SL : bool(A.local);
  const int RB = Pol::template row_bytes<KF>(A);
  const int pv = A.pv;

  // ---- the item (pf_turns.cuh's) ----
  int b, rem = blockIdx.x, r0 = 0, n = 0, p0 = 0;
  bool found = false;
  for (b = 0; b < R.B; ++b) {
    r0 = R.seq[b], n = R.seq[b + 1] - r0;
    if (n <= 0) continue;
    p0 = R.pos[r0];
    if (p0 < 0) continue;
    const int items = (kG * n + RT - 1) / RT * kKvH;
    if (rem < items) {
      found = true;
      break;
    }
    rem -= items;
  }
  if (!found) return;
  const int slot = R.slot[r0];
  const int g = rem % kKvH, rt = (kG * n + RT - 1) / RT - 1 - rem / kKvH;
  const int RT0 = rt * RT, RTe = min(RT0 + RT, kG * n);
  const int Pf = p0 + RT0 / kG, Pl = p0 + (RTe - 1) / kG;
  const int lo = local ? max(0, Pf - (Pol::kWindow - 1)) : 0, hi = Pl;
  const int ta = lo / TN, tb = hi / TN, ntl = tb - ta + 1;

  const int wr0 = RT0 + 16 * warp;
  const bool wact = wr0 < RTe;
  const int wrl = min(wr0 + 15, RTe - 1);
  const int twf = p0 + wr0 / kG, twl = p0 + wrl / kG;
  const int rowA = wr0 + g8, rowB = rowA + 8;
  const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
  const int tA = vA ? p0 + rowA / kG : twf, tB = vB ? p0 + rowB / kG : twf;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, O[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;

  auto raw = [&](int isv, int i) { return sm + (isv * SM::kNRaw + i % SM::kNRaw) * SM::kRaw; };
  auto conv = [&](int isv, int i) { return sm + SM::kConv + (2 * isv + (i & 1)) * kTileB; };
  auto dst = [&](uint8_t* base, int key, int c16) {
    return SL ? base + key * 256 + ((c16 ^ (key & 7)) << 4) : base + key * HB + c16 * 16;
  };
  auto sdst = [&](uint8_t* base, int key, int c16) { return base + TN * 64 + key * 16 + c16 * 4; };
  auto soff = [&](int isv, int c16) {
    if constexpr (NV) return 2 * kKvH * 64 + g * 16 + nv4_sword<Pol::kNv4KHalves>(isv, c16);
    else return 0;
  };
  auto load = [&](int isv, int i) {
    if (i >= ntl) return;
    const int j0 = (ta + i) * TN;
    uint8_t* base = raw(isv, i);
    const PageView& P = A.kv.pages;
    const int hoff = (isv ? kKvH * HB : 0) + g * HB;
    if (pv & 16) {
      const uint8_t* t0 = nullptr;
      if (j0 >= lo && j0 + TN - 1 <= hi) {
        if (A.kvw && j0 >= p0) {
          t0 = A.kvw + (long)(r0 + j0 - p0) * RB;
        } else if (!(A.kvw && j0 + TN - 1 >= p0)) {
          if (local) {
            const int rr = j0 % Pol::kRing;
            if (rr + TN <= Pol::kRing) t0 = A.kv.ring + slot * A.kv.ring_stride + (long long)rr * RB;
          } else if ((pv & 8) && P.page_rows >= TN) {
            const int g0 = j0 / P.page_rows, off0 = j0 - g0 * P.page_rows;
            if (off0 + TN <= P.page_rows) t0 = P.table[slot * P.pages + g0] + (long)off0 * RB;
          }
        }
      }
      if (t0) {
#pragma unroll
        for (int k = 0; k < TN * PPH / 128; ++k) {
          const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH;
          gk::cp16(dst(base, key, c16), t0 + (long)key * RB + hoff + c16 * 16, true);
          if constexpr (NV) gk::cp4(sdst(base, key, c16), t0 + (long)key * RB + soff(isv, c16), true);
        }
        return;
      }
    }
    const bool pa = (pv & 8) && !local && P.page_rows >= TN;
    const uint8_t *pg0 = nullptr, *pg1 = nullptr;
    int off0 = 0, prw = 0;
    if (pa) {
      prw = P.page_rows;
      const int g0 = j0 / prw;
      off0 = j0 - g0 * prw;
      pg0 = P.table[slot * P.pages + g0];
      if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
    }
    auto rowp = [&](int key) {
      const int j = j0 + key;
      if (A.kvw && j >= p0) return A.kvw + (long)(r0 + j - p0) * RB;
      if (pa) {
        const int e = off0 + key;
        return e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
      }
      if (!local) return P.at(slot, j);
      return static_cast<const uint8_t*>(A.kv.ring + slot * A.kv.ring_stride + (long long)(j % Pol::kRing) * RB);
    };
#pragma unroll
    for (int k = 0; k < TN * PPH / 128; ++k) {
      const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH, j = j0 + key;
      const bool ok = j >= lo && j <= hi;
      const uint8_t* rp = ok ? rowp(key) : nullptr;
      gk::cp16(dst(base, key, c16), ok ? rp + hoff + c16 * 16 : reinterpret_cast<const uint8_t*>(A.q), ok);
      if constexpr (NV) gk::cp4(sdst(base, key, c16), ok ? rp + soff(isv, c16) : reinterpret_cast<const uint8_t*>(A.q), ok);
    }
  };
  auto convert = [&](int isv, int i) {
    if (SL || i >= ntl) return;
    const uint8_t* src = raw(isv, i);
    uint8_t* dstb = conv(isv, i);
    if constexpr (NV) {
#pragma unroll
      for (int k = 0; k < TN * PPH / 128; ++k) {
        const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH;
        const uint4 v = *reinterpret_cast<const uint4*>(src + key * 64 + c16 * 16);
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(src + TN * 64 + key * 16 + c16 * 4);
        nv4_group<Pol::kNv4KHalves>(v, sw, dstb + key * 256, isv, c16, key);
      }
    } else {
#pragma unroll
      for (int k = 0; k < TN * 8 / 128; ++k) {
        const int p = gt + 128 * k, key = p >> 3, c16 = p & 7;
        const uint4 v = *reinterpret_cast<const uint4*>(src + key * 128 + c16 * 16);
        const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
        uint8_t* row = dstb + key * 256;
        *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
        *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
      }
    }
  };
  auto act_of = [&](int i) {
    const int j0 = (ta + i) * TN;
    return wact && j0 <= twl && (!local || j0 + TN - 1 >= twf - (Pol::kWindow - 1));
  };

  // P4792: this warp's raw q rows (and on local layers its token's (cos, sin)) requested before the tiles' copies
  float xq[16][4], qc[4] = {}, qsn[4] = {};
  const int qsrow = r0 + wr0 / kG;
  if constexpr (XQ) {
    if (wact) {
      const bf16* qp = A.q + (long)qsrow * A.ldq + (g * kG) * kHd + 4 * lane;
#pragma unroll
      for (int hh = 0; hh < 16; ++hh) {
        const uint2 u = *reinterpret_cast<const uint2*>(qp + hh * kHd);
        xq[hh][0] = gk::bf16_lo(u.x), xq[hh][1] = gk::bf16_hi(u.x), xq[hh][2] = gk::bf16_lo(u.y), xq[hh][3] = gk::bf16_hi(u.y);
      }
      Pol::q_cs(A, qsrow, lane, qc, qsn);
    }
  }
  load(grp, 0);
  gk::cp_commit();
  load(grp, 1);
  gk::cp_commit();
  if (grp == 1) bar_arrive(1, 256);
  uint32_t qa[8][4];
  if constexpr (XQ) {
    // P4792: this warp's 16 rows are KV head g's 16 q heads of one token (RT0 and wr0 are multiples of kG = 16): each
    // head's 128 values as prep_k reads them (a lane 4 values, 8 B; loaded above) → Pol::q_norm16 → bf16 rows in this
    // group's free buffer (the warp's 4 KB, 16-B pieces swizzled by row as the K tiles), then the A fragments by
    // ldmatrix (matrix i: rows 8·(i & 1) …, k piece 2·ks + (i >> 1) — qa[ks][i] of the global loads below)
    static_assert(kG == 16, "a warp's 16 rows = one token's 16 q heads");
    uint8_t* qs = (SL ? raw(grp, 2) : conv(grp, 1)) + (warp & 3) * 4096;
    if (wact) {
      Pol::q_norm16(A, xq, qc, qsn, lane);
#pragma unroll
      for (int hh = 0; hh < 16; ++hh)
        *reinterpret_cast<uint2*>(qs + hh * 256 + (((lane >> 1) ^ (hh & 7)) << 4) + (lane & 1) * 8) =
            make_uint2(gk::pack_bf16x2(xq[hh][0], xq[hh][1]), gk::pack_bf16x2(xq[hh][2], xq[hh][3]));
    }
    __syncwarp();
    const int qrow = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      if (wact) gk::ldsm_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                            qs + qrow * 256 + (((2 * ks + (lane >> 4)) ^ (qrow & 7)) << 4));
      else qa[ks][0] = qa[ks][1] = qa[ks][2] = qa[ks][3] = 0u;
    }
  } else {
    const bf16* qA = A.q + (long)(r0 + rowA / kG) * A.ldq + (g * kG + rowA % kG) * kHd;
    const bf16* qB = A.q + (long)(r0 + rowB / kG) * A.ldq + (g * kG + rowB % kG) * kHd;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int d = ks * 16 + 2 * t4;
      qa[ks][0] = vA ? *reinterpret_cast<const uint32_t*>(qA + d) : 0u;
      qa[ks][1] = vB ? *reinterpret_cast<const uint32_t*>(qB + d) : 0u;
      qa[ks][2] = vA ? *reinterpret_cast<const uint32_t*>(qA + d + 8) : 0u;
      qa[ks][3] = vB ? *reinterpret_cast<const uint32_t*>(qB + d + 8) : 0u;
    }
  }
  gk::cp_wait<1>();
  if constexpr (!SL) {
    convert(grp, 0);
    load(grp, 2);
    gk::cp_commit();
  }

  // this lane's ldmatrix addresses within a tile (pf_turns.cuh's): P·V step s (kk = s / 8, np = s % 8) and QK step s
  // (ks = s / 4, jp = s % 4)
  const int mi = lane >> 3, l7 = lane & 7;
  auto voff = [&](int s) {
    const int kk = s >> 3, np = s & 7, key = 16 * kk + 8 * (mi & 1) + l7, dc = 2 * np + (mi >> 1);
    return key * 256 + ((dc ^ l7) << 4);
  };
  auto koff = [&](int s) {
    const int ks = s >> 2, jp = s & 3, nt = 2 * jp + (mi >> 1), kc = 2 * ks + (mi & 1), key = nt * 8 + l7;
    return key * 256 + ((kc ^ l7) << 4);
  };

  uint32_t pfr[KT][4];
  bool actp = false;
  for (int u = 0; u <= ntl; ++u) {
    const bool act = u < ntl && act_of(u);
    const uint8_t* Kb = SL ? raw(0, u) : conv(0, u);
    const uint8_t* Vb = SL ? raw(1, max(u - 1, 0)) : conv(1, max(u - 1, 0));
    float S[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;

    bar_sync(me, 256);
    if (actp && act) {
      // ---- one stream: P·V(u − 1) steps 0 … 31, QK(u) steps 32 … 63, fragments PD steps ahead ----
      uint32_t fb[PD + 1][4];
      auto ld = [&](int s, uint32_t (&f)[4]) {
        if (s < 32) ldsm_x4_t(f[0], f[1], f[2], f[3], Vb + voff(s));
        else gk::ldsm_x4(f[0], f[1], f[2], f[3], Kb + koff(s - 32));
      };
#pragma unroll
      for (int s = 0; s < PD; ++s) ld(s, fb[s]);
#pragma unroll
      for (int s = 0; s < 64; ++s) {
        if (s + PD < 64) ld(s + PD, fb[(s + PD) % (PD + 1)]);
        const uint32_t* f = fb[s % (PD + 1)];
        if (s < 32) {
          const int kk = s >> 3, np = s & 7;
          gk::mma_bf16(O[2 * np], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], f[0], f[1]);
          gk::mma_bf16(O[2 * np + 1], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], f[2], f[3]);
        } else {
          const int ks = (s - 32) >> 2, jp = s & 3;
          gk::mma_bf16(S[2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], f[0], f[1]);
          gk::mma_bf16(S[2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], f[2], f[3]);
        }
      }
    } else {
      if (actp) {
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
          for (int np = 0; np < 8; ++np) {
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vb + voff(8 * kk + np));
            gk::mma_bf16(O[2 * np], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b0, b1);
            gk::mma_bf16(O[2 * np + 1], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b2, b3);
          }
        }
      }
      if (act) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
          for (int jp = 0; jp < KT; ++jp) {
            uint32_t b0, b1, b2, b3;
            gk::ldsm_x4(b0, b1, b2, b3, Kb + koff(4 * ks + jp));
            gk::mma_bf16(S[2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
            gk::mma_bf16(S[2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
          }
        }
      }
    }
    if (grp == 0 || u < ntl) bar_arrive(other, 256);
    if (u == ntl) break;
    if constexpr (XG) {  // P4791: the CTA's gate rows (8 tokens × KV head g's 16 heads: 4 KB a token) into L2
      if (u == max(ntl - 3, 0)) {
        const int w = tid >> 5;
        if (RT0 + kG * w < RTe) l2pf(A.g + (long)(r0 + RT0 / kG + w) * A.ldg + g * kG * kHd + lane * 64);
      }
    }

    // ---- softmax of tile u (pf_turns.cuh's) ----
    if (act) {
      const int j0 = (ta + u) * TN;
      float mt[2] = {-INFINITY, -INFINITY};
      const bool inner = wrl - wr0 == 15 && j0 + TN - 1 <= twf && (!local || j0 >= twl - (Pol::kWindow - 1));
      if (inner) {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            S[jn][e] = __fmul_rn(S[jn][e], kC1);
            mt[e >> 1] = fmaxf(mt[e >> 1], S[jn][e]);
          }
        }
      } else {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
            const bool vis = (hr ? vB : vA) && j <= t && (!local || j >= t - (Pol::kWindow - 1));
            S[jn][e] = vis ? __fmul_rn(S[jn][e], kC1) : -INFINITY;
            mt[hr] = fmaxf(mt[hr], S[jn][e]);
          }
        }
      }
      float alpha[2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 1));
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 2));
        const float mn = fmaxf(m[hr], mt[hr]), ms = mn == -INFINITY ? 0.f : mn;
        alpha[hr] = ex2a(m[hr] - ms);
        m[hr] = mn, mt[hr] = ms;
      }
      float rs[2] = {0.f, 0.f};
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          S[jn][e] = ex2a(S[jn][e] - mt[e >> 1]);
          rs[e >> 1] += S[jn][e];
        }
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
        l[hr] = __fadd_rn(__fmul_rn(l[hr], alpha[hr]), rs[hr]);
      }
      if (!(pv & 16) || __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int x = 0; x < 16; ++x) {
          O[x][0] *= alpha[0], O[x][1] *= alpha[0], O[x][2] *= alpha[1], O[x][3] *= alpha[1];
        }
      }
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        pfr[kk][0] = gk::pack_bf16x2(S[2 * kk][0], S[2 * kk][1]);
        pfr[kk][1] = gk::pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
        pfr[kk][2] = gk::pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
        pfr[kk][3] = gk::pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
      }
    }
    actp = act;

    // ---- the next tiles' operands (pf_turns.cuh's) ----
    if (grp == 1) bar_sync(3, 128);
    if constexpr (SL) {
      load(grp, u + 2);
      gk::cp_commit();
      gk::cp_wait<1>();
    } else {
      gk::cp_wait<1>();
      convert(grp, u + 1);
      load(grp, u + 3);
      gk::cp_commit();
    }
  }
  gk::cp_wait<0>();

  if constexpr (XG) {
    Pol::pf_out2(A, O, l, vA, vB, r0 + rowA / kG, r0 + rowB / kG, g * kG + rowA % kG, g * kG + rowB % kG, t4);
  } else {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
      Pol::pf_out(A, O, m[hr], l[hr], hr, srow, qh, t4);
    }
  }
}

template <class Pol, int KF, int PD, int X = 0>
void launch(const typename Pol::Args& a, int grid, cudaStream_t s) {
  constexpr int smem = pft::Smem<KF>::bytes;
  static_assert(smem <= kSmemBlock, "96 KiB a CTA (NVFP4 84 KiB)");
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(g2_k<Pol, KF, PD, X>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  g2_k<Pol, KF, PD, X><<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace pfg2
}  // namespace gqa
}  // namespace PLUS_NS
