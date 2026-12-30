#!/usr/bin/env python3
"""test_lrhead.py — P3352 dfl_lrhead's kernels at Muse Glimmer 1.5's head shapes (fq6, 6656 → 101024 a TP2 rank /
202048 TP1; synthetic linears: random words are valid tiles), one GPU, no weights:
  rows    fitq_rows_make's copy, read back in its lane order, == fitq_reconstruct's q − c + c at every (n, k)
  rerank  fitq_rerank (after fitq_rotate) == the head's fp32 fitq_linear (Glimmer's switches: the engine's rule; and the
          decode kernel, force 1) bitwise at every listed column of every group row, nothing else written (−inf kept) —
          M 16 / 40 / 64 (a short last group), its octet forms 1 / 2 / 4 and the rule
  topsel  lr_topsel == the top K by (value, then the lower id) as a set, with heavy ties and without; its row −inf
  --time  cold ms a call: the head (the rule) against the shortlist's parts (B · g, A · u bf16 / NVFP4, lr_topsel,
          fitq_rotate, fitq_rerank) at TP2 / TP1 widths, M 16 / 64 (B 1 / 4 draft passes), K 128 / 256 / 512 — the
          rerank's lists random (no overlap between a block's rows: its most bytes); the bytes floors at 237 GB/s
  node, dev container:  python3 engine/tests/test_lrhead.py [--time]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
from test_fitqd import CODES, rand_lin  # noqa: E402

SRC = ["tests/bind/fitqd_k.cu", "src/kernels/lrhead/lrhead.cu", "src/kernels/linear/linear.cu", "src/core/weights.cc",
       "src/model/patches.cc"]
KH, R = 6656, 256


def lane_perm(K):
    """position p of a rows-copy row → its k (fitq_dense.h: block kb, quarter t, tile i, byte b ↦ 16i + {2t, 2t+1,
    2t+8, 2t+9}[b])"""
    p = torch.arange(K)
    kb, t, i, b = p // 128, (p % 128) // 32, (p % 32) // 4, p % 4
    return kb * 128 + i * 16 + 2 * t + torch.tensor([0, 1, 8, 9])[b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    X = ext.load("lrhead", SRC, log="/tmp/build-lrhead.log", ldflags=ext.ENGINE_LDFLAGS)
    X.init()
    torch.manual_seed(5)
    bad = []
    cv, W, c, unit, _ = CODES["fq6"]
    N = 101024
    st, sr, si, _, _ = rand_lin("fq6", KH, N, ro=1)
    # rows
    rows = X.rows_make(st, sr, si, cv, unit)
    Q = X.reconstruct(st, sr, si, cv, unit)  # [K][N] fp16 q − c
    perm = lane_perm(KH).cuda()
    qn = torch.empty_like(rows)
    qn[:, perm] = rows
    ok = bool(torch.equal(qn.float() - c, Q.t().float()))
    print(f"[rows] fq6 {KH}→{N}: the copy == q − c + c at every (n, k): {ok}", flush=True)
    bad += [] if ok else ["rows"]
    del Q, qn
    # rerank
    for M in (16, 40, 64):
        x = (torch.randn(M, KH, device="cuda") * 0.5).bfloat16()
        X.glim()
        X.force(0)
        y0 = X.head(st, sr, si, cv, unit, x)
        X.set_dk(False)
        X.force(1)
        y1 = X.head(st, sr, si, cv, unit, x)
        X.force(0)
        X.glim()
        same = bool(torch.equal(y0, y1))
        K = 256
        idx = torch.stack([torch.randperm(N, device="cuda")[:K] for _ in range(M)]).int()
        for r in range(2, M, 2):  # (columns a block's rows share too)
            idx[r, :64] = idx[r - 1, :64]
        for no in (0, 1, 2, 4):
            X.test_rerank(no)
            y = torch.full((M, N), float("-inf"), device="cuda")
            X.rerank(st, sr, si, cv, unit, rows, x, idx, 16, 1, y)
            want = torch.full_like(y, float("-inf"))
            for g0 in range(0, M, 16):
                g1 = min(M, g0 + 16)
                cols = torch.unique(idx[g0 + 1:g1].reshape(-1).long()) if g1 - g0 > 1 else None
                if cols is not None:
                    want[g0:g1, cols] = y0[g0:g1, cols]
            eq = bool(torch.equal(y.view(torch.int32), want.view(torch.int32)))
            print(f"[rerank] M {M} octets {no or 'rule'}: == the head's fp32 bits at every listed column, -inf "
                  f"elsewhere: {eq} (head rule == decode kernel: {same})", flush=True)
            if not (eq and same):
                bad.append(f"rerank M {M} no {no}")
        X.test_rerank(0)
    # topsel
    for M, n, ties in ((16, 101024, True), (64, 202048, False), (5, 4096, True)):
        sc = (torch.randint(0, 3000, (M, n), device="cuda").float() if ties else torch.randn(M, n, device="cuda"))
        for K in (64, 256, 1024):
            idx, lh = X.topsel(sc, K)
            ref = torch.sort(sc, dim=1, descending=True, stable=True).indices[:, :K].sort(1).values  # (ties: lower id)
            got = idx.long().sort(1).values
            ok = bool(torch.equal(ref, got)) and bool(torch.isinf(lh).all()) and bool((lh < 0).all())
            print(f"[topsel] M {M} n {n} {'ties' if ties else 'distinct'} K {K}: == reference set: {ok}", flush=True)
            bad += [] if ok else [f"topsel {M} {n} {K}"]
    if a.time:
        for N in (101024, 202048):
            stt, srt, sit, _, gb = rand_lin("fq6", KH, N, ro=1)
            rw = X.rows_make(stt, srt, sit, cv, unit)
            A = (torch.randn(N, R, device="cuda") * 0.05).bfloat16()
            Bm = (torch.randn(R, KH, device="cuda") * 0.012).bfloat16()
            for M in (16, 64):
                x = (torch.randn(M, KH, device="cuda") * 0.5).bfloat16()
                for K in (128, 256, 512):
                    idx = torch.stack([torch.randperm(N, device="cuda")[:K] for _ in range(M)]).int()
                    r = X.bench(stt, srt, sit, cv, unit, rw, x, A, Bm, idx, a.iters)
                    hd, lb, la, la4, ts, rot, rr = (v * 1e3 for v in r)
                    short = lb + la4 + ts + rot + rr
                    rrb = (M - M // 16) * K * KH  # rerank row bytes (no overlap)
                    print(f"[time] N {N} M {M} K {K}: head {hd:7.1f} µs (floor {gb / 237e3 * 1e3:6.1f}) · B·g {lb:5.1f} · "
                          f"A·u bf16 {la:6.1f} / nvfp4 {la4:6.1f} (floors {N * R * 2 / 237e3:5.1f} / "
                          f"{N * R * 0.5625 / 237e3:5.1f}) · topsel {ts:6.1f} · rotate {rot:4.1f} · rerank {rr:6.1f} "
                          f"(floor {rrb / 237e3:6.1f}) · shortlist (nvfp4 A) {short:7.1f} µs = {short / hd:.2f}× the head",
                          flush=True)
            del stt, rw, A
    print("[lrhead] " + ("all bits as stated" if not bad else "FAILED: " + ", ".join(bad)), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
