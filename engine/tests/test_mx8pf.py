#!/usr/bin/env python3
"""test_mx8pf.py — P4734 proj_mx8 (kernels/gemm/mx8pf.cu: the attention projections' MXFP8 prefill GEMM with the weight
conversion at load and the activation quantized once a call, on the format library's MXFP8 prefill tiles) against
lin_forward_mx8 (common kernels/linear/linear_mx8.cu, the GEMM it replaces), no checkpoint: random NVFP4 codes / scales
of Muse Glimmer 1.5's projections (q‖k‖v‖gate 8704 / 4352 × 6656, o 6656 × 4096 / 2048, world 1 / 2) in muse's form 2.
  python3 engine/tests/test_mx8pf.py [--build] [--no-time] [--mid] [--inq]
  1. bits: at each shape mx8pf_forward == lin_forward_mx8 at M 8192, 2048, 640, 37 (the library's small tile) and 1;
     chunks [0, 2048) + [2048, 8192) and rows 0 / 777 / 8191 alone (mx8pf) == lin_forward_mx8's M 8192 rows
  2. ms (--no-time: none) at M 2048 / 8192 (and 640, the rule's first rows): the conversion (P4734 does it once at load;
     per call it would be the scratch form), the activation quantization, the GEMM alone and the whole call, vs the
     FP8 MMA floor (FLOPs ÷ 206 TFLOPS) and lin_forward_mx8's ms as recorded (glnode u-lin_mx8, 12-21; not run here)
  --mid: P2924 lin_mid at verify rows 24 / 28 / 32 / 36 on the attention shapes TP2 / TP1 in form 2 (common
     tests/bind/tune.cpp): the path the rule takes, µs (cold weights) of the decode kernel (P2924 off), the rule's
     choice and every launch shape, and each shape == the decode kernel's 64-row passes, bitwise
  --inq: P4735 qkvg_inq — the FFN boundary writing the MXFP8 activation (glue post_add_norm_mx8, into one row buffer:
     e4m3 6656 | ue8m0 208 | rest untouched) == the boundary (post_add_norm) + mx8pf_act, bytes and h, with and without
     the ablit edit, at M 8192 / 2048 / 640 / 37 / 1; mx8pf_gemm on that buffer == mx8pf_forward of the boundary's bf16 x
     (q‖k‖v‖gate TP2 / TP1); then ms (--no-time: none) of the boundary + mx8pf_act vs post_add_norm_mx8 at 4096 / 8192 rows
     (section 2's ms skipped with --inq)
  --small: P4736 proj_mx8_small — below 513 rows (M 1 … 512): mx8pf_forward with every MXFP8 prefill tile the model can
     pick (the rule, forced cfg 0 / 1 / 3 / 6) == lin_forward_mx8, bitwise; µs with the weights cold (copies ≥ 256 MB
     taken in turn) of lin_forward_mx8 and of each tile, vs the bytes floor of the MXFP8 copy (n · k · 33/32 ÷ 237 GB/s)
     (sections 1 and 2 skipped)
--build: compile only."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--mid", action="store_true")
ap.add_argument("--inq", action="store_true")
ap.add_argument("--small", action="store_true")
a = ap.parse_args()
P = ext.load("mx8pf", ["src/kernels/linear/linear.cu", "src/kernels/linear/linear_mx8.cu", "src/kernels/gemm/gemm.cu",
                       "src/kernels/gemm/mx8pf.cu", "src/kernels/glue/glue.cu", "src/core/weights.cc",
                       "src/model/patches.cc"],
             log="/tmp/build-mx8pf.log", ldflags=["-lcuda"])
LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-mx8pf.log") if a.mid else None
if a.build:
    print("[mx8pf] built", flush=True)
    sys.exit(0)

torch.manual_seed(0)
DEV = "cuda"
FP8_FLOPS = 206e12
SHAPES = [("qkvg TP1", 8704, 6656), ("qkvg TP2", 4352, 6656), ("o TP1", 6656, 4096), ("o TP2", 6656, 2048)]
OLD_MS = {("qkvg TP1", 2048): 3.307, ("qkvg TP1", 8192): 12.460, ("qkvg TP2", 2048): 1.672, ("qkvg TP2", 8192): 6.307,
          ("o TP1", 2048): 1.563, ("o TP1", 8192): 5.879, ("o TP2", 2048): 0.804, ("o TP2", 8192): 3.033}  # u-lin_mx8.log
GS = 13296.5  # ≈ 2688 / amax of a checkpoint's attention projection (test_lin_mx8.py's)
ok = True


def say(msg):
    print(f"[mx8pf] {msg}", flush=True)


def check(cond, msg):
    global ok
    say(("ok   " if cond else "FAIL ") + msg)
    ok = ok and bool(cond)


def rand_nvfp4(n, k):
    """codes [n, k/2], e4m3 scale bytes [n, k/16] (cpu): random, rows 0 … 7 planted (test_lin_mx8.py's)"""
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales = torch.randint(0x08, 0x7F, (n, k // 16), dtype=torch.uint8)
    g = k // 16
    scales[0] = 0
    scales[1, 0::2] = 0
    scales[2] = torch.randint(1, 8, (g,), dtype=torch.uint8)
    scales[3] = 0x7E
    scales[4] |= 0x80
    codes[5] = 0x88
    codes[6] = torch.tensor([0x77, 0xF7, 0x7F, 0xFF], dtype=torch.uint8)[torch.randint(0, 4, (k // 2,))]
    scales[6] = 0x7E
    scales[7, 1::2] = torch.randint(1, 8, (g // 2,), dtype=torch.uint8)
    return codes, scales


def rand_x(m, k):
    x = (torch.randn(m, k, device=DEV) * torch.exp2(torch.randint(-8, 9, (m, 1), device=DEV).float())).bfloat16()
    x[0, 0:32] = 0                                      # zero block
    x[0, 32:64] = 1e-38                                 # amax ≤ 448 · 2^-126
    x[0, 64:96] = torch.randn(32, device=DEV).bfloat16() * 1e-39  # bf16 subnormals
    x[0, 96] = 3584.0                                   # amax 448 · 2^3 exactly
    x[1, 5] = float("inf")                              # ±inf beside finite values
    x[1, 40] = float("-inf")
    return x


def same(y, ref):  # bitwise (NaN patterns included)
    return torch.equal(y.view(torch.int16), ref.view(torch.int16))


# ---- 1. bits ----------------------------------------------------------------------------------------------------------
hs = {}
for name, n, k in ([] if a.small else SHAPES):
    codes, scales = rand_nvfp4(n, k)
    h = P.load(codes, scales, GS)
    hs[name] = h
    x = rand_x(8192, k)
    Y = P.run_old(h, x, 8192)
    bad = []
    for M in (8192, 2048, 640, 37, 1):
        if not same(P.run_new(h, x, M), Y[:M] if M == 8192 else P.run_old(h, x, M)):
            bad.append(f"M {M}")
    if not same(torch.cat([P.run_new(h, x[0:2048], 2048), P.run_new(h, x[2048:8192].contiguous(), 6144)]), Y):
        bad.append("chunks")
    for r in (0, 777, 8191):
        if not same(P.run_new(h, x[r:r + 1].contiguous(), 1)[0], Y[r]):
            bad.append(f"row {r}")
    check(not bad, f"1. {name} ({P.path(h, 2048)} at 2048): mx8pf == lin_forward_mx8 at M 8192 / 2048 / 640 / 37 / 1, "
          f"chunks and rows alone == M 8192, bitwise{' (' + ', '.join(bad) + ')' if bad else ''}")

# ---- 2. ms ------------------------------------------------------------------------------------------------------------
if not a.no_time and not a.inq and not a.small:  # (--inq: its own ms only — section 2's are recorded, glspeed u-mx8pf.log)
    for name, n, k in SHAPES:
        h = hs[name]
        x = rand_x(8192, k)
        for M in (640, 2048, 8192):
            conv, act, gm, allm = P.bench(h, x, M, 20 if M <= 2048 else 10)
            fl = 2.0 * M * n * k / FP8_FLOPS * 1e3
            old = OLD_MS.get((name, M))
            o = f" · lin_forward_mx8 {old:.3f} ms ({old / fl:.2f}×, recorded)" if old else ""
            say(f"2. {name} M {M}: call {allm:.3f} ms ({allm / fl:.2f}×) = act {act:.3f} + GEMM {gm:.3f} ({gm / fl:.2f}×) "
                f"· floor {fl:.3f}{o} · conversion {conv:.3f} ms [{P.path(h, M)}]")
# ---- --small: P4736 below 513 rows ---------------------------------------------------------------------------------
if a.small:
    MS = (1, 16, 37, 64, 128, 227, 256, 384, 512)
    CFGS = (-1, 0, 1, 3, 6)  # (−1: the rule — M ≤ 512 cfg 1 —, then each tile the model's P900 table may pick)
    for name, n, k in SHAPES:
        per = n * k * 9 // 16 + n * k * 33 // 32  # (one handle: the NVFP4 weight + its MXFP8 copy)
        hl = [P.load(*rand_nvfp4(n, k), GS) for _ in range(max(2, (256 << 20) // per + 1))]
        x = rand_x(512, k)
        bad = []
        for c in CFGS:
            P.pf_force(c)
            for M in MS:
                if not same(P.run_new(hl[0], x, M), P.run_old(hl[0], x, M)):
                    bad.append(f"cfg {c} M {M}")
        check(not bad, f"small. {name}: mx8pf (rule, cfg 0 / 1 / 3 / 6) == lin_forward_mx8 at M "
              f"{' / '.join(map(str, MS))}, bitwise{' (' + ', '.join(bad) + ')' if bad else ''}")
        fl = n * k * 33 / 32 / 237e9 * 1e6
        for M in MS:
            it = 40
            P.pf_force(-1)
            old = min(P.bench_rot(hl, x, M, it, 0) for _ in range(3)) * 1e3
            t = {}
            for c in CFGS:
                P.pf_force(c)
                t[c] = min(P.bench_rot(hl, x, M, it, 1) for _ in range(3)) * 1e3
            P.pf_force(-1)
            best = min((c for c in CFGS if c >= 0), key=t.get)
            say(f"small. {name} M {M}: lin_forward_mx8 {old:.1f} µs · mx8pf rule {t[-1]:.1f} [{P.path(hl[0], M)}] · " +
                " · ".join(f"cfg {c} {t[c]:.1f}" for c in CFGS if c >= 0) +
                f" · best cfg {best} {t[best]:.1f} ({t[best] / fl:.2f}× the copy's bytes floor {fl:.1f}; "
                f"{old / t[best]:.2f}× faster than lin_forward_mx8)")
        for h in hl:
            P.free_h(h)
    P.pf_force(-1)
# ---- --inq: P4735 the boundary writing the MXFP8 activation ----------------------------------------------------------
if a.inq:
    K, KS = 6656, 6656 // 32
    g3 = torch.Generator(device=DEV).manual_seed(3)

    def rbf(m, sc=1.0):
        e = torch.randint(-6, 7, (m, 1), device=DEV, generator=g3).float()
        return (torch.randn(m, K, device=DEV, generator=g3) * sc * torch.exp2(e)).bfloat16()

    wp = (torch.randn(K, device=DEV, generator=g3) * 0.2 + 1).bfloat16().float()  # fp32(bf16(w + 1)): the load's form
    wn = (torch.randn(K, device=DEV, generator=g3) * 0.2 + 1).bfloat16().float()
    abv = torch.nn.functional.normalize(torch.randn(K, device=DEV, generator=g3), dim=0)
    none = torch.empty(0, device=DEV)
    bad = []
    for M in (8192, 2048, 640, 37, 1):
        av, h0 = rbf(M), rbf(M, 4.0)
        av[0] = 0  # a zero branch row
        if M > 2:
            h0[1, :64] = 0  # zero 32-column blocks of x
            av[2, 100] = 3e4  # one large column
        for lab, v, sv in (("", none, 0.0), (" ablit", abv, 0.37)):
            h1, h2 = h0.clone(), h0.clone()
            x, q, qs = P.bnd_act(av, wp, h1, wn, v, sv)
            buf = P.bndm(av, wp, h2, wn, v, sv)
            if not same(h1, h2):
                bad.append(f"M {M}{lab} h")
            if not torch.equal(buf[:, :K], q) or not torch.equal(buf[:, K:K + KS], qs):
                bad.append(f"M {M}{lab} bytes")
            if not bool((buf[:, K + KS:] == 255).all()):
                bad.append(f"M {M}{lab} past the row")
            if lab:
                continue
            for name in ("qkvg TP2", "qkvg TP1"):
                if not same(P.run_q(hs[name], buf, M), P.run_new(hs[name], x, M)):
                    bad.append(f"M {M} {name} gemm")
    check(not bad, "inq: post_add_norm_mx8 == post_add_norm + mx8pf_act (h, e4m3 rows, ue8m0, nothing past them; ablit "
          "on / off) at M 8192 / 2048 / 640 / 37 / 1, and mx8pf_gemm on its rows == mx8pf_forward of x (qkvg TP2 / TP1), "
          f"bitwise{' (' + ', '.join(bad[:6]) + ')' if bad else ''}")
    if not a.no_time:
        for M in (4096, 8192):
            av, h0 = rbf(M), rbf(M, 4.0)
            off, on = P.bench_bnd(av, wp, h0, wn, 20)
            fl = M * (2 * K * 2 + K * 2 + K + KS) / 237e9 * 1e3  # bytes: a, h read · h written · q, qs written
            say(f"inq M {M}: boundary + mx8pf_act {off:.3f} ms → post_add_norm_mx8 {on:.3f} ms (−{off - on:.3f}; bytes "
                f"floor {fl:.3f}, {on / fl:.2f}×)")
for h in hs.values():
    P.free_h(h)

# ---- --mid: P2924 at verify rows 24 … 36 (form 2) ---------------------------------------------------------------------
if a.mid:
    gen = torch.Generator().manual_seed(1)

    def rnv(n, k):
        c = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
        s = torch.randint(0x30, 0x41, (n, k // 16), dtype=torch.uint8, generator=gen)
        return c, s

    def mid_lin(n, k):
        c, s = rnv(n, k)
        h = LM.load_nvfp4(c, s, 1.0, 0)
        LM.nv_muse(h, GS, True)
        return h

    def passes(h, x, M):
        LM.patch_set("lin_mid", False)
        y = LM.run([h], x[:M].contiguous(), M, False)[0]  # (M ≤ 64: the decode kernel, one pass)
        LM.patch_set("lin_mid", True)
        return y

    say("mid: P2924 at verify rows 24 / 28 / 32 / 36, form 2 — µs (cold weights): decode kernel (P2924 off), the rule, "
        "every launch shape (nt, ck, st, q, groups, nc, w, chosen)")
    for name, n, k in SHAPES[1::2] + SHAPES[0::2]:  # (TP2 first: the served world)
        h0 = mid_lin(n, k)
        wb = n * k * 9 // 16
        copies = max(1, -(-64 * 2 ** 20 // wb))
        hl = [h0] + [mid_lin(n, k) for _ in range(copies - 1)]
        x = (torch.randn(64, k, device=DEV)).bfloat16().contiguous()

        def bench(M):
            return LM.bench([[c] for c in hl], x, M, False, 200) * 1e3

        bad = []
        for M in (24, 28, 32, 36):
            ref = passes(h0, x, M)
            LM.patch_set("lin_mid", False)
            dec = bench(M)
            LM.patch_set("lin_mid", True)
            rule = bench(M)
            cs = LM.mid_cands(h0, M, False)
            line = f"  {name} M{M}: decode {dec:.1f} · rule {rule:.1f} µs ·"
            for ci, c in enumerate(cs):
                LM.mid_force(ci)
                if not same(LM.run([h0], x[:M].contiguous(), M, False)[0], ref):
                    bad.append(f"M {M} shape {ci}")
                line += f" [{','.join(str(int(v)) for v in c)}] {bench(M):.1f}"
            LM.mid_force(-1)
            say(line)
        check(not bad, f"mid {name}: every launch shape at 24 … 36 rows == the decode kernel, bitwise"
              f"{' (' + '; '.join(bad[:4]) + ')' if bad else ''}")
        for c in hl:
            LM.free_lin(c)
say("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
