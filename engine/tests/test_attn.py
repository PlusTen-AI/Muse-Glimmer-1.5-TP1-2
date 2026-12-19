#!/usr/bin/env python3
"""test_attn.py — the attention family (engine/src/kernels/attn on the library kernels/gqa), one GPU run, both worlds
(kvh 1 = TP2's rank: 16 q / 1 KV head; kvh 2 = TP1: 32 / 2) and both [model] kv_dtype forms (fp8 — the default —, bf16):
1. rope table (inv_freq vs this node's torch host computation — info; cos/sin == fp32(fp64 cos / sin)) and prep (weightless
   q / k norms, q × 3.87, NEOX RoPE, the KV rows) vs the engine's rounding points in torch (fp32 F.rms_norm, × 3.87, RoPE
   in fp32, one bf16 rounding; fp8: K, V = e4m3 of the bf16 values, unit scale), both layer kinds, decode- /
   prefill-kind, the prefill ring store; q vs the references' own form (transformers / vLLM: bf16 after the norm, after
   × 3.87, bf16 RoPE on bf16 cos / sin) as info (bf16 ulps)
2. core vs an fp64 reference with the σ gate on the stored rows (G pages, S ring + window 2048): decode-kind 4 × 16,
   32 × 1 and the serving slots' verify (16 × 16 TP2 / 8 × 16 TP1: M 256 / 128), prefill-kind 4096 @3000 (S across the
   window: ring + the chunk's rows)
3. bitwise: a sequence alone == inside 4 × 16 / the slots × 16 (and a row alone == inside 32 × 1); prefill 4096 ==
   2 × 2048 (S: the ring store between); each speed patch off == on (P2900 / P2902 decode; P2910 at 16 / 5 + 12 / 5 rows a
   sequence, its 4 / 5 / 8 warps forced; prefill base == P2911 == P2912 (the library's turns kernel)); P2928 (the
   decode item order) and P2929 (the decode turns kernel) off == on at 4 × 16 and at 5 + 12 / 1 × 7 / a row tile with no
   key in the last chunk (2036 + 16) — glim-u2
4. decode-kind 1 × 16 at 1M − 16 (G, both worlds and forms): 2 rows vs fp64, P2900 / P2902 / P2910 / P2928 / P2929 bits
4b. --ref DIR (tools/ref/mg15_ref.py's dumps: <DIR>/<name>.safetensors with --kv fp8, <DIR>/kv-bf16/ with --kv bf16):
   the detail layers 0 / 3 / 48 / 51 (S, G, S, G) of short and doc_long (4,975 tokens: past the window), each kept
   row its own sequence — our prep on the dump's q_lin / k_lin vs its q (× 3.87) and its cache rows (K rel rms, V
   bitwise), then our core on its cache rows (every position) with our q and its gate vs its og (gated attention
   output); kvh 2 (TP1, all heads) and kvh 1 (TP2: rank 0's and rank 1's halves). Rel rms bounds: q 1e-2, K 3e-2
   (fp8: e4m3 steps where the two RoPE roundings straddle one) / 1e-2, y 2e-2 — a formula or layout slip is O(1)
5. ms (L2 flushed, CUDA events, median of 7; decode-kind layers prep + core + fold as one CUDA graph) vs the floors (KV
   bytes at 237.6 GB/s; the bf16 mma.sync rate 101 TFLOPS), each world: decode B × n = 1 × 1 / 4 × 1 / 1 × 16 / 4 × 16
   (M 1 / 4 / 16 / 64; bf16: the 16-row ones) and the serving slots × 16 (16 × 16 TP2, 8 × 16 TP1) at 8K and 128K, 1 × 16
   at 1M, P2910 off / on at 16 rows; prefill one 8192-row chunk @0 and @128K (base / P2911 / P2912); the step = 13 G +
   39 S layers — fp8 vs bf16 side by side
6. --u2 (glim-u2 12-19): only what P2928 / P2929 change — the decode-kind core of 2–3 and 4 (no prep, no prefill, no
   dumps), then the G layer's ms (prep + core + fold graph, L2 flushed) base / P2928 / P2928 + P2929 at 8K 1 × 16 /
   4 × 16, 128K 1 × 16 / 4 × 16 / the slots × 16, 1M 1 × 16 vs the bytes floor and the FLOP floor (both worlds, forms)
  tools/agent.sh s2c --gpu python3 engine/tests/test_attn.py
      (--build: compile only; --no-time; --kvh 1|2: one world; --fmt fp8|bf16: one form; --u2)"""
import argparse
import math
import os
import statistics
import sys

import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-attn.log")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--kvh", type=int, default=0, help="one world only: 1 (TP2) or 2 (TP1); default both")
ap.add_argument("--fmt", default="", choices=["", "fp8", "bf16"], help="one kv_dtype only; default both")
ap.add_argument("--ref", default="", help="the reference dumps' folder (4b; fp8 KV there, bf16 KV in its kv-bf16/)")
ap.add_argument("--u2", action="store_true", help="glim-u2: the decode-kind core checks and the P2928 / P2929 ms only")
ap.add_argument("--u2-pair", action="store_true", help="with --u2: the ms arms P2928 + P2929 and + P2930 only")
ap.add_argument("--u2-ctx", action="store_true", help="glim-u2 run 3: only the G layer's base path vs the long-context "
                "form (P2928 / P2929 / P2930) at 8K … 1M — ms and their outputs' bits (no core checks)")
a = ap.parse_args()
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log)
if a.build:
    print("[attn] built", flush=True)
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
BF, F8, U8, I32 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8, torch.int32
E = torch.empty(0, device=dev)
RING, PR, WIN = m.RING, 2048, 2048  # ring rows a slot, page rows (test), the S window
BW = 237.6e9
PEAK = 101e12  # bf16 mma.sync m16n8k16, GB10 (Ergo test_attn --probe)
QS = torch.tensor(3.87, dtype=torch.float32).item()  # fp32(3.87) as the kernel multiplies
KVHS = (a.kvh,) if a.kvh else (1, 2)
FP8, BF16 = 1, 0  # kv_dtype codes (attn.h AttnKvFmt)
FMTS = {"fp8": (FP8,), "bf16": (BF16,)}.get(a.fmt, (FP8, BF16))
FN = {FP8: "fp8", BF16: "bf16"}
fails = []


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def check(tag, ok, msg):
    say(tag, ("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(tag)


def rows_of(seqs):  # [(slot, p0, n)] → pos, slot, seq (int32 device)
    pos, slot, seq = [], [], [0]
    for s, p0, n in seqs:
        pos += list(range(p0, p0 + n))
        slot += [s] * n
        seq.append(seq[-1] + n)
    t = lambda v: torch.tensor(v, dtype=I32, device=dev)  # noqa: E731
    return t(pos), t(slot), t(seq)


def rb(kvh, fmt):  # KV row bytes: K[kvh][128] ‖ V[kvh][128] e4m3 / bf16
    return (256 if fmt == FP8 else 512) * kvh


def store(x, fmt):  # float / bf16 values → the cache's element type (fp8: e4m3 of the bf16 value), contiguous
    x = x.to(BF).contiguous()
    return x.to(F8) if fmt == FP8 else x


_kv = {}


def gen_kv(slot, n, kvh, fmt):
    """one slot's K/V rows for positions 0 … n−1: (K, V float [n, kvh, 128] of the stored values; rows [n, rb] U8)"""
    key = (slot, n, kvh, fmt)
    if key not in _kv:
        g = torch.Generator(device=dev).manual_seed(1000 + 10 * slot + kvh)
        K = torch.randn(n, kvh, 128, device=dev, generator=g) * (0.7 + 0.6 * torch.rand(n, kvh, 1, device=dev, generator=g))
        V = torch.randn(n, kvh, 128, device=dev, generator=g)
        Kq, Vq = store(K, fmt), store(V, fmt)
        rows = torch.cat([Kq.reshape(n, kvh * 128).view(U8), Vq.reshape(n, kvh * 128).view(U8)], 1)
        _kv[key] = (Kq.float(), Vq.float(), rows)
    return _kv[key]


def rand_rows(*shape, fmt):  # random finite rows as bytes: e4m3 (exponent ≤ 7: |x| < 2) or bf16 N(0, 1)
    if fmt == FP8:
        return torch.randint(0, 256, shape, dtype=U8, device=dev) & 0xBF
    return torch.randn(*shape[:-1], shape[-1] // 2, device=dev).to(BF).view(U8)


class Full:  # paged positional rows, the pages of a slot shuffled in a pool
    def __init__(self, slots, ctx, kvh, fmt):
        self.np, self.w, self.fmt = -(-ctx // PR), rb(kvh, fmt), fmt
        self.pool = torch.zeros(slots * self.np, PR, self.w, dtype=U8, device=dev)
        self.perm = torch.randperm(slots * self.np, device=dev)
        self.table = (self.pool.data_ptr() + self.perm.to(torch.int64) * PR * self.w).view(slots, self.np)

    def fill_rand(self):
        for i in range(0, self.pool.shape[0], 64):  # in pieces (a 1M pool's random bytes at once doubles the memory)
            p = self.pool[i:i + 64]
            p.copy_(rand_rows(*p.shape, fmt=self.fmt))

    def idx(self, slot, pos):
        return self.perm[slot * self.np + pos // PR], pos % PR

    def write(self, slot, rows, p0=0):
        pos = torch.arange(p0, p0 + rows.shape[0], device=dev)
        self.pool[self.idx(slot, pos)] = rows

    def read(self, slot, pos):
        return self.pool[self.idx(slot, torch.as_tensor(pos, device=dev))]

    def rows(self, slot, n):
        return self.read(slot, torch.arange(n, device=dev))


def ring_fill(ring, slot, rows, p_lo, p_hi):  # ring rows of positions p_lo … p_hi − 1 (rows indexed by position)
    pos = torch.arange(max(p_lo, 0), p_hi, device=dev)
    ring[slot, pos % RING] = rows[pos]


def kv_float(rows, kvh, fmt):  # rows [n, rb] → K, V float [n, kvh, 128]
    n = rows.shape[0]
    b = rows.contiguous().view(F8 if fmt == FP8 else BF).float().view(n, 2, kvh, 128)
    return b[:, 0], b[:, 1]


def same_bits(a_, b_):
    return torch.equal(a_.contiguous().view(torch.int16), b_.contiguous().view(torch.int16))


def cmp_bits(tag, got, ref, dt=BF):  # got / ref: bytes or values of dtype dt (bf16 / e4m3)
    gv, rv = got.contiguous().view(dt).float(), ref.contiguous().view(dt).float()
    bad = gv != rv
    rel = ((gv - rv).abs() / rv.abs().clamp(min=1e-3)).max().item()
    check(tag, bad.float().mean().item() < 2e-3 and rel <= (0.13 if dt == F8 else 0.008),
          f"{bad.sum().item()} / {bad.numel()} values differ, max rel {rel:.3f}")


def ulp_info(got, ref):  # bf16 ulps between two bf16 tensors: (share differing, max ulps)
    gi, ri = got.contiguous().view(torch.int16).int(), ref.contiguous().view(torch.int16).int()
    gi = torch.where(gi < 0, -(gi & 0x7FFF), gi)  # sign-magnitude → ordered
    ri = torch.where(ri < 0, -(ri & 0x7FFF), ri)
    d = (gi - ri).abs()
    return (d > 0).float().mean().item(), d.max().item()


# ---------------------------------------------------------------------------------------------------- 1. rope + prep
INVF_T = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float) / 128))  # transformers / vLLM (CPU, fp32)
INVF = m.inv_freq()
nd = (INVF != INVF_T).sum().item()
say("inv_freq", f"host table vs this node's torch: {nd} of 64 differ (info: the table is torch 2.15 arm64's; a correctly "
    "rounded pow differs in 18)")
INVF_D = INVF.to(dev)


def ref_cs(pos):  # fp64 angles of the table's frequencies, cos / sin rounded to fp32
    fr = pos.double()[:, None] * INVF_D.double()[None]
    return fr.cos().float(), fr.sin().float()


def rope_neox(xf, c, s):  # NEOX RoPE on fp32 x [M, H, 128] in fp32 (no rounding), cos / sin fp32 [M, 64]
    c, s = c[:, None], s[:, None]
    x1, x2 = xf[..., :64], xf[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def tf_form(x, scale, pos, rope):  # transformers / vLLM: bf16 after the norm, after × scale; RoPE in bf16 (fp32 angle)
    n = x.float()
    n = (n * torch.pow(n.pow(2).mean(-1, keepdim=True) + 1e-5, -0.5)).to(BF)
    if scale != 1.0:
        n = n * scale
    if rope:
        fr = (pos.float()[:, None] * INVF_T.to(dev)[None])
        emb = torch.cat([fr, fr], -1)
        c, s = emb.cos().to(BF)[:, None], emb.sin().to(BF)[:, None]
        rot = torch.cat([-n[..., 64:], n[..., :64]], -1)
        n = n * c + rot * s
    return n


def test_prep(kvh, fmt):
    QH, QC, KC = 16 * kvh, 2048 * kvh, 128 * kvh
    seqs = [(0, 0, 5), (1, 700, 3), (2, 123456, 1), (3, 1000000, 2)]
    pos, slot, seq = rows_of(seqs)
    M = pos.numel()
    cs = torch.empty(M, 64, 2, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    c, s = ref_cs(pos.long())
    if fmt == FMTS[0]:
        check(f"rope kvh{kvh}", torch.equal(cs[..., 0], c) and torch.equal(cs[..., 1], s), "cos / sin == fp32(fp64 cos / sin)")
    fc = Full(4, 1000064, kvh, fmt)
    ring = torch.zeros(4, RING, rb(kvh, fmt), dtype=U8, device=dev)
    W = 2 * QC + 2 * KC
    dt = F8 if fmt == FP8 else BF
    for full in (False, True):
        for kind in (0, 1):
            buf = (2 * torch.randn(M, W, device=dev)).to(BF)
            buf0 = buf.clone()
            kvw = torch.zeros(M, rb(kvh, fmt), dtype=U8, device=dev)
            q, k, v = buf[:, :QC], buf[:, QC:QC + KC], buf[:, QC + KC:QC + 2 * KC]
            qo = q if kind == 0 else torch.empty(M, QC, dtype=BF, device=dev)  # in place / apart
            m.prep(pos, slot, seq, q, k, v, full, kvh, fmt, fc.table if full else E, PR, E if full else ring,
                   E if full else cs, qo, kvw, kind)
            if kind == 1 and not full:
                m.ring_store(pos, slot, seq, kvh, fmt, ring, kvw)
            torch.cuda.synchronize()
            q0 = buf0[:, :QC].view(M, QH, 128)
            k0 = buf0[:, QC:QC + KC].view(M, kvh, 128)
            v0 = buf0[:, QC + KC:QC + 2 * KC]
            rq = Fn.rms_norm(q0.float(), (128,), None, 1e-5) * QS  # fp32, × 3.87, (RoPE,) one bf16 rounding
            rk = Fn.rms_norm(k0.float(), (128,), None, 1e-5)
            if not full:
                rq, rk = rope_neox(rq, c, s), rope_neox(rk, c, s)
            rq, rk = rq.to(BF), rk.to(BF)
            tag = f"prep {FN[fmt]} kvh{kvh} {'G' if full else 'S'} {'prefill' if kind else 'dec'}"
            if full:
                got = fc.read(slot.long(), pos.long())
            elif kind == 0:
                got = ring[slot.long(), pos.long() % RING]
            else:
                got = kvw
                check(tag + " ring", torch.equal(ring[slot.long(), pos.long() % RING], kvw),
                      "ring_store: ring rows == kvw rows (every row within its window)")
            esz = 1 if fmt == FP8 else 2
            cmp_bits(tag + " K", got[:, :KC * esz], store(rk.reshape(M, KC), fmt).view(U8), dt)
            check(tag + " V", torch.equal(got[:, KC * esz:], store(v0, fmt).view(U8)),
                  "V rows == " + ("e4m3(bf16 v) (unit scale)" if fmt == FP8 else "bf16 v"))
            cmp_bits(tag + " q", qo, rq.reshape(M, QC))
            if kind == 0 and fmt == FMTS[0]:
                sel = pos < 200000  # the references' fp32 angle is far off at 10^6 (info only at small positions)
                tq = tf_form(q0[sel], QS, pos[sel], not full).reshape(-1, QC)
                fq, uq = ulp_info(qo[sel], tq)
                say(tag, f"info vs the references' own roundings (positions < 2·10^5): q {100 * fq:.1f} % differ (max "
                    f"{uq} ulp)")


# ---------------------------------------------------------------------------------------------------- 2–3. core
_ws = {}


def ws_for(M, kvh):  # poisoned: every read must have been written
    key = (M, kvh)
    if key not in _ws:
        _ws[key] = torch.full((m.ws_bytes(M, kvh) // 4,), float("nan"), device=dev)
    return _ws[key]


def ref_core(seqs, q, g, kvf, local, kvh, sel=None):
    """fp64 reference: kvf(slot) → (K, V) float [ctx, kvh, 128]; y [len(sel), qcols] float64 = softmax(q·k/√128)·v · σ(g)"""
    QH = 16 * kvh
    info = []
    for sl, p0, n in seqs:
        info += [(sl, p0 + i) for i in range(n)]
    sel = range(len(info)) if sel is None else sel
    out = []
    for i in sel:
        sl, t = info[i]
        K, V = kvf(sl)
        lo = max(0, t - (WIN - 1)) if local else 0
        qh = q[i].view(QH, 128).double()
        y = torch.empty(QH, 128, dtype=torch.float64, device=dev)
        for h in range(kvh):
            Kg, Vg = K[lo:t + 1, h].double(), V[lo:t + 1, h].double()
            sc = qh[16 * h:16 * h + 16] @ Kg.t() / math.sqrt(128)
            y[16 * h:16 * h + 16] = torch.softmax(sc, -1) @ Vg
        y = y * torch.sigmoid(g[i].view(QH, 128).double())
        out.append(y.reshape(QH * 128))
    return torch.stack(out)


def cmp(tag, y, yr):
    err = (y.double() - yr).abs().max().item() / yr.abs().max().item()
    mean = (y.double() - yr).abs().mean().item() / yr.abs().mean().item()
    check(tag, err < 1.5e-2 and mean < 4e-3 and not torch.isnan(y.float()).any().item(),
          f"max err {err:.2e} (of max |y|), mean {mean:.2e}")


def core_fn(seqs, q, g, full, kvh, fmt, table=E, ring=E, kvw=E, kind=0, est=0):
    """→ a call of the core with the rows and y allocated beforehand (timings: no host copies inside)"""
    pos, slot, seq = rows_of(seqs)
    M = pos.numel()
    y = torch.full((M, 2048 * kvh), float("nan"), dtype=BF, device=dev)
    ws = ws_for(M, kvh) if kind == 0 else E

    def f():
        m.core(pos, slot, seq, est, q, g, full, kvh, fmt, table, PR, ring, kvw, ws, y, kind)
        return y
    return f


def run_core(*args, **kw):
    return core_fn(*args, **kw)()


def patch_bits(name, f):  # f() → y: off == on (on = the default)
    m.patch(name, False)
    y0 = f().clone()
    m.patch(name, True)
    return same_bits(y0, f())


# the prefill-kind core's forms: (name, patches turned off); the default (every prefill patch on) last
PF_FORMS = [("base", ("attn_pf_pvqk",)), ("P2911", ("attn_pf_lean",)), ("P2912", ())]


def rnd(M, kvh, s=2.0):
    return (s * torch.randn(M, 2048 * kvh, device=dev)).to(BF)


def test_core(kvh, fmt):
    CTX = 10240
    fullc = Full(32, CTX, kvh, fmt)
    ring = torch.zeros(32, RING, rb(kvh, fmt), dtype=U8, device=dev)
    for sl in range(32):
        fullc.write(sl, gen_kv(sl, CTX, kvh, fmt)[2])
    kvf = lambda sl: gen_kv(sl, CTX, kvh, fmt)[:2]  # noqa: E731
    F = FN[fmt]

    def sliding_ring(seqs):  # each sequence's ring: the positions up to its last row (as its prep left them)
        for sl, p0, n in seqs:
            ring_fill(ring, sl, gen_kv(sl, CTX, kvh, fmt)[2], p0 + n - RING, p0 + n)

    def kw_of(full):
        return dict(table=fullc.table if full else E, ring=E if full else ring)

    seqs = [(0, 37, 16), (1, 1500, 16), (2, 5003, 16), (3, 10100, 16)]  # 10115: 24 chunks of 7 units (G)
    q, g = rnd(64, kvh), rnd(64, kvh, 1.5)
    sliding_ring(seqs)
    for full in (False, True):
        tag = f"core dec {F} kvh{kvh} {'G' if full else 'S'}"
        kw = kw_of(full)
        y = run_core(seqs, q, g, full, kvh, fmt, **kw)
        cmp(f"{tag} 4×16", y, ref_core(seqs, q, g, kvf, not full, kvh))
        same = all(same_bits(run_core([sq], q[16 * i:16 * i + 16], g[16 * i:16 * i + 16], full, kvh, fmt, **kw),
                             y[16 * i:16 * i + 16]) for i, sq in enumerate(seqs))
        check(f"{tag} bits", same, "each sequence alone (M = 16) == inside 4 × 16 (M = 64)")
        bad = [p for p in ("attn_dec_pre", "attn_kv_addr", "attn_dec_rowin", "attn_dec_turns", "attn_dec_pair")
               if not patch_bits(p, lambda: run_core(seqs, q, g, full, kvh, fmt, **kw))]
        check(f"{tag} patches", not bad, "P2900 / P2902 / P2928 / P2929 / P2930 off == on" if not bad else
              "differ: " + ", ".join(bad))
    seqs1 = [(sl, 300 * sl + 17, 1) for sl in range(32)]
    q1, g1 = rnd(32, kvh), rnd(32, kvh, 1.5)
    sliding_ring(seqs1)
    for full in (False, True):
        tag = f"core dec {F} kvh{kvh} {'G' if full else 'S'}"
        kw = kw_of(full)
        y = run_core(seqs1, q1, g1, full, kvh, fmt, **kw)
        cmp(f"{tag} 32×1", y[:8], ref_core(seqs1, q1, g1, kvf, not full, kvh, range(8)))
        same = all(same_bits(run_core([seqs1[i]], q1[i:i + 1], g1[i:i + 1], full, kvh, fmt, **kw), y[i:i + 1])
                   for i in (0, 5, 31))
        check(f"{tag} bits M=1", same, "a row alone (M = 1) == inside 32 × 1")

    # the serving slots' verify step: 16 slots (TP2) / 8 (TP1) × 16 rows — M 256 / 128 (no PDL past 64 rows)
    nb = 16 // kvh
    seqsb = [(8 + sl, 503 * sl + 2100, 16) for sl in range(nb)]
    qb, gb = rnd(16 * nb, kvh), rnd(16 * nb, kvh, 1.5)
    sliding_ring(seqsb)
    for full in (False, True):
        tag = f"core dec {F} kvh{kvh} {'G' if full else 'S'}"
        kw = kw_of(full)
        y = run_core(seqsb, qb, gb, full, kvh, fmt, **kw)
        sel = [0, 77, 16 * nb - 1]
        cmp(f"{tag} {nb}×16", y[sel], ref_core(seqsb, qb, gb, kvf, not full, kvh, sel))
        same = all(same_bits(run_core([seqsb[i]], qb[16 * i:16 * i + 16], gb[16 * i:16 * i + 16], full, kvh, fmt, **kw),
                             y[16 * i:16 * i + 16]) for i in (0, nb // 2, nb - 1))
        check(f"{tag} bits {nb}×16", same, f"a 16-row sequence alone == inside {nb} × 16 (M = {16 * nb})")

    # P2910 attn_dec_tile: 16 / 5 + 12 / 5 rows a sequence (8 warps two tiles; 8 warps; 5 warps) == the base's 4-warp
    # tiles; every variant forced at every shape (4 / 5 / 8 warps)
    # (1 × 7: 112 rows — group 1 of the turns kernel part-filled; 2036 + 16: the first row tile's keys end before the
    # last chunk, 256-key units — its item there has no tile, an empty partial)
    cases = (("4×16", seqs), ("5+12", [(4, 2000, 5), (5, 9000, 12)]), ("1×5", [(6, 4000, 5)]), ("1×7", [(6, 4000, 7)]),
             ("2036+16", [(7, 2036, 16)]))
    for name, sq in cases:
        M = sum(n for _, _, n in sq)
        qq, gg = rnd(M, kvh), rnd(M, kvh, 1.5)
        sliding_ring(sq)
        for full in (False, True):
            tag = f"core dec {F} kvh{kvh} {'G' if full else 'S'}"
            kw = kw_of(full)
            m.patch("attn_dec_tile", False)
            y0 = run_core(sq, qq, gg, full, kvh, fmt, **kw).clone()
            m.patch("attn_dec_tile", True)
            ys = [run_core(sq, qq, gg, full, kvh, fmt, **kw).clone()]
            for nw in (4, 5, 8):
                m.dec_nw(nw)
                ys.append(run_core(sq, qq, gg, full, kvh, fmt, **kw).clone())
            m.dec_nw(0)
            check(f"{tag} P2910 {name}", all(same_bits(y0, y_) for y_ in ys),
                  "base (4 warps) == the rule == 4 / 5 / 8 warps forced")
            bad = [p for p in ("attn_dec_rowin", "attn_dec_turns", "attn_dec_pair")
                   if not patch_bits(p, lambda: run_core(sq, qq, gg, full, kvh, fmt, **kw))]
            check(f"{tag} P2928/P2929/P2930 {name}", not bad, "off == on" if not bad else "differ: " + ", ".join(bad))

    if a.u2:  # (P2928 / P2929 are decode-kind only)
        return
    # prefill: one 4096 chunk at 3000 vs 2 × 2048; S reads the ring (< p0) + kvw (the chunk's own rows)
    p0, n = 3000, 4096
    qp, gp = rnd(n, kvh), rnd(n, kvh, 1.5)
    sel = list(range(0, n, 97)) + [n - 1]
    rows0 = gen_kv(0, CTX, kvh, fmt)[2]
    for full in (False, True):
        tag = f"core prefill {F} kvh{kvh} {'G' if full else 'S'}"
        if full:
            f = core_fn([(0, p0, n)], qp, gp, True, kvh, fmt, table=fullc.table, kind=1)
            y = f().clone()
            ya = run_core([(0, p0, 2048)], qp[:2048], gp[:2048], True, kvh, fmt, table=fullc.table, kind=1).clone()
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], gp[2048:], True, kvh, fmt, table=fullc.table, kind=1).clone()
        else:
            ring.zero_()
            ring_fill(ring, 0, rows0, p0 - RING, p0)
            ring_init = ring.clone()
            kvw = rows0[p0:p0 + n].contiguous()
            f = core_fn([(0, p0, n)], qp, gp, False, kvh, fmt, ring=ring, kvw=kvw, kind=1)
            y = f().clone()
            ka = kvw[:2048].contiguous()
            ya = run_core([(0, p0, 2048)], qp[:2048], gp[:2048], False, kvh, fmt, ring=ring, kvw=ka, kind=1).clone()
            m.ring_store(*rows_of([(0, p0, 2048)]), kvh, fmt, ring, ka)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], gp[2048:], False, kvh, fmt, ring=ring,
                          kvw=kvw[2048:].contiguous(), kind=1).clone()
            ring.copy_(ring_init)
        cmp(f"{tag} 4096 @{p0}", y[sel], ref_core([(0, p0, n)], qp, gp, kvf, not full, kvh, sel))
        check(f"{tag} bits", same_bits(torch.cat([ya, yb]), y), "4096 chunk == 2 × 2048")
        ys = {}
        for name, offs in PF_FORMS:
            for p in offs:
                m.patch(p, False)
            ys[name] = f().clone()
            for p in offs:
                m.patch(p, True)
        check(f"{tag} patches", all(same_bits(ys["base"], y_) for y_ in ys.values()),
              " == ".join(ys) + " (the default last)")


def test_1m(kvh, fmt):  # decode-kind 1 × 16 rows at 1M − 16 (G): correctness, bits vs patches
    CTX = 1 << 20
    fc = Full(1, CTX, kvh, fmt)
    fc.fill_rand()
    seqs = [(0, CTX - 16, 16)]
    q, g = rnd(16, kvh), rnd(16, kvh, 1.5)
    f = core_fn(seqs, q, g, True, kvh, fmt, table=fc.table)
    y = f().clone()
    K, V = kv_float(fc.rows(0, CTX), kvh, fmt)
    cmp(f"core dec {FN[fmt]} kvh{kvh} G 1M 1×16", y[[0, 15]], ref_core(seqs, q, g, lambda sl: (K, V), False, kvh, [0, 15]))
    bad = [p for p in ("attn_dec_pre", "attn_kv_addr", "attn_dec_tile", "attn_dec_rowin", "attn_dec_turns",
                       "attn_dec_pair") if not patch_bits(p, f)]
    check(f"core dec {FN[fmt]} kvh{kvh} G 1M patches", not bad,
          "P2900 / P2902 / P2910 / P2928 / P2929 / P2930 off == on" if not bad else "differ: " + ", ".join(bad))


# ---------------------------------------------------------------------------------------------------- 4b. the dumps
def relrms(x, r):
    x, r = x.double(), r.double()
    return ((x - r).norm() / r.norm()).item()


def test_ref(fmt):
    from safetensors import safe_open
    d = a.ref if fmt == FP8 else os.path.join(a.ref, "kv-bf16")
    esz, F = (1 if fmt == FP8 else 2), FN[fmt]
    for name in ("short", "doc_long"):
        path = os.path.join(d, name + ".safetensors")
        if not os.path.exists(path):
            check(f"ref {F} {name}", False, f"{path} missing")
            continue
        f = safe_open(path, "pt", device="cpu")
        pos = f.get_tensor("pos_sel").to(dev).long()
        T, P = f.get_tensor("ids").numel(), pos.numel()
        pos32 = pos.int()
        seq = torch.arange(P + 1, dtype=I32, device=dev)
        cs = torch.empty(P, 64, 2, device=dev)
        m.rope(pos32, pos32 * 0, seq, INVF_D, cs, 0)
        for l in (0, 3, 48, 51):
            full = l % 4 == 3
            t = lambda k: f.get_tensor(f"L{l}.{k}").to(dev)  # noqa: E731
            q_lin, k_lin, qr, g, og, K, V = t("q_lin"), t("k_lin"), t("q"), t("g"), t("og"), t("k"), t("v")
            res = []
            for kvh, r in ((2, 0), (1, 0), (1, 1)):
                QC, KC, RBy = 2048 * kvh, 128 * kvh, rb(kvh, fmt)
                qs, ks, hs = slice(QC * r, QC * (r + 1)), slice(KC * r, KC * (r + 1)), slice(kvh * r, kvh * (r + 1))
                slot = pos32 * 0 if full else torch.arange(P, dtype=I32, device=dev)  # S: a ring each (own window)
                # prep: the kept rows (v = the dump's cache rows: bf16 v, or e4m3(v) whose e4m3 is itself)
                vin = V[pos][:, hs].reshape(P, KC).contiguous()
                qo = torch.empty(P, QC, dtype=BF, device=dev)
                fc = Full(1, T + 64, kvh, fmt) if full else None
                ring = None if full else torch.zeros(P, RING, RBy, dtype=U8, device=dev)
                m.prep(pos32, slot, seq, q_lin[:, qs].contiguous(), k_lin[:, ks].contiguous(), vin, full, kvh, fmt,
                       fc.table if full else E, PR, E if full else ring, E if full else cs, qo, E, 0)
                got = fc.read(0, pos) if full else ring[torch.arange(P, device=dev), pos % RING]
                kq = got[:, :KC * esz].contiguous().view(F8 if fmt == FP8 else BF).float()
                e_q = relrms(qo, qr[:, 16 * kvh * r:16 * kvh * (r + 1)].reshape(P, QC).float() * QS)
                e_k = relrms(kq, K[pos][:, hs].reshape(P, KC))
                v_ok = torch.equal(got[:, KC * esz:], store(vin, fmt).view(U8))
                # core: the dump's cache rows at every position, our q, its gate
                rows = torch.cat([store(K[:, hs].reshape(T, KC), fmt).view(U8), store(V[:, hs].reshape(T, KC), fmt).view(U8)], 1)
                if full:
                    fc.write(0, rows)
                else:
                    for i, p_ in enumerate(pos.tolist()):
                        ring_fill(ring, i, rows, p_ + 1 - RING, p_ + 1)
                y = run_core([(int(slot[i]), int(pos[i]), 1) for i in range(P)], qo, g[:, qs].contiguous(), full, kvh, fmt,
                             table=fc.table if full else E, ring=E if full else ring)
                e_y = relrms(y, og[:, qs])
                mx = ((y.double() - og[:, qs].double()).abs().max() / og[:, qs].double().abs().max()).item()
                kb = 3e-2 if fmt == FP8 else 1e-2
                ok = e_q < 1e-2 and e_k < kb and v_ok and e_y < 2e-2 and not torch.isnan(y.float()).any().item()
                res.append((ok, f"kvh{kvh}{'' if kvh == 2 else f' r{r}'}: q {e_q:.1e} · K {e_k:.1e} · V "
                            f"{'==' if v_ok else '≠'} · y {e_y:.1e} (max {mx:.1e})"))
            check(f"ref {F} {name} L{l} {'G' if full else 'S'}", all(o for o, _ in res),
                  f"{P} rows of {T}, rel rms vs the dump — " + " | ".join(t_ for _, t_ in res))


# ---------------------------------------------------------------------------------------------------- 5. ms
def timeit(fn, n=7):
    ts = []
    for _ in range(n):
        m.flush()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def graphed(f):
    """f captured in a CUDA graph (decode steps run as graphs: no host launch cost in the time)"""
    f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    return gr.replay


def dec_layer(fc, ring, ctx, B, n, full, kvh, fmt, ret_y=False):
    """one decode-kind layer (prep + core + fold) at the last n positions below ctx of B slots, as a graph → ms fn"""
    QC, KC = 2048 * kvh, 128 * kvh
    seqs = [(b, ctx - n, n) for b in range(B)]
    pos, slot, seq = rows_of(seqs)
    M = B * n
    buf = (2 * torch.randn(M, 2 * QC + 2 * KC, device=dev)).to(BF)
    cs = torch.empty(M, 64, 2, device=dev)
    y = torch.empty(M, QC, dtype=BF, device=dev)
    ws = ws_for(M, kvh)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    tab, rng = (fc.table, E) if full else (E, ring)
    q, k, v, g = buf[:, :QC], buf[:, QC:QC + KC], buf[:, QC + KC:QC + 2 * KC], buf[:, QC + 2 * KC:]

    def layer():
        m.prep(pos, slot, seq, q, k, v, full, kvh, fmt, tab, PR, rng, E if full else cs, q, E, 0)
        m.core(pos, slot, seq, 0, q, g, full, kvh, fmt, tab, PR, rng, E, ws, y, 0)
    return (graphed(layer), y) if ret_y else graphed(layer)


def test_time(kvh, fmt):
    CTX = 131072 + 64
    nb = 16 // kvh  # the serving slots (TP2 16, TP1 8)
    RBy, F = rb(kvh, fmt), FN[fmt]
    fc = Full(nb, CTX, kvh, fmt)
    fc.fill_rand()
    ring = rand_rows(nb, RING, RBy, fmt=fmt)
    shapes = ((1, 1), (4, 1), (1, 16), (4, 16), (nb, 16)) if fmt == FP8 else ((1, 16), (4, 16), (nb, 16))
    for ctx in (8192, 131072):
        for B, n in shapes:
            vars_ = [("base", False), ("P2910", True)] if n >= 5 else [("rule", True)]
            for name, on in vars_:
                m.patch("attn_dec_tile", on)
                t = {full: timeit(dec_layer(fc, ring, ctx, B, n, full, kvh, fmt)) for full in (True, False)}
                st = 13 * t[True] + 39 * t[False]
                fg = B * ctx * RBy / BW * 1e3
                fs = B * (WIN + n - 1) * RBy / BW * 1e3
                fl = 13 * fg + 39 * fs
                say("ms", f"{F:>4} kvh{kvh} dec ctx {ctx:>6} {B:>2} × {n:<2} (M {B * n:>3}) {name:>5}: G {t[True]:.4f} "
                    f"({t[True] / fg:.2f}× floor) · S {t[False]:.4f} ({t[False] / fs:.2f}×) ms a layer → step attention "
                    f"{st:.3f} ms · floor {fl:.3f} ({st / fl:.2f}×)")
            m.patch("attn_dec_tile", True)
    del fc
    torch.cuda.empty_cache()
    # 1M: one G layer 1 × 16 (the step's G layers dominate at long context)
    C1 = 1 << 20
    fc = Full(1, C1, kvh, fmt)
    fc.fill_rand()
    tg = timeit(dec_layer(fc, ring, C1, 1, 16, True, kvh, fmt))
    fg = C1 * RBy / BW * 1e3
    say("ms", f"{F:>4} kvh{kvh} dec ctx 1M 1 × 16: G {tg:.3f} ms a layer ({tg / fg:.2f}× floor {fg:.3f}) → 13 G layers "
        f"{13 * tg:.1f} ms")
    del fc
    torch.cuda.empty_cache()
    # prefill-kind: one 8192-row chunk @0 and @128K, each form; the step = 13 G + 39 S layers
    n = 8192
    for p0 in (0, 131072):
        fc = Full(1, p0 + n + 64, kvh, fmt)
        fc.fill_rand()
        q, g = rnd(n, kvh), rnd(n, kvh, 1.5)
        kvw = rand_rows(n, RBy, fmt=fmt)
        t = {}
        for name, offs in PF_FORMS:
            for p in offs:
                m.patch(p, False)
            for full in (True, False):
                kw = dict(table=fc.table) if full else dict(ring=ring, kvw=kvw)
                t[(name, full)] = timeit(core_fn([(0, p0, n)], q, g, full, kvh, fmt, kind=1, **kw), 5)
            for p in offs:
                m.patch(p, True)
        keys = {full: sum((p0 + i + 1) if full else min(p0 + i + 1, WIN) for i in range(n)) for full in (True, False)}
        fl = {full: keys[full] * 16 * kvh * 128 * 4 / PEAK * 1e3 for full in (True, False)}
        for name, _ in PF_FORMS:
            st = 13 * t[(name, True)] + 39 * t[(name, False)]
            fs = 13 * fl[True] + 39 * fl[False]
            tf = keys[True] * 16 * kvh * 512 / t[(name, True)] / 1e9
            say("ms", f"{F:>4} kvh{kvh} prefill {n} @{p0:<6} {name:>5}: G {t[(name, True)]:.3f} ({tf:.1f} TFLOPS) · S "
                f"{t[(name, False)]:.3f} ms a layer → step attention {st:.1f} ms · floor {fs:.1f} ({st / fs:.2f}×)")
        del fc
        torch.cuda.empty_cache()


# glim-u2: the G layer's decode-kind arms (P2928 the decode item order, P2929 the decode turns kernel, P2930 two tiles
# a turn). Run 1 (node C 12-19) measured base / P2928 / P2928 + P2929; --u2-pair measures P2928 + P2929 (P2930's before)
# and + P2930 only — the earlier arms are not run again
U2_ARMS = [("base", False, False, False), ("P2928", True, False, False), ("P2928+P2929", True, True, False)]
U2_PAIR = [("P2928+P2929", True, True, False), ("+P2930", True, True, True)]


def test_time_u2(kvh, fmt):
    nb = 16 // kvh  # the serving slots (TP2 16, TP1 8)
    RBy, F = rb(kvh, fmt), FN[fmt]
    ring = rand_rows(1, RING, RBy, fmt=fmt)  # (G layers only: the ring is not read)

    def arms(fc, ctx, B, n):
        fg = B * ctx * RBy / BW * 1e3                       # KV bytes once
        ff = B * n * 16 * kvh * ctx * 128 * 4 / PEAK * 1e3  # QK + P·V at the mma.sync rate
        t = {}
        arms_ = U2_PAIR if a.u2_pair else U2_ARMS
        for name, ro, tu, pr in arms_:
            m.patch("attn_dec_rowin", ro)
            m.patch("attn_dec_turns", tu)
            m.patch("attn_dec_pair", pr)
            t[name] = timeit(dec_layer(fc, ring, ctx, B, n, True, kvh, fmt))
        for p_ in ("attn_dec_rowin", "attn_dec_turns", "attn_dec_pair"):
            m.patch(p_, True)
        fl = max(fg, ff)
        ctxs = "1M" if ctx == 1 << 20 else f"{ctx // 1024}K"
        k0, k1 = arms_[0][0], arms_[-1][0]
        say("ms", f"u2 {F:>4} kvh{kvh} G dec {ctxs:>4} {B:>2} × {n:<2} (M {B * n:>3}): " + " · ".join(
            f"{k} {v:.4f} ({v / fg:.2f}× bytes, {v / fl:.2f}× floor)" for k, v in t.items()) +
            f" ms · floor bytes {fg:.4f} / FLOP {ff:.4f} · {k1} vs {k0} {t[k1] / t[k0]:.3f}×")

    CTX = 131072 + 64
    fc = Full(nb, CTX, kvh, fmt)
    fc.fill_rand()
    for ctx in (8192, 131072):
        for B, n in ((1, 16), (4, 16)) + (((nb, 16),) if ctx > 8192 else ()):
            arms(fc, ctx, B, n)
    del fc
    torch.cuda.empty_cache()
    C1 = 1 << 20
    fc = Full(1, C1, kvh, fmt)
    fc.fill_rand()
    arms(fc, C1, 1, 16)
    del fc
    torch.cuda.empty_cache()


def test_time_ctx(kvh, fmt):
    """run 3: the G layer at 8K … 1M, the base path (P2928 / P2929 / P2930 off) vs the long-context form (on, the rows'
    pmax not given), each shape's two graphs on the same inputs (the same seed): ms, and their y bit for bit"""
    nb = 16 // kvh
    RBy, F = rb(kvh, fmt), FN[fmt]
    ring = rand_rows(1, RING, RBy, fmt=fmt)

    def arms(fc, ctx, B, n):
        fg = B * ctx * RBy / BW * 1e3
        ff = B * n * 16 * kvh * ctx * 128 * 4 / PEAK * 1e3
        fl = max(fg, ff)
        t, ys = {}, {}
        for name, on in (("base", False), ("long", True)):
            for p_ in ("attn_dec_rowin", "attn_dec_turns", "attn_dec_pair"):
                m.patch(p_, on)
            torch.manual_seed(ctx + 7 * B + n)  # (the same q / k / v / gate rows in both graphs)
            f, y = dec_layer(fc, ring, ctx, B, n, True, kvh, fmt, ret_y=True)
            t[name] = timeit(f)
            ys[name] = y.clone()
        ctxs = "1M" if ctx == 1 << 20 else f"{ctx // 1024}K"
        check(f"u2 {F} kvh{kvh} G {ctxs} {B}×{n} bits", same_bits(ys["base"], ys["long"]), "base path == long form (y)")
        say("ms", f"u2c {F:>4} kvh{kvh} G dec {ctxs:>4} {B:>2} × {n:<2} (M {B * n:>3}): base {t['base']:.4f} "
            f"({t['base'] / fl:.2f}× floor) · long {t['long']:.4f} ({t['long'] / fl:.2f}× floor) ms · long/base "
            f"{t['long'] / t['base']:.3f}×")

    fc = Full(nb, 131072 + 64, kvh, fmt)
    fc.fill_rand()
    for ctx in (8192, 16384, 32768, 65536, 131072):
        for B, n in ((1, 16), (4, 16), (nb, 16)):
            arms(fc, ctx, B, n)
    del fc
    torch.cuda.empty_cache()
    fc = Full(1, 1 << 20, kvh, fmt)
    fc.fill_rand()
    arms(fc, 1 << 20, 1, 16)
    del fc
    torch.cuda.empty_cache()


if a.u2_ctx:
    say("attn", f"kAttnDecLongBf16W2 {m.DEC_LONG_BF16_W2}")
    for kvh in KVHS:
        for fmt in FMTS:
            test_time_ctx(kvh, fmt)
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
for fmt in FMTS:
    for kvh in KVHS:
        if not a.u2:
            test_prep(kvh, fmt)
        test_core(kvh, fmt)
    for kvh in (KVHS if a.u2 else [k for k in KVHS if k == 1]):  # (--u2: both worlds at 1M)
        test_1m(kvh, fmt)
    if a.ref and not a.u2:
        test_ref(fmt)
if not a.no_time:
    for kvh in KVHS:
        for fmt in FMTS:
            test_time_u2(kvh, fmt) if a.u2 else test_time(kvh, fmt)
say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
