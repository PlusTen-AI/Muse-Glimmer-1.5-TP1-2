#!/usr/bin/env python3
"""test_attn.py — the attention family (engine/src/kernels/attn on the library kernels/gqa), one GPU run, both worlds
(kvh 1 = TP2's rank: 16 q / 1 KV head; kvh 2 = TP1: 32 / 2) and the [model] kv_dtype forms of the G layers' rows (fp8
— the default —, nvfp4, bf16; the S layers' rows bf16 in every pass: their checks run once, in the bf16 pass — or the
first pass when --fmt names one form):
1. rope table (inv_freq == muse-inference's, built by torch on this node's CPU as muse materializes it — ET
   examples/models/muse-glimmer model/model.py:438-446, 1151-1157; cos / sin vs torch's fp32 cos / sin of the fp32 angle
   pos · inv_freq — cuda.py:809-811) and prep (weightless q / k norms, × 3.87 on q, NEOX RoPE, the KV rows) vs muse's
   rounding points in torch (F.rms_norm → bf16; q: bf16(fl(· 3.87f)) — scale_query, model.py:342-345; RoPE in fp32 →
   bf16; fp8: K, V = e4m3 of the bf16 values, unit scale, saturating — V's bytes exact (edge rows: ±448 saturation,
   −0), K's within 1 % (the qk-norm's last bits); nvfp4: K, V = muse-inference's NVFP4 of the bf16 values — its _quantize_row_store in torch below, K in its
   interleaved block order — V's record bytes exact (edge rows: s = 0 blocks, saturation, −0), K's within 1 % (the
   qk-norm's last bits)), both layer kinds, decode- / prefill-kind, the prefill ring store
2. core vs an fp64 reference (SDPA's scale 128^-½ — 3.87 is in q; y = bf16(bf16(o) · bf16(σ(g))) as the engine rounds —
   the reference's fp64 o · bf16(σ(g))) on the stored rows (G pages, S ring + window 2048): decode-kind 4 × 16,
   32 × 1 and the serving slots' verify (16 × 16 TP2 / 8 × 16 TP1: M 256 / 128), prefill-kind 4096 @3000 (S across the
   window: ring + the chunk's rows)
3. bitwise: a sequence alone == inside 4 × 16 / the slots × 16 (and a row alone == inside 32 × 1); prefill 4096 ==
   2 × 2048 (S: the ring store between); each speed patch off == on (P2900 / P2902 decode; P2910 at 16 / 5 + 12 / 5 rows a
   sequence, its 4 / 5 / 8 warps forced; prefill base == P2911 == P2912 (the library's turns kernel) == P4738 (G
   layers: kernels/attn/pf_g2.cuh)); P2928 (the
   decode item order) and P2929 (the decode turns kernel) off == on at 4 × 16 and at 5 + 12 / 1 × 7 / a row tile with no
   key in the last chunk (2036 + 16) — glim-u2
4. decode-kind 1 × 16 at 1M − 16 (G, both worlds and forms): 2 rows vs fp64, P2900 / P2902 / P2910 / P2928 / P2929 bits
4b. --ref DIR (tools/ref/mg15_ref.py's dumps: <DIR>/<name>.safetensors with --kv fp8, <DIR>/kv-nvfp4/ and <DIR>/kv-bf16/
   with --kv nvfp4 / bf16):
   the detail layers 0 / 3 / 48 / 51 (S, G, S, G) of short and doc_long (4,975 tokens: past the window), each kept
   row its own sequence — our prep on the dump's q_lin / k_lin vs its q (both after the 3.87 scale) and its cache rows (K rel rms, V
   bitwise — NVFP4 G rows: the read-back values, V ≤ 0.1 % differing: the dump's V is already quantized), then our core
   on its cache rows (every position; NVFP4: requantized) with our q and its gate vs its og (gated attention output);
   kvh 2 (TP1, all heads) and kvh 1 (TP2: rank 0's and rank 1's halves). Rel rms bounds: q 1e-2, K 3e-2 (nvfp4: e2m1
   steps where the qk-norm's last bits straddle one) / 1e-2, y 2e-2 — a formula or layout slip is O(1)
5. ms (L2 flushed, CUDA events, median of 7; decode-kind layers prep + core + fold as one CUDA graph) vs the floors (KV
   bytes at 237.6 GB/s; the bf16 mma.sync rate 101 TFLOPS), each world: decode B × n = 1 × 1 / 4 × 1 / 1 × 16 / 4 × 16
   (M 1 / 4 / 16 / 64; bf16: the 16-row ones) and the serving slots × 16 (16 × 16 TP2, 8 × 16 TP1) at 8K and 128K, 1 × 16
   at 1M, P2910 off / on at 16 rows; prefill one 8192-row chunk @0 and @128K (base / P2911 / P2912); the step = 13 G +
   39 S layers — the G layers nvfp4 vs bf16 side by side (the S layers bf16: timed once, reused)
6. --u2 (glim-u2 12-19): only what P2928 / P2929 change — the decode-kind core of 2–3 and 4 (no prep, no prefill, no
   dumps), then the G layer's ms (prep + core + fold graph, L2 flushed) base / P2928 / P2928 + P2929 at 8K 1 × 16 /
   4 × 16, 128K 1 × 16 / 4 × 16 / the slots × 16, 1M 1 × 16 vs the bytes floor and the FLOP floor (both worlds, forms)
7. --pf-g2 (glspeed3-pfa 12-23): only P4738 — the G layers' prefill-kind core vs fp64 (4096 @3000, 8192 @128K), == P2912,
   4096 == 2 × 2048, a row alone, 2 sequences == each alone (both worlds and forms), then 8192 rows @64K / @128K ms
   P2912 vs P4738 (L2 flushed, median of 5)
8. --split (glspeed4 12-23): only P2931 — the G layers' decode-kind chunks of ≥ 16 units as two halves at kvh 1: per
   context (16K: no chunk that long — on == off bitwise; 32K; 128K) and B × n (1 × 1 / 4 / 5 / 8 / 16, 2 × 5, 4 × 4,
   4 × 6, 16 × 6, rows across a half boundary): the rule's y vs fp64 beside P2931 off's (the old chunks) and their
   difference (bf16 ulps); every form bitwise the rule (the cluster form forced on / off; 4 / 5 / 8 warps forced;
   P2929 / P2930 / P2928 off), each sequence alone == inside the batch (the cluster form alone, the in-turn form
   inside), twice the same; kvh 2: on == off (no halves); then the cluster form's resident clusters and the G layer
   (prep + core + fold graph, L2 flushed, the step's pmax given) off vs on at 32K / 64K / 128K — B 1 also the halves in
   turn, B > 1 also the cluster form forced — vs the bytes floor
9. --pf-x (mg15-attnpf 12-28): only P4790 (S layers on pf_g2.cuh), P4791 (the gate rows / out step) and P4792 (q's
   prep in the prompt core) — a whole prompt layer (prep + core) in each form == the form before them (P4738 G, P2912
   S, prep writing q): y and the KV rows (G pages / S kvw) bitwise at 8192 @0, 4096 @3000 (S across the ring) and 2
   sequences (200 @5000 + 401 @9000: a part row tile), both worlds, every G form + S once; then the 8192-row chunk @0
   kvh 1 layer ms (L2 flushed, median of 7) per form and the step's 13 G + 39 S vs the 103 TF floor
  tools/agent.sh s2c --gpu python3 engine/tests/test_attn.py
      (--build: compile only; --no-time; --kvh 1|2: one world; --fmt fp8|nvfp4|bf16: the G layers' form; --u2; --pf-g2;
      --split; --pf-x; --tree)
10. --tree (g54-tree-glim 12-28): only P813's tree rows (AttnRows::wpos) — a tree verify step's rows as model.cc lays them
   out (a sequence's rows in core/tree.h tree_layout's pre-order, the attention's sequences its chains padded with
   empty ones to M, each row at its depth's position and written at its index position, est = the step's rows a slot)
   against each chain's path verified alone as a plain chain through the default path: y bitwise (4 / 8 warps forced:
   core_k and the decode turns kernel; P2931's halves at kvh 1 from 23,040), the chain's kvw rows == the path chain's
   cache rows, prep's cache rows at the index positions == its kvw rows, attn_kv_move's commit of a kept path (also one
   whose moves overlap) == those rows at p0 + j — at 300 / 3000 (S across the window) / 9210 (the G layers' chains
   straddle a tpc step) / 30000 (G chunks of 20 units) / 30074 (P2931's second half inside the tail tiles), both
   worlds, every G form + S once; P2993 attn_dec_tree off and on (mg15-ta 12-29); then (unless --no-time) the tree
   layer's ms (prep + core + fold graph, L2 flushed) off / on (S also on with 8 warps) at 8K and 128K, c1 (one
   14-row tree) and c4 (4 × a 7-row tree), the default kv_dtype, vs the KV floor and the step's 13 G + 39 S
11. --own (mg15-binv 01-01): only P2994 attn_dec_own — the G layers' decode-kind rows of a verify that straddles a
   dec_tpc step (every 1,536 positions from 6,144), cut there as model.cc cuts them (parts, each part's key source its
   chain's first row: AttnRows::src, wpos = the positions, kvw), against each row decoded alone (a 1-row step at its
   position, its ancestors in the cache): y bitwise — a 16-row chain at 6,140 / 9,210 / 23,035 (P2931's halves from
   23,040 at kvh 1) and test_tree's tree 1 at 9,212 (the spine and a side chain across 9,216), P2993 off / on × 4 / 8 warps; the base
   (no cut) beside it (its rows below the step: not the 1-row rows — the bug); AttnRows::src = each sequence's own
   first row == src absent, bitwise (decode 4 × 16, a tree, a prompt-kind S call): the library's old path"""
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
ap.add_argument("--fmt", default="", choices=["", "fp8", "nvfp4", "bf16"], help="one kv_dtype only; default all three")
ap.add_argument("--ref", default="", help="the reference dumps' folder (4b; fp8 KV there, nvfp4 / bf16 KV in its "
                "kv-nvfp4/ / kv-bf16/)")
ap.add_argument("--u2", action="store_true", help="glim-u2: the decode-kind core checks and the P2928 / P2929 ms only")
ap.add_argument("--u2-pair", action="store_true", help="with --u2: the ms arms P2928 + P2929 and + P2930 only")
ap.add_argument("--pf-g2", action="store_true", help="glspeed3-pfa (P4738): only the G layers' prefill-kind core — "
                "its checks (fp64 @3000 and @128K, 4096 == 2 × 2048, a row alone, 2 sequences, P2912 == P4738) and the "
                "8192-row ms @64K / @128K (P2912 vs P4738)")
ap.add_argument("--u2-ctx", action="store_true", help="glim-u2 run 3: only the G layer's base path vs the long-context "
                "form (P2928 / P2929 / P2930) at 8K … 1M — ms and their outputs' bits (no core checks)")
ap.add_argument("--pf-x", action="store_true", help="mg15-attnpf (P4790 / P4791 / P4792): only a whole prompt layer "
                "(prep + core) per form == the form before them (y and KV rows, both worlds and forms), then the 8192-row "
                "chunk @0 kvh 1 ms")
ap.add_argument("--split", action="store_true", help="glspeed4 (P2931): only the G layers' decode-kind halves — fp64 "
                "vs P2931 off, every form bitwise, alone == inside, kvh 2 on == off; then the G layer's ms off vs on")
ap.add_argument("--own", action="store_true", help="mg15-binv (P2994): only the G layers' straddling verify rows, cut "
                "at the dec_tpc step, vs each row decoded alone; src = own first rows == src absent")
ap.add_argument("--own-tree", action="store_true", help="with --own: the tree case only")
ap.add_argument("--own-at", default="6140,9210,23035", help="with --own: the straddling chains' first positions")
ap.add_argument("--own-n", type=int, default=16, help="with --own: the straddling chains' rows (P3390: 32)")
ap.add_argument("--own-tree-at", default="9212", help="with --own: the tree case's first positions (4 below a dec_tpc "
                "step: 6,144 + 1,536k)")
ap.add_argument("--tree", action="store_true", help="g54-tree-glim (P813): only the tree verify rows (AttnRows::wpos) "
                "vs each chain verified alone, bitwise; attn_kv_move")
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
SC = 1 / math.sqrt(128)  # the softmax scale (muse: SDPA's default 1 / √head_dim, model.py:409 — 3.87 is in q)
QS = 43.7840518911 / math.sqrt(128)  # muse's q_scale (model.py:407): 3.87f in fp32
KVHS = (a.kvh,) if a.kvh else (1, 2)
NV4, FP8, BF16 = 3, 1, 0  # a layer's row form (attn.h AttnKvFmt): the G layers' = kv_dtype; the S layers' bf16
FMTS = {"fp8": (FP8,), "nvfp4": (NV4,), "bf16": (BF16,)}.get(a.fmt, (FP8, NV4, BF16))
FN = {FP8: "fp8", NV4: "nvfp4", BF16: "bf16"}
S_FMT = BF16 if BF16 in FMTS else FMTS[0]  # the pass that also checks the S layers (bf16 rows in every pass)
fails = []


def lf(full, fmt):  # the layer's row form: G the pass's kv_dtype, S bf16
    return fmt if full else BF16


def kinds(fmt):  # the layer kinds a pass checks (full = G): S once, in S_FMT's pass
    return (False, True) if fmt == S_FMT else (True,)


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


def rb(kvh, fmt):  # KV row bytes: bf16 / e4m3 K[kvh][128] ‖ V[kvh][128], or the NVFP4 record (2·kvh · (64 codes + 8
    return 144 * kvh if fmt == NV4 else 256 * kvh if fmt == FP8 else 512 * kvh  # scales))


def store(x):  # float / bf16 values → bf16 rows, contiguous
    return x.to(BF).contiguous()


def f8(x):  # bf16 / float values → e4m3 (RNE of the bf16 value, unit scale, saturating at ±448: the engine's fp8x4)
    return x.to(BF).float().clamp(-448.0, 448.0).to(F8).contiguous()


# ---- muse-inference's NVFP4 KV in torch (ExecuTorch backends/cuda/triton/kernels/nvfp4_kv.py @3c0b0e2a:
# _quantize_row_store, _e2m1_code, _load_kv_tile_bf16; nvfp4_quantized_gemm.py _nvfp4_block_scale at gs 1): per head
# 8 blocks of 16 — s = e4m3_rn(min(max(fl(amax · fp32(1/6)), 0), 448)), r = s > 0 ? fl(1 / s) : 0,
# code = e2m1_rn(fl(x · r)) (sign from the sign bit), +0 where s = 0; value = e2m1 · e4m3 (exact). K: muse's order —
# its dim 2i = our dim i, 2i + 1 = our 64 + i (it interleaves the k rows at conversion) — so its block b is our dims
# 8b … 8b + 7 and 64 + 8b …; V: dims 16b … 16b + 15. The record (the library's kFmtNvfp4, attn.h): K codes [kvh][64] ‖
# V codes [kvh][64] ‖ scales [kvh][K 8 ‖ V 8]; code byte b = our dims 2b (low nibble), 2b + 1
SIX32 = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=dev)  # fp32(1/6) = muse's _SIXTH
KP = torch.arange(128, device=dev).view(2, 64).t().reshape(128)   # muse's K dim j = our dim KP[j]
E2M1V = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)
BLK_K = (torch.arange(128, device=dev) % 64) // 8  # our dim → its block (K)
BLK_V = torch.arange(128, device=dev) // 16        # (V)


def e2m1_code(v):  # muse's _e2m1_code: RNE to the e2m1 grid, ±6 saturating, the sign from the sign bit (−0 → 8)
    a = v.abs()
    c = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int() +
         (a >= 3.5).int() + (a > 5.0).int())
    return c | (((v.contiguous().view(torch.int32) >> 31) & 1) << 3)


def e2m1_val(c):  # code → value (code 8: −0)
    m = E2M1V[c & 7]
    return torch.where((c & 8) != 0, -m, m)


def nv4_quant(x, k):
    """x [..., 128] bf16 values in our dim order; k: a K head (muse's block order) → codes [..., 128] int32 (our order),
    scale bytes [..., 8] U8, read-back values [..., 128] float (our order)"""
    xf = x.float()
    xm = xf[..., KP] if k else xf
    b = xm.unflatten(-1, (8, 16))
    s8 = (b.abs().amax(-1) * SIX32).clamp(min=0).clamp(max=448).to(F8)
    sf = s8.float()
    r = torch.where(sf > 0, 1.0 / torch.where(sf > 0, sf, torch.ones_like(sf)), torch.zeros_like(sf))
    cm = e2m1_code(torch.where(sf[..., None] > 0, b * r[..., None], torch.zeros_like(b))).flatten(-2)
    dm = e2m1_val(cm) * sf.repeat_interleave(16, -1)
    if not k:
        return cm, s8.view(U8), dm
    c, d = torch.empty_like(cm), torch.empty_like(dm)
    c[..., KP], d[..., KP] = cm, dm
    return c, s8.view(U8), d


def nv4_rows(K, V):  # K, V [n, kvh, 128] bf16 values → (record rows [n, 144·kvh] U8, read-back K, V float)
    n, kvh = K.shape[:2]
    ck, sk, dk = nv4_quant(K, True)
    cv, sv, dv = nv4_quant(V, False)
    pk = lambda c: (c[..., 0::2] | (c[..., 1::2] << 4)).to(U8).reshape(n, kvh * 64)  # noqa: E731
    rows = torch.cat([pk(ck), pk(cv), torch.cat([sk, sv], -1).reshape(n, kvh * 16)], 1)
    return rows, dk, dv


def nv4_float(rows, kvh):  # record rows [n, 144·kvh] → K, V float [n, kvh, 128] (exact read-back, our order)
    n = rows.shape[0]
    cb = rows[:, :128 * kvh].int().reshape(n, 2, kvh, 64)
    c = torch.stack([cb & 15, cb >> 4], -1).reshape(n, 2, kvh, 128)
    s = rows[:, 128 * kvh:].contiguous().view(F8).float().reshape(n, kvh, 2, 8)
    return e2m1_val(c[:, 0]) * s[:, :, 0][..., BLK_K], e2m1_val(c[:, 1]) * s[:, :, 1][..., BLK_V]


_kv = {}


def gen_kv(slot, n, kvh, fmt):
    """one slot's K/V rows for positions 0 … n−1: (K, V float [n, kvh, 128] of the stored values; rows [n, rb] U8)"""
    key = (slot, n, kvh, fmt)
    if key not in _kv:
        g = torch.Generator(device=dev).manual_seed(1000 + 10 * slot + kvh)
        K = torch.randn(n, kvh, 128, device=dev, generator=g) * (0.7 + 0.6 * torch.rand(n, kvh, 1, device=dev, generator=g))
        V = torch.randn(n, kvh, 128, device=dev, generator=g)
        if fmt == NV4:
            rows, Kf, Vf = nv4_rows(K.to(BF), V.to(BF))
            _kv[key] = (Kf, Vf, rows)
        elif fmt == FP8:
            Kq, Vq = f8(K), f8(V)
            rows = torch.cat([Kq.reshape(n, kvh * 128).view(U8), Vq.reshape(n, kvh * 128).view(U8)], 1)
            _kv[key] = (Kq.float(), Vq.float(), rows)
        else:
            Kq, Vq = store(K), store(V)
            rows = torch.cat([Kq.reshape(n, kvh * 128).view(U8), Vq.reshape(n, kvh * 128).view(U8)], 1)
            _kv[key] = (Kq.float(), Vq.float(), rows)
    return _kv[key]


def rand_rows(*shape, fmt):  # random finite rows as bytes: NVFP4 records (any codes, scales < 2), e4m3 (|x| < 2) or bf16
    if fmt == FP8:  # exponent field ≤ 7, either sign (no NaN)
        b = torch.randint(0, 64, shape, dtype=U8, device=dev)
        return b | (torch.randint(0, 2, shape, dtype=U8, device=dev) << 7)
    if fmt == NV4:
        kvh = shape[-1] // 144
        codes = torch.randint(0, 256, (*shape[:-1], 128 * kvh), dtype=U8, device=dev)
        sc = torch.randint(0, 64, (*shape[:-1], 16 * kvh), dtype=U8, device=dev)  # e4m3 0 … 1.875 (no sign, no NaN)
        return torch.cat([codes, sc], -1)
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
    if fmt == NV4:
        return nv4_float(rows, kvh)
    n = rows.shape[0]
    b = rows.contiguous().view(F8 if fmt == FP8 else BF).float().view(n, 2, kvh, 128)
    return b[:, 0], b[:, 1]


def same_bits(a_, b_):
    return torch.equal(a_.contiguous().view(torch.int16), b_.contiguous().view(torch.int16))


def cmp_bits(tag, got, ref, pair=None):  # got / ref: bytes or values of bf16
    # pair (S rows, after RoPE): the rotation's inputs' |a| + |b| per value — a flip of the qk-norm's last bit (sum order:
    # warp vs torch's rms_norm) carried through × 3.87 and the rotation is up to two bf16 ulps of its inputs, many ulps
    # of an output that cancels (a·c ≈ b·s), so those values are judged against the inputs' size (two roundings: 0.016)
    gv, rv = got.contiguous().view(BF).float(), ref.contiguous().view(BF).float()
    bad = gv != rv
    den, bar = rv.abs().clamp(min=1e-3), 0.008
    if pair is not None:
        den, bar = torch.maximum(den, pair.reshape(den.shape)), 0.016
    rel = ((gv - rv).abs() / den).max().item()
    check(tag, bad.float().mean().item() < 2e-3 and rel <= bar,
          f"{bad.sum().item()} / {bad.numel()} values differ, max rel {rel:.3f}" + (" (of the rotation's inputs)" if pair is not None else ""))


def nv4_parts(rows, kvh):  # a record's K bytes (codes ‖ scales) and V bytes
    n = rows.shape[0]
    sc = rows[:, 128 * kvh:].reshape(n, kvh, 2, 8)
    return (torch.cat([rows[:, :64 * kvh], sc[:, :, 0].reshape(n, -1)], 1),
            torch.cat([rows[:, 64 * kvh:128 * kvh], sc[:, :, 1].reshape(n, -1)], 1))


def ulp_info(got, ref):  # bf16 ulps between two bf16 tensors: (share differing, max ulps)
    gi, ri = got.contiguous().view(torch.int16).int(), ref.contiguous().view(torch.int16).int()
    gi = torch.where(gi < 0, -(gi & 0x7FFF), gi)  # sign-magnitude → ordered
    ri = torch.where(ri < 0, -(ri & 0x7FFF), ri)
    d = (gi - ri).abs()
    return (d > 0).float().mean().item(), d.max().item()


# ---------------------------------------------------------------------------------------------------- 1. rope + prep
INVF_T = (1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))).to(dev)  # muse (CPU, fp32)
INVF_D = m.inv_freq()
torch.cuda.synchronize()
nd = (INVF_D != INVF_T).sum().item()
check("inv_freq", nd == 0, f"the engine's host-built table == muse's torch-on-CPU table ({nd} of 64 differ)")


def ref_cs(pos):  # muse's rotary rows: torch's fp32 cos / sin of the fp32 angle pos · inv_freq (on the GPU)
    fr = pos.float()[:, None] * INVF_T[None]
    return fr.cos(), fr.sin()


def rope_neox(xf, c, s):  # NEOX RoPE on fp32 x [M, H, 128] in fp32 (no rounding), cos / sin fp32 [M, 64]
    c, s = c[:, None], s[:, None]
    x1, x2 = xf[..., :64], xf[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def test_prep(kvh, fmt):
    QH, QC, KC = 16 * kvh, 2048 * kvh, 128 * kvh
    seqs = [(0, 0, 5), (1, 700, 3), (2, 123456, 1), (3, 1000000, 2)]
    pos, slot, seq = rows_of(seqs)
    M = pos.numel()
    cs = torch.empty(M, 64, 2, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    c, s = ref_cs(pos.long())
    if fmt == FMTS[0]:
        nc = int((cs[..., 0] != c).sum() + (cs[..., 1] != s).sum())
        d = max((cs[..., 0] - c).abs().max().item(), (cs[..., 1] - s).abs().max().item())
        check(f"rope kvh{kvh}", d <= 2.4e-7, f"cos / sin vs torch's fp32 cos / sin of the fp32 angle: {nc} of "
              f"{2 * c.numel()} differ, max |Δ| {d:.2e} (cosf / sinf vs torch's kernel: ≤ 2 fp32 ulps of 1)")
    fc = Full(4, 1000064, kvh, fmt)
    ring = torch.zeros(4, RING, rb(kvh, BF16), dtype=U8, device=dev)
    W = 2 * QC + 2 * KC
    for full in kinds(fmt):
        lfm = lf(full, fmt)
        for kind in (0, 1):
            buf = (2 * torch.randn(M, W, device=dev)).to(BF)
            # V edge blocks (head 0): a block below the smallest scale (s = 0: +0 codes, negatives too), one past 2688
            # (s 448, codes saturating at 6), −0 and small negatives beside large values (code 8)
            v_ = buf[:, QC + KC:QC + 2 * KC]
            v_[0, 0:16] = torch.tensor([1e-4, -1e-4] * 8, device=dev).to(BF)
            v_[1, 16:32] = torch.tensor([3000.0, -3000.0, 2700.0, -1.0] * 4, device=dev).to(BF)
            v_[2, 32:48] = torch.tensor([-0.0, 2.0, -0.01, 0.0] * 4, device=dev).to(BF)
            buf0 = buf.clone()
            kvw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
            q, k, v = buf[:, :QC], buf[:, QC:QC + KC], buf[:, QC + KC:QC + 2 * KC]
            qo = q if kind == 0 else torch.empty(M, QC, dtype=BF, device=dev)  # in place / apart
            m.prep(pos, slot, seq, q, k, v, full, kvh, lfm, fc.table if full else E, PR, E if full else ring,
                   E if full else cs, qo, kvw, kind)
            if kind == 1 and not full:
                m.ring_store(pos, slot, seq, kvh, BF16, ring, kvw)
            torch.cuda.synchronize()
            q0 = buf0[:, :QC].view(M, QH, 128)
            k0 = buf0[:, QC:QC + KC].view(M, kvh, 128)
            v0 = buf0[:, QC + KC:QC + 2 * KC]
            rq = Fn.rms_norm(q0.float(), (128,), None, 1e-5).to(BF)  # the qk-norm's bf16 rows
            rq = (rq.float() * QS).to(BF)                             # scale_query: bf16(fl(· 3.87f))
            rk = Fn.rms_norm(k0.float(), (128,), None, 1e-5).to(BF)
            cc, ss = cs[..., 0], cs[..., 1]  # (the engine's table: the rotation's rounding checked here, the table above)
            pq = pk = None
            if not full:
                pab = lambda x: torch.cat([x[..., :64].abs() + x[..., 64:].abs()] * 2, -1)  # noqa: E731
                pq, pk = pab(rq.float()), pab(rk.float())
                rq, rk = rope_neox(rq.float(), cc, ss).to(BF), rope_neox(rk.float(), cc, ss).to(BF)
            tag = f"prep {FN[lfm]} kvh{kvh} {'G' if full else 'S'} {'prefill' if kind else 'dec'}"
            if full:
                got = fc.read(slot.long(), pos.long())
            elif kind == 0:
                got = ring[slot.long(), pos.long() % RING]
            else:
                got = kvw
                check(tag + " ring", torch.equal(ring[slot.long(), pos.long() % RING], kvw),
                      "ring_store: ring rows == kvw rows (every row within its window)")
            if lfm == FP8:  # e4m3 of the reference k / the bf16 v (unit scale, saturating)
                gk8, rk8 = got[:, :KC].contiguous(), f8(rk.reshape(M, KC)).view(U8)
                nd = (gk8 != rk8).float().mean().item()
                dk = (gk8.view(F8).float() - rk8.view(F8).float()).abs() / rk8.view(F8).float().abs().clamp(min=1e-2)
                check(tag + " K", nd < 1e-2 and dk.max().item() <= 0.13, f"e4m3 K bytes vs e4m3 of the reference k: "
                      f"{nd:.2e} differ, max rel {dk.max().item():.3f} (the qk-norm's last bits: one e4m3 step)")
                check(tag + " V", torch.equal(got[:, KC:], f8(v0).view(U8)), "e4m3 V bytes == e4m3(bf16 v) (unit "
                      "scale; edge blocks: ±448 saturation, −0, below the smallest subnormal)")
            elif lfm == NV4:  # muse's quantizer (torch, above) on the reference k / the bf16 v
                ref, _, _ = nv4_rows(rk.reshape(M, kvh, 128), v0.reshape(M, kvh, 128))
                (gk_, gv_), (rk_, rv_) = nv4_parts(got, kvh), nv4_parts(ref, kvh)
                nd = (gk_ != rk_).float().mean().item()
                check(tag + " K", nd < 1e-2, f"NVFP4 K bytes (codes, scales) vs muse's quantizer of the reference k: "
                      f"{nd:.2e} differ (the qk-norm's last bits)")
                check(tag + " V", torch.equal(gv_, rv_), "NVFP4 V bytes == muse's quantizer of the bf16 v (edge "
                      "blocks: s = 0, saturation, −0)")
            else:
                cmp_bits(tag + " K", got[:, :KC * 2], store(rk.reshape(M, KC)).view(U8), pk)
                check(tag + " V", torch.equal(got[:, KC * 2:], store(v0).view(U8)), "V rows == bf16 v")
            cmp_bits(tag + " q", qo, rq.reshape(M, QC), pq)


# ---------------------------------------------------------------------------------------------------- 2–3. core
_ws = {}


def ws_for(M, kvh):  # poisoned: every read must have been written
    key = (M, kvh)
    if key not in _ws:
        _ws[key] = torch.full((m.ws_bytes(M, kvh) // 4,), float("nan"), device=dev)
    return _ws[key]


def ref_core(seqs, q, g, kvf, local, kvh, sel=None):
    """fp64 reference: kvf(slot) → (K, V) float [ctx, kvh, 128]; y [len(sel), qcols] float64 = softmax(q·k · SC)·v ·
    bf16(σ(g))"""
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
            sc = qh[16 * h:16 * h + 16] @ Kg.t() * SC
            y[16 * h:16 * h + 16] = torch.softmax(sc, -1) @ Vg
        y = y * torch.sigmoid(g[i].view(QH, 128)).double()  # (muse: torch.sigmoid on the bf16 gate → bf16)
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

    def f():  # (fmt: the pass's kv_dtype — the layer's form lf(full, fmt): S bf16)
        m.core(pos, slot, seq, est, q, g, full, kvh, lf(full, fmt), table, PR, ring, kvw, ws, y, kind)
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
PF_FORMS = [("base", ("attn_pf_pvqk",), ()), ("P2911", ("attn_pf_lean", "attn_pf_g2"), ()),
            ("P2912", ("attn_pf_g2",), ()), ("P4738", (), ())]


def pf_form(offs, ons, on):  # turn a form's patches off / on (on = False: back to the defaults)
    for p in offs:
        m.patch(p, not on)
    for p in ons:
        m.patch(p, on)


def rnd(M, kvh, s=2.0):
    return (s * torch.randn(M, 2048 * kvh, device=dev)).to(BF)


def test_core(kvh, fmt):
    CTX = 10240
    fullc = Full(32, CTX, kvh, fmt)
    ring = torch.zeros(32, RING, rb(kvh, BF16), dtype=U8, device=dev)
    for sl in range(32):
        fullc.write(sl, gen_kv(sl, CTX, kvh, fmt)[2])

    def kvf_of(full):  # the stored values a layer kind reads (G: the pass's form, S: bf16)
        return lambda sl: gen_kv(sl, CTX, kvh, lf(full, fmt))[:2]

    def tg(full):
        return f"{FN[lf(full, fmt)]} kvh{kvh} {'G' if full else 'S'}"

    def sliding_ring(seqs):  # each sequence's ring: the positions up to its last row (as its prep left them)
        for sl, p0, n in seqs:
            ring_fill(ring, sl, gen_kv(sl, CTX, kvh, BF16)[2], p0 + n - RING, p0 + n)

    def kw_of(full):
        return dict(table=fullc.table if full else E, ring=E if full else ring)

    seqs = [(0, 37, 16), (1, 1500, 16), (2, 5003, 16), (3, 10100, 16)]  # 10115: 24 chunks of 7 units (G)
    q, g = rnd(64, kvh), rnd(64, kvh, 1.5)
    sliding_ring(seqs)
    for full in kinds(fmt):
        tag = f"core dec {tg(full)}"
        kw = kw_of(full)
        y = run_core(seqs, q, g, full, kvh, fmt, **kw)
        cmp(f"{tag} 4×16", y, ref_core(seqs, q, g, kvf_of(full), not full, kvh))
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
    for full in kinds(fmt):
        tag = f"core dec {tg(full)}"
        kw = kw_of(full)
        y = run_core(seqs1, q1, g1, full, kvh, fmt, **kw)
        cmp(f"{tag} 32×1", y[:8], ref_core(seqs1, q1, g1, kvf_of(full), not full, kvh, range(8)))
        same = all(same_bits(run_core([seqs1[i]], q1[i:i + 1], g1[i:i + 1], full, kvh, fmt, **kw), y[i:i + 1])
                   for i in (0, 5, 31))
        check(f"{tag} bits M=1", same, "a row alone (M = 1) == inside 32 × 1")

    # the serving slots' verify step: 16 slots (TP2) / 8 (TP1) × 16 rows — M 256 / 128 (no PDL past 64 rows)
    nb = 16 // kvh
    seqsb = [(8 + sl, 503 * sl + 2100, 16) for sl in range(nb)]
    qb, gb = rnd(16 * nb, kvh), rnd(16 * nb, kvh, 1.5)
    sliding_ring(seqsb)
    for full in kinds(fmt):
        tag = f"core dec {tg(full)}"
        kw = kw_of(full)
        y = run_core(seqsb, qb, gb, full, kvh, fmt, **kw)
        sel = [0, 77, 16 * nb - 1]
        cmp(f"{tag} {nb}×16", y[sel], ref_core(seqsb, qb, gb, kvf_of(full), not full, kvh, sel))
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
        for full in kinds(fmt):
            tag = f"core dec {tg(full)}"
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
    rows0 = gen_kv(0, CTX, kvh, BF16)[2]  # (S: the ring and kvw rows)
    for full in kinds(fmt):
        tag = f"core prefill {tg(full)}"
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
            m.ring_store(*rows_of([(0, p0, 2048)]), kvh, BF16, ring, ka)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], gp[2048:], False, kvh, fmt, ring=ring,
                          kvw=kvw[2048:].contiguous(), kind=1).clone()
            ring.copy_(ring_init)
        cmp(f"{tag} 4096 @{p0}", y[sel], ref_core([(0, p0, n)], qp, gp, kvf_of(full), not full, kvh, sel))
        check(f"{tag} bits", same_bits(torch.cat([ya, yb]), y), "4096 chunk == 2 × 2048")
        ys = {}
        for name, offs, ons in PF_FORMS:
            pf_form(offs, ons, True)
            ys[name] = f().clone()
            pf_form(offs, ons, False)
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
    d = a.ref if fmt == FP8 else os.path.join(a.ref, "kv-" + FN[fmt])
    F = FN[fmt]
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
            if not full and fmt != S_FMT:  # (S layers: bf16 rows in both dumps — checked in one pass)
                continue
            lfm = lf(full, fmt)
            t = lambda k: f.get_tensor(f"L{l}.{k}").to(dev)  # noqa: E731
            q_lin, k_lin, qr, g, og, K, V = t("q_lin"), t("k_lin"), t("q"), t("g"), t("og"), t("k"), t("v")
            res = []
            for kvh, r in ((2, 0), (1, 0), (1, 1)):
                QC, KC, RBy = 2048 * kvh, 128 * kvh, rb(kvh, lfm)
                qs, ks, hs = slice(QC * r, QC * (r + 1)), slice(KC * r, KC * (r + 1)), slice(kvh * r, kvh * (r + 1))
                slot = pos32 * 0 if full else torch.arange(P, dtype=I32, device=dev)  # S: a ring each (own window)
                # prep: the kept rows (v = the dump's cache rows: bf16 v, or NVFP4's read-back values — requantized
                # to themselves but for blocks below the subnormal scales: ≤ 0.1 % of V's values may differ)
                vin = V[pos][:, hs].reshape(P, KC).contiguous()
                qo = torch.empty(P, QC, dtype=BF, device=dev)
                fc = Full(1, T + 64, kvh, lfm) if full else None
                ring = None if full else torch.zeros(P, RING, RBy, dtype=U8, device=dev)
                m.prep(pos32, slot, seq, q_lin[:, qs].contiguous(), k_lin[:, ks].contiguous(), vin, full, kvh, lfm,
                       fc.table if full else E, PR, E if full else ring, E if full else cs, qo, E, 0)
                got = fc.read(0, pos) if full else ring[torch.arange(P, device=dev), pos % RING]
                e_q = relrms(qo, qr[:, 16 * kvh * r:16 * kvh * (r + 1)].reshape(P, QC).float())
                if lfm == FP8:  # (the dump's rows: e4m3 values, their e4m3 themselves)
                    kq = got[:, :KC].contiguous().view(F8).float()
                    e_k = relrms(kq, K[pos][:, hs].reshape(P, KC))
                    v_ok = torch.equal(got[:, KC:], f8(vin).view(U8))
                    rows = torch.cat([f8(K[:, hs].reshape(T, KC)).view(U8), f8(V[:, hs].reshape(T, KC)).view(U8)], 1)
                elif lfm == NV4:
                    kq, vq = nv4_float(got, kvh)
                    e_k = relrms(kq.reshape(P, KC), K[pos][:, hs].reshape(P, KC))
                    v_ok = (vq.reshape(P, KC) != vin.float()).float().mean().item() <= 1e-3
                    # core: the dump's cache rows (its read-back values, requantized) at every position
                    rows = nv4_rows(K[:, hs], V[:, hs])[0]
                else:
                    kq = got[:, :KC * 2].contiguous().view(BF).float()
                    e_k = relrms(kq, K[pos][:, hs].reshape(P, KC))
                    v_ok = torch.equal(got[:, KC * 2:], store(vin).view(U8))
                    # core: the dump's cache rows at every position, our q, its gate
                    rows = torch.cat([store(K[:, hs].reshape(T, KC)).view(U8), store(V[:, hs].reshape(T, KC)).view(U8)], 1)
                if full:
                    fc.write(0, rows)
                else:
                    for i, p_ in enumerate(pos.tolist()):
                        ring_fill(ring, i, rows, p_ + 1 - RING, p_ + 1)
                y = run_core([(int(slot[i]), int(pos[i]), 1) for i in range(P)], qo, g[:, qs].contiguous(), full, kvh, fmt,
                             table=fc.table if full else E, ring=E if full else ring)
                e_y = relrms(y, og[:, qs])
                mx = ((y.double() - og[:, qs].double()).abs().max() / og[:, qs].double().abs().max()).item()
                kb = 3e-2 if lfm != BF16 else 1e-2
                ok = e_q < 1e-2 and e_k < kb and v_ok and e_y < 2e-2 and not torch.isnan(y.float()).any().item()
                res.append((ok, f"kvh{kvh}{'' if kvh == 2 else f' r{r}'}: q {e_q:.1e} · K {e_k:.1e} · V "
                            f"{'==' if v_ok else '≠'} · y {e_y:.1e} (max {mx:.1e})"))
            check(f"ref {FN[lfm]} {name} L{l} {'G' if full else 'S'}", all(o for o, _ in res),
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

    lfm = lf(full, fmt)  # (the layer's form: S bf16)

    def layer():
        m.prep(pos, slot, seq, q, k, v, full, kvh, lfm, tab, PR, rng, E if full else cs, q, E, 0)
        m.core(pos, slot, seq, 0, q, g, full, kvh, lfm, tab, PR, rng, E, ws, y, 0)
    return (graphed(layer), y) if ret_y else graphed(layer)


_ts = {}  # the S layers' ms (bf16 rows whatever the pass's kv_dtype): timed in the first pass, reused


def s_time(key, f, n=7):
    if key not in _ts:
        _ts[key] = timeit(f(), n)
    return _ts[key]


def test_time(kvh, fmt):
    CTX = 131072 + 64
    nb = 16 // kvh  # the serving slots (TP2 16, TP1 8)
    RBy, RS, F = rb(kvh, fmt), rb(kvh, BF16), FN[fmt]  # G / S row bytes
    fc = Full(nb, CTX, kvh, fmt)
    fc.fill_rand()
    ring = rand_rows(nb, RING, RS, fmt=BF16)
    shapes = ((1, 1), (4, 1), (1, 16), (4, 16), (nb, 16)) if fmt != BF16 else ((1, 16), (4, 16), (nb, 16))
    for ctx in (8192, 131072):
        for B, n in shapes:
            vars_ = [("base", False), ("P2910", True)] if n >= 5 else [("rule", True)]
            for name, on in vars_:
                m.patch("attn_dec_tile", on)
                t = {True: timeit(dec_layer(fc, ring, ctx, B, n, True, kvh, fmt)),
                     False: s_time((kvh, "dec", ctx, B, n, name),
                                   lambda: dec_layer(None, ring, ctx, B, n, False, kvh, fmt))}  # noqa: B023
                st = 13 * t[True] + 39 * t[False]
                fg = B * ctx * RBy / BW * 1e3
                fs = B * (WIN + n - 1) * RS / BW * 1e3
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
        kvw = rand_rows(n, RS, fmt=BF16)
        t = {}
        for name, offs, ons in PF_FORMS:
            pf_form(offs, ons, True)
            t[(name, True)] = timeit(core_fn([(0, p0, n)], q, g, True, kvh, fmt, kind=1, table=fc.table), 5)
            t[(name, False)] = s_time((kvh, "pf", p0, name), lambda: core_fn([(0, p0, n)], q, g, False, kvh, fmt, kind=1,
                                                                              ring=ring, kvw=kvw), 5)  # noqa: B023
            pf_form(offs, ons, False)
        keys = {full: sum((p0 + i + 1) if full else min(p0 + i + 1, WIN) for i in range(n)) for full in (True, False)}
        fl = {full: keys[full] * 16 * kvh * 128 * 4 / PEAK * 1e3 for full in (True, False)}
        for name, _, _ in PF_FORMS:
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
    ring = rand_rows(1, RING, rb(kvh, BF16), fmt=BF16)  # (G layers only: the ring is not read)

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
    ring = rand_rows(1, RING, rb(kvh, BF16), fmt=BF16)  # (G layers only: the ring is not read)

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


# ---------------------------------------------------------------------------------------------------- 7. --pf-g2
# runs 1–3 (B 12-23, plus/results/runs/2026-12-23-glspeed/pfa/run*.log) also timed fragments 1 / 2 / 3 steps ahead,
# fragments before the turn barrier, a table NVFP4 conversion, half items in the tail wave (all slower or within noise:
# dropped) and the probes (no softmax −5 %, no load / conversion −6 %, MMA + ldsm only 1.135× the floor at 2.097 GHz,
# the turn's MMAs twice: the same time a MMA) — not again
TF_PEAK = 103e12  # bf16 mma.sync f32-acc, GB10 measured (floor-is-hw-peak)


def g2_run(f, on=True):  # P4738 on (the default) or off (P2912) → y; P4738 left on
    m.patch("attn_pf_g2", on)
    y = f().clone()
    m.patch("attn_pf_g2", True)
    return y


def test_pf_g2(kvh, fmt):
    F = FN[fmt]
    CTX = 10240
    fullc = Full(1, CTX, kvh, fmt)
    rows = gen_kv(0, CTX, kvh, fmt)[2]
    fullc.write(0, rows)
    kvf = lambda sl: gen_kv(0, CTX, kvh, fmt)[:2]  # noqa: E731
    tag = f"pf-g2 {F} kvh{kvh}"
    # 1. 4096 @3000: fp64, == P2912, 2 × 2048, a row alone, 2 sequences
    p0, n = 3000, 4096
    qp, gp = rnd(n, kvh), rnd(n, kvh, 1.5)
    sel = list(range(0, n, 97)) + [n - 1]
    f = core_fn([(0, p0, n)], qp, gp, True, kvh, fmt, table=fullc.table, kind=1)
    y_old = g2_run(f, False)
    y = g2_run(f)
    cmp(f"{tag} 4096 @{p0} fp64", y[sel], ref_core([(0, p0, n)], qp, gp, kvf, False, kvh, sel))
    cmp(f"{tag} 4096 @{p0} fp64 (P2912)", y_old[sel], ref_core([(0, p0, n)], qp, gp, kvf, False, kvh, sel))
    check(f"{tag} == P2912", same_bits(y_old, y), f"P2912 == P4738 (4096 @{p0})")
    fa = core_fn([(0, p0, 2048)], qp[:2048], gp[:2048], True, kvh, fmt, table=fullc.table, kind=1)
    fb = core_fn([(0, p0 + 2048, 2048)], qp[2048:], gp[2048:], True, kvh, fmt, table=fullc.table, kind=1)
    check(f"{tag} bits split", same_bits(torch.cat([g2_run(fa), g2_run(fb)]), y), "4096 chunk == 2 × 2048")
    alone = []
    for i in (0, 1, 777, 2048, n - 1):
        fr = core_fn([(0, p0 + i, 1)], qp[i:i + 1], gp[i:i + 1], True, kvh, fmt, table=fullc.table, kind=1)
        alone.append(same_bits(g2_run(fr), y[i:i + 1]))
    check(f"{tag} bits alone", all(alone), "a row alone (rows 0 / 1 / 777 / 2048 / 4095) == inside the chunk")
    # two sequences in one step == each alone
    q2, g2 = rnd(600, kvh), rnd(600, kvh, 1.5)
    fullc2 = Full(2, CTX, kvh, fmt)
    fullc2.write(0, rows)
    fullc2.write(1, gen_kv(1, CTX, kvh, fmt)[2])
    seqs = [(0, 5000, 200), (1, 9000, 400)]
    yb = g2_run(core_fn(seqs, q2, g2, True, kvh, fmt, table=fullc2.table, kind=1))
    ys = [g2_run(core_fn([seqs[0]], q2[:200], g2[:200], True, kvh, fmt, table=fullc2.table, kind=1)),
          g2_run(core_fn([seqs[1]], q2[200:], g2[200:], True, kvh, fmt, table=fullc2.table, kind=1))]
    check(f"{tag} bits batch", same_bits(torch.cat(ys), yb), "2 sequences in one step == each alone")
    del fullc, fullc2
    # 2. 8192 @128K (random rows): fp64 on 12 rows, == P2912
    p0, n = 131072, 8192
    fc = Full(1, p0 + n + 64, kvh, fmt)
    fc.fill_rand()
    q, g = rnd(n, kvh), rnd(n, kvh, 1.5)
    f = core_fn([(0, p0, n)], q, g, True, kvh, fmt, table=fc.table, kind=1)
    y_old = g2_run(f, False)
    y = g2_run(f)
    sel = [0, 1, 63, 64, 1000, 4095, 4096, 5555, 8000, 8190, 8191, 3]
    allk = kv_float(fc.rows(0, p0 + n), kvh, fmt)
    yr = ref_core([(0, p0, n)], q, g, lambda sl: allk, False, kvh, sel)
    cmp(f"{tag} 8192 @128K fp64", y[sel], yr)
    cmp(f"{tag} 8192 @128K fp64 (P2912)", y_old[sel], yr)
    d = (y.float() - y_old.float()).abs()
    check(f"{tag} 8192 @128K == P2912", same_bits(y_old, y),
          f"max |P4738 − P2912| {d.max().item():.3g}, differing {(d > 0).float().mean().item():.2e}")
    del fc, allk
    torch.cuda.empty_cache()


def time_pf_g2(kvh, fmt):
    F = FN[fmt]
    n = 8192
    ctxs = (65536, 131072) if fmt != BF16 else (131072,)
    for p0 in ctxs:
        fc = Full(1, p0 + n + 64, kvh, fmt)
        fc.fill_rand()
        q, g = rnd(n, kvh), rnd(n, kvh, 1.5)
        f = core_fn([(0, p0, n)], q, g, True, kvh, fmt, kind=1, table=fc.table)
        keys = sum(p0 + i + 1 for i in range(n))
        fl = keys * 16 * kvh * 128 * 4 / TF_PEAK * 1e3
        for name in ("P2912", "P4738"):
            m.patch("attn_pf_g2", name == "P4738")
            t = timeit(f, 5)
            m.patch("attn_pf_g2", True)
            say("ms", f"{F:>5} kvh{kvh} pf-g2 {n} @{p0:<6} {name}: G core {t:8.3f} ms ({keys * 16 * kvh * 512 / t / 1e9:.1f} "
                f"TFLOPS, {t / fl:.3f}× the 103 TF floor {fl:.1f})")
        del fc
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- 9. --pf-x
# the forms: (name, patches off of P4790 / P4791 / P4792); "before" = P4738 G, P2912 S, prep writing q
PFX = ("attn_pf_g2s", "attn_pf_gate", "attn_pf_qn")
PFX_FORMS = [("before", PFX), ("P4790", ("attn_pf_gate", "attn_pf_qn")), ("P4790+P4791", ("attn_pf_qn",)),
             ("P4790+P4792", ("attn_pf_gate",)), ("all", ())]


def pfx_set(offs):
    for p_ in PFX:
        m.patch(p_, p_ not in offs)


def pfx_layer(seqs, buf, full, kvh, fmt, fc, ring, kvw, cs):
    """one prompt layer: prep (on buf's q, in place) + core → fn → y"""
    QC, KC = 2048 * kvh, 128 * kvh
    pos, slot, seq = rows_of(seqs)
    y = torch.full((pos.numel(), QC), float("nan"), dtype=BF, device=dev)
    q, k, v, g = buf[:, :QC], buf[:, QC:QC + KC], buf[:, QC + KC:QC + 2 * KC], buf[:, QC + 2 * KC:]
    lfm = lf(full, fmt)
    tab, rng, kw, c_ = (fc.table, E, E, E) if full else (E, ring, kvw, cs)

    def f():
        m.prep(pos, slot, seq, q, k, v, full, kvh, lfm, tab, PR, rng, c_, q, kw, 1)
        m.core_cs(c_)
        m.core(pos, slot, seq, 0, q, g, full, kvh, lfm, tab, PR, rng, kw, E, y, 1)
        m.core_cs(E)
        return y
    return f


def test_pf_x(kvh, fmt):
    F = FN[fmt]
    QC, KC, CTX = 2048 * kvh, 128 * kvh, 10240
    cases = [("8192 @0", [(0, 0, 8192)]), ("4096 @3000", [(0, 3000, 4096)]), ("2 seqs", [(0, 5000, 200), (1, 9000, 401)])]
    for full in kinds(fmt):
        fc = Full(2, CTX, kvh, fmt) if full else None
        if full:
            fc.fill_rand()
        pool0 = fc.pool.clone() if full else None
        ring = rand_rows(2, RING, rb(kvh, BF16), fmt=BF16)
        for name, seqs in cases:
            pos, slot, seq = rows_of(seqs)
            M = pos.numel()
            cs = torch.empty(M, 64, 2, device=dev)
            m.rope(pos, slot, seq, INVF_D, cs, 1)
            raw = (2 * torch.randn(M, 2 * QC + 2 * KC, device=dev)).to(BF)
            outs = []
            for fname, offs in PFX_FORMS:
                pfx_set(offs)
                if full:
                    fc.pool.copy_(pool0)
                kvw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
                y = pfx_layer(seqs, raw.clone(), full, kvh, fmt, fc, ring, kvw, cs)().clone()
                outs.append((fname, y, fc.pool.clone() if full else kvw))
            pfx_set(())
            y0, k0 = outs[0][1], outs[0][2]
            ok = all(same_bits(y_, y0) and torch.equal(k_, k0) for _, y_, k_ in outs[1:])
            check(f"pf-x {F if full else 'S'} kvh{kvh} {name}", ok and not torch.isnan(y0.float()).any().item(),
                  "y and the KV rows: " + " == ".join(n_ for n_, _, _ in outs))
        del fc, pool0
        torch.cuda.empty_cache()


def time_pf_x(kvh, fmt):
    F = FN[fmt]
    QC, KC, n = 2048 * kvh, 128 * kvh, 8192
    seqs = [(0, 0, n)]
    pos, slot, seq = rows_of(seqs)
    cs = torch.empty(n, 64, 2, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 1)
    fc = Full(1, n + 64, kvh, fmt)
    fc.fill_rand()
    ring = rand_rows(1, RING, rb(kvh, BF16), fmt=BF16)
    kvw = torch.zeros(n, rb(kvh, BF16), dtype=U8, device=dev)
    buf = (2 * torch.randn(n, 2 * QC + 2 * KC, device=dev)).to(BF)
    keys = {full: sum(i + 1 if full else min(i + 1, WIN) for i in range(n)) for full in (True, False)}
    fl = {full: keys[full] * 16 * kvh * 128 * 4 / TF_PEAK * 1e3 for full in (True, False)}
    t = {}
    for full in (True, False):
        for fname, offs in PFX_FORMS:
            if full and fname == "P4790":  # (P4790 is the S layers' only: the G layer's arm is "before")
                continue
            pfx_set(offs)
            t[(full, fname)] = timeit(pfx_layer(seqs, buf, full, kvh, fmt, fc, ring, kvw, cs), 7)
            pfx_set(())
            tag = f"{F} G" if full else "S"
            say("ms", f"{tag:>6} kvh{kvh} pf-x 8192 @0 {fname:>11}: layer (prep + core) {t[(full, fname)]:.4f} ms "
                f"({t[(full, fname)] / fl[full]:.3f}× the core's 103 TF floor {fl[full]:.4f})")
    t[(True, "P4790")] = t[(True, "before")]
    fs = 13 * fl[True] + 39 * fl[False]
    for fname, _ in PFX_FORMS:
        st = 13 * t[(True, fname)] + 39 * t[(False, fname)]
        say("ms", f"{F:>5} kvh{kvh} pf-x 8192 @0 {fname:>11}: step 13 G + 39 S layers {st:.1f} ms · floor {fs:.1f} "
            f"({st / fs:.3f}×)")
    del fc
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- 8. --split
# the forms of a decode-kind G step at kvh 1 with P2931 on: (name, cluster override, warps override, patches off)
SPLIT_FORMS = [("cluster", 1, 0, ()), ("cluster NS1", 1, 0, ("attn_dec_pair",)), ("in turn 4w", -1, 4, ()),
               ("in turn 5w", -1, 5, ()), ("in turn turns", -1, 8, ()),
               ("in turn turns NS1", -1, 8, ("attn_dec_pair",)), ("in turn 8w core", -1, 8, ("attn_dec_turns",)),
               ("rowin off", 0, 0, ("attn_dec_rowin",))]


def split_form(f, cl, nw, offs):
    m.dec_cl(cl)
    m.dec_nw(nw)
    for p_ in offs:
        m.patch(p_, False)
    y = f().clone()
    for p_ in offs:
        m.patch(p_, True)
    m.dec_cl(0)
    m.dec_nw(0)
    return y


def half_cross(ctx, n, tmin=16):  # a p0 below ctx whose n rows straddle a half boundary of their last chunk (None: no
    def tpc_of(pend):              # chunk of ≥ tmin units there)
        return max(4, -(-(pend // 64 + 1) // 24))
    for tpc in range(tpc_of(ctx - 1), tmin - 1, -1):
        for c in range((ctx - 1) // 64 // tpc, -1, -1):
            t1 = (c * tpc + tpc // 2) * 64  # the second half's first key
            p0 = t1 - n // 2
            pend = p0 + n - 1
            if pend < ctx and tpc_of(pend) == tpc and (pend // 64) // tpc == c:
                return p0
    return None


def test_split(kvh, fmt):
    F = FN[fmt]
    tag = f"split {F} kvh{kvh}"
    nb = 16
    fc = Full(nb, 131072 + 64, kvh, fmt)
    fc.fill_rand()
    kvc = {}

    def kvf(sl):  # the stored rows' values of a slot (the reference's), cached per (slot, ctx)
        if sl not in kvc:
            kvc.clear()
            kvc[sl] = kv_float(fc.rows(sl, CTXN), kvh, fmt)
        return kvc[sl]
    if kvh == 2:  # TP1: no halves — P2931 on == off
        bad = []
        for ctx in (16384, 131072):
            for B, n in ((1, 8), (4, 6)):
                seqs = [(b, ctx - n - 3 * b, n) for b in range(B)]
                torch.manual_seed(ctx + B * 7 + n)
                q, g = rnd(B * n, kvh), rnd(B * n, kvh, 1.5)
                f = core_fn(seqs, q, g, True, kvh, fmt, table=fc.table)
                if not patch_bits("attn_dec_split", f):
                    bad.append(f"{ctx // 1024}K {B}×{n}")
        check(f"{tag} on == off", not bad, "16K / 128K 1 × 8, 4 × 6: TP1 has no halves" if not bad else "differ: " +
              ", ".join(bad))
        return
    global CTXN
    for ctx in (16384, 32768, 131072):
        CTXN = ctx
        kvc.clear()
        cases = [(f"{B}×{n}", [(b, ctx - n - 3 * b, n) for b in range(B)]) for B, n in
                 ((1, 1), (1, 4), (1, 5), (1, 8), (1, 16), (2, 5), (4, 4), (4, 6), (16, 6))]
        for n_, sl_ in ((8, 5), (16, 6)):
            p_ = half_cross(ctx, n_)
            if p_ is not None:
                cases.append((f"1×{n_} across", [(sl_, p_, n_)]))
        ctxs = f"{ctx // 1024}K"
        halves = ctx - 1 >= 23040  # (a sequence's chunks of ≥ 16 units from its last position 23,040)
        worse = []
        for name, seqs in cases:
            M = sum(n for _, _, n in seqs)
            torch.manual_seed(ctx + 11 * M + len(seqs))
            q, g = rnd(M, kvh), rnd(M, kvh, 1.5)
            f = core_fn(seqs, q, g, True, kvh, fmt, table=fc.table)
            y = f().clone()
            m.patch("attn_dec_split", False)
            y_old = f().clone()
            m.patch("attn_dec_split", True)
            sel = sorted({0, M // 2, M - 1})
            info = [(sl, p0 + i) for sl, p0, n in seqs for i in range(n)]
            yr = torch.cat([ref_core([(info[i][0], info[i][1], 1)], q[i:i + 1], g[i:i + 1], kvf, False, kvh)
                            for i in sel])
            e_new = (y[sel].double() - yr).abs()
            e_old = (y_old[sel].double() - yr).abs()
            den = yr.abs().max().item()
            share, mu = ulp_info(y, y_old)
            cmp(f"{tag} {ctxs} {name} vs fp64", y[sel], yr)
            say(tag, f"{ctxs} {name}: max err new {e_new.max().item() / den:.3e} · old {e_old.max().item() / den:.3e}; "
                f"mean new {e_new.mean().item() / yr.abs().mean().item():.3e} · old "
                f"{e_old.mean().item() / yr.abs().mean().item():.3e}; new vs old: {share:.2e} of values differ, max "
                f"{mu} bf16 ulps")
            if e_new.mean().item() > 1.25 * e_old.mean().item() + 1e-6 * den:
                worse.append(name)
            if not halves and not same_bits(y, y_old):
                worse.append(f"{name} (no halves here: on ≠ off)")
            bad = [fn for fn, cl, nw, offs in SPLIT_FORMS if not same_bits(split_form(f, cl, nw, offs), y)]
            if not same_bits(f(), y):
                bad.append("twice")
            if len(seqs) > 1:
                for i, sq in enumerate(seqs):
                    r0 = sum(n for _, _, n in seqs[:i])
                    ya = run_core([sq], q[r0:r0 + sq[2]].contiguous(), g[r0:r0 + sq[2]].contiguous(), True, kvh, fmt,
                                  table=fc.table)
                    if not same_bits(ya, y[r0:r0 + sq[2]]):
                        bad.append(f"seq {i} alone")
            check(f"{tag} {ctxs} {name} bits", not bad, "every form == the rule, alone == inside, twice the same"
                  if not bad else "differ: " + ", ".join(bad))
        check(f"{tag} {ctxs} error", not worse, "mean error vs fp64 ≤ 1.25 × P2931 off's at every shape" if not worse
              else "worse: " + ", ".join(worse))
    del fc
    torch.cuda.empty_cache()


CTXN = 0


# ---------------------------------------------------------------------------------------------------- 10. --tree
def t32(v):
    return torch.tensor(v, dtype=I32, device=dev)


def test_tree(kvh, fmt):
    QC, KC = 2048 * kvh, 128 * kvh
    W = 2 * QC + 2 * KC
    # tree 1 (slot 0, 14 rows, pre-order): spine 0 … 6; 7 B under 6 (the first chain goes on), 8 B1 under 7, 9 E under 7
    # (a chain under the first chain's row 7), 10 A under 2, 11 A1 under 10, 12 C under the root, 13 C1 under 12 — and
    # slot 1 beside it, a plain chain of 5 rows; it commits the path 0, 1, 2, 10, 11. Tree 2 (slot 0 alone, 6 rows):
    # spine 0, 1; 2 under 1; 3 under the root, 4 under 3, 5 under 4 — its path 0, 3, 4, 5 commits with the moves
    # 3 → 1, 4 → 2, 5 → 3 (move 1 reads position 3, move 3 writes it)
    trees = [([-1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 2, 10, 0, 12], [0, 1, 2, 10, 11], 5),
             ([-1, 0, 1, 0, 3, 4], [0, 3, 4, 5], 0)]
    # (9210: tree 1's chains straddle the G layers' tpc step at 9216 — two groups; 30074 at kvh 1: P2931's second half
    # starts inside the tree's tail tiles)
    for p0 in (300, 3000, 9210, 30000, 30074):
        CTX, p0b = p0 + 64, p0 + 17
        for full in kinds(fmt):
            lfm = lf(full, fmt)
            RBy = rb(kvh, lfm)
            tag = f"tree {FN[lfm]} kvh{kvh} {'G' if full else 'S'} @{p0}"
            fc = Full(2, CTX + 17, kvh, lfm) if full else None
            ring = None if full else torch.zeros(2, RING, rb(kvh, BF16), dtype=U8, device=dev)
            for sl, q0 in ((0, p0), (1, p0b)):  # the committed rows (S: the window's, as earlier steps left the ring)
                rows = gen_kv(sl, CTX + 17, kvh, lfm)[2]
                if full:
                    fc.write(sl, rows[:q0])
                else:
                    ring_fill(ring, sl, rows, q0 - RING, q0)
            tab, rg = (fc.table, E) if full else (E, ring)

            def cache_rows(sl, pos):
                pos = torch.as_tensor(pos, device=dev)
                return fc.read(sl, pos) if full else ring[sl, pos % RING]

            def split(b):
                return b[:, :QC], b[:, QC:QC + KC], b[:, QC + KC:QC + 2 * KC], b[:, QC + 2 * KC:]

            def chain(sl, buf, q0):  # the default path: one plain chain at q0 → y, its cache rows
                n = buf.shape[0]
                pos, slot, seq = rows_of([(sl, q0, n)])
                cs = torch.empty(n, 64, 2, device=dev)
                m.rope(pos, slot, seq, INVF_D, cs, 0)
                b = buf.clone()
                q, k, v, g = split(b)
                m.pmax(q0 + n - 1)  # (the engine's: the step's largest position)
                m.prep(pos, slot, seq, q, k, v, full, kvh, lfm, tab, PR, rg, E if full else cs, q, E, 0)
                y = torch.full((n, QC), float("nan"), dtype=BF, device=dev)
                m.core(pos, slot, seq, 0, q, g, full, kvh, lfm, tab, PR, rg, E, ws_for(n, kvh), y, 0)
                torch.cuda.synchronize()
                return y, cache_rows(sl, list(range(q0, q0 + n)))

            for par, path, nb in trees:
                n0 = len(par)
                dep = []
                for r, pr in enumerate(par):
                    dep.append(0 if pr < 0 else dep[pr] + 1)
                M, ns = n0 + nb, 2 if nb else 1
                gen = torch.Generator(device=dev).manual_seed(77 + 1000 * n0 + p0 + kvh)
                buf = (2 * torch.randn(M, W, device=dev, generator=gen)).to(BF)
                pos = [p0 + d for d in dep] + [p0b + j for j in range(nb)]
                wp = [p0 + i for i in range(n0)] + [p0b + j for j in range(nb)]
                slot = [0] * n0 + [1] * nb
                starts = [r for r in range(n0) if par[r] != r - 1] + ([n0] if nb else [])
                seq = starts + [M] * (M + 1 - len(starts))  # (padded with empty chains to M, as model.cc)
                pos_t, slot_t, seq_t, wp_t = t32(pos), t32(slot), t32(seq), t32(wp)
                cs = torch.empty(M, 64, 2, device=dev)
                m.rope(pos_t, slot_t, seq_t, INVF_D, cs, 0)
                kvw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
                ys = {}
                for tr, nw in ((False, 4), (False, 8), (True, 4), (True, 8)):  # (P2993 off / on)
                    m.patch("attn_dec_tree", tr)
                    b = buf.clone()
                    q, k, v, g = split(b)
                    m.pmax(max(pos))
                    m.wpos(wp_t)
                    m.prep(pos_t, slot_t, seq_t, q, k, v, full, kvh, lfm, tab, PR, rg, E if full else cs, q, kvw, 0)
                    m.dec_nw(nw)
                    y = torch.full((M, QC), float("nan"), dtype=BF, device=dev)
                    m.core(pos_t, slot_t, seq_t, -(-M // ns), q, g, full, kvh, lfm, tab, PR, rg, kvw, ws_for(M, kvh), y, 0)
                    m.dec_nw(0)
                    m.wpos(E)
                    torch.cuda.synchronize()
                    ys[(tr, nw)] = y
                m.patch("attn_dec_tree", True)
                tt = f"{tag} {n0}+{nb} rows"
                kvw = kvw.view(-1)[:M * RBy].view(M, RBy)  # (prep's and the core's rows: the layer form's bytes apart)
                ck = torch.cat([cache_rows(0, wp[:n0])] + ([cache_rows(1, wp[n0:])] if nb else []))
                check(tt + " prep", torch.equal(ck, kvw), "the cache rows at the rows' index positions == "
                      "their kvw rows")
                mv = [x for j, r in enumerate(path) if r != j for x in (0, p0 + r, p0 + j)]
                m.kv_move([fc.table] if full else [], PR, [] if full else [ring], kvh, lfm, t32(mv))
                got = cache_rows(0, [p0 + j for j in range(len(path))])
                check(tt + " commit", torch.equal(got, kvw[path]), f"path {path}: {len(mv) // 3} moves, positions "
                      f"p0 … p0 + {len(path) - 1} hold the path's rows")
                bounds = starts + [M]
                bad, ndone = [], 0
                for ci in range(len(starts)):
                    a0, e0 = bounds[ci], bounds[ci + 1]
                    if a0 >= n0:  # slot 1's plain chain
                        yr, cr = chain(1, buf[n0:], p0b)
                        lo = 0
                    else:  # the path to the chain's last row, as one chain
                        anc, r = [], e0 - 1
                        while r >= 0:
                            anc.append(r)
                            r = par[r]
                        anc.reverse()
                        yr, cr = chain(0, buf[anc], p0)
                        lo = dep[a0]
                    n = e0 - a0
                    okb = torch.equal(kvw[a0:e0], cr[lo:lo + n])
                    oky = all(same_bits(ys[nw][a0:e0], yr[lo:lo + n]) for nw in ys)
                    if not (okb and oky):
                        bad.append(f"rows {a0}–{e0 - 1}{'' if oky else ' y'}{'' if okb else ' K/V'}")
                    ndone += 1
                check(tt + " == chains", not bad, f"{ndone} chains: each chain's y (P2993 off / on × 4 / 8 warps) and "
                      f"K / V == its path verified alone" + (": " + ", ".join(bad) if bad else ""))
            m.pmax(-1)
            del fc, ring
            torch.cuda.empty_cache()


def tpc_g(p):  # attn.h attn_dec_tpc (gqa core.cuh dec_tpc, non-local)
    return max(4, (p // 64 + 1 + 23) // 24)


def own_parts(pos, starts, M):
    """model.cc's P2994 cut: each chain (starts) cut where tpc_g of its rows' positions steps → (seq, src) int32, padded
    to M as model.cc pads them"""
    bounds = starts + [M]
    seq, src = [], []
    for c in range(len(starts)):
        a0, e0 = bounds[c], bounds[c + 1]
        seq.append(a0), src.append(a0)
        for r in range(a0 + 1, e0):
            if tpc_g(pos[r]) != tpc_g(pos[r - 1]):
                seq.append(r), src.append(a0)
    cut = len(seq) > len(starts)
    seq += [M] * (M + 1 - len(seq))
    src += [0] * (M + 1 - len(src))
    return t32(seq), t32(src), cut


def test_own(kvh, fmt):
    QC, KC = 2048 * kvh, 128 * kvh
    W = 2 * QC + 2 * KC
    lfm = fmt
    RBy = rb(kvh, lfm)

    def split(b):
        return b[:, :QC], b[:, QC:QC + KC], b[:, QC + KC:QC + 2 * KC], b[:, QC + 2 * KC:]

    def step(fc, pos, slot, seq, wp, src, est, buf, nw=0, tree=True):
        """one decode-kind G layer call (prep + core) → y; wp / src None: absent"""
        M = len(pos)
        pos_t, slot_t = t32(pos), t32(slot)
        b = buf.clone()
        q, k, v, g = split(b)
        kvw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
        m.patch("attn_dec_tree", tree)
        m.pmax(max(pos))
        m.wpos(t32(wp) if wp is not None else E)
        m.src(src if src is not None else E)
        m.prep(pos_t, slot_t, seq, q, k, v, True, kvh, lfm, fc.table, PR, E, E, q, kvw if wp is not None else E, 0)
        m.dec_nw(nw)
        y = torch.full((M, QC), float("nan"), dtype=BF, device=dev)
        m.core(pos_t, slot_t, seq, est, q, g, True, kvh, lfm, fc.table, PR, E, kvw if wp is not None else E,
               ws_for(M, kvh), y, 0)
        m.dec_nw(0), m.wpos(E), m.src(E), m.patch("attn_dec_tree", True), m.pmax(-1)
        torch.cuda.synchronize()
        return y

    def alone(fc, buf_row, p):  # the 1-row decode step at p (its ancestors in the cache)
        return step(fc, [p], [0], t32([0, 1]), None, None, 0, buf_row)

    for p0 in () if a.own_tree else [int(x) for x in a.own_at.split(",") if x]:
        n = a.own_n
        fc = Full(1, p0 + n + 64, kvh, lfm)
        fc.write(0, gen_kv(0, p0 + n, kvh, lfm)[2][:p0])
        gen = torch.Generator(device=dev).manual_seed(5 + p0 + kvh)
        buf = (2 * torch.randn(n, W, device=dev, generator=gen)).to(BF)
        pos = list(range(p0, p0 + n))
        tag = f"own {FN[lfm]} kvh{kvh} G @{p0} 1×{n}"
        seq_o, src_o, cut = own_parts(pos, [0], n)
        ys = {(tr, nw): step(fc, pos, [0] * n, seq_o, pos, src_o, n, buf, nw, tr)
              for tr in (False, True) for nw in (4, 8)}
        y_base = step(fc, pos, [0] * n, t32([0, n]), None, None, 0, buf)  # (writes the rows into the cache too)
        y1 = torch.cat([alone(fc, buf[j:j + 1], p0 + j) for j in range(n)])
        bad = [j for j in range(n) if not all(same_bits(y[j:j + 1], y1[j:j + 1]) for y in ys.values())]
        base_bad = [j for j in range(n) if not same_bits(y_base[j:j + 1], y1[j:j + 1])]
        check(tag, cut and not bad, f"cut at {[r for r in seq_o.tolist()[1:] if r < n]} (tpc {tpc_g(p0)} → "
              f"{tpc_g(p0 + n - 1)}): every row == its 1-row decode step (P2993 off / on × 4 / 8 warps)"
              + (f" — rows {bad} differ" if bad else "") + f" · base (no cut): rows {base_bad} differ")
        del fc

    # tree 1 of test_tree at 9212 (the spine and the side chain 10–11, depths 3–4, cross 9216: that chain's part after
    # the cut keeps its first row as the key source): each row == its path's row decoded alone (the path in the cache
    # at p0 + depth)
    for p0 in [int(x) for x in a.own_tree_at.split(",") if x]:
        own_tree_at(p0, kvh, lfm, W, step, alone)
    if a.own_tree:
        return
    own_src4(kvh, lfm, W, step)


def own_tree_at(p0, kvh, lfm, W, step, alone):
    par = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 2, 10, 0, 12]
    n0 = len(par)
    dep = []
    for r, pr in enumerate(par):
        dep.append(0 if pr < 0 else dep[pr] + 1)
    fc = Full(1, p0 + 64, kvh, lfm)
    fc.write(0, gen_kv(0, p0 + 16, kvh, lfm)[2][:p0])
    gen = torch.Generator(device=dev).manual_seed(77 + p0 + kvh)
    buf = (2 * torch.randn(n0, W, device=dev, generator=gen)).to(BF)
    pos = [p0 + d for d in dep]
    wp = [p0 + i for i in range(n0)]
    starts = [r for r in range(n0) if r == 0 or par[r] != r - 1]  # (row 0 starts the first chain)
    seq_o, src_o, cut = own_parts(pos, starts, n0)
    seq_t = t32(starts + [n0] * (n0 + 1 - len(starts)))
    ys = {(tr, nw): step(fc, pos, [0] * n0, seq_o, wp, src_o, n0, buf, nw, tr) for tr in (False, True) for nw in (4, 8)}
    y_id = step(fc, pos, [0] * n0, seq_t, wp, t32(starts + [0] * (n0 + 1 - len(starts))), n0, buf)
    y_no = step(fc, pos, [0] * n0, seq_t, wp, None, n0, buf)
    check(f"own {FN[lfm]} kvh{kvh} G tree src @{p0}", same_bits(y_id, y_no), f"tree 1 @{p0} uncut: src = each chain's own "
          "first row == src absent, bitwise")
    bad = []
    for r in range(n0):
        anc, x = [], r
        while x >= 0:
            anc.append(x)
            x = par[x]
        anc.reverse()
        for j, x in enumerate(anc[:-1]):  # the path's rows into the cache at p0 + j
            alone(fc, buf[x:x + 1], p0 + j)
        y1 = alone(fc, buf[r:r + 1], p0 + dep[r])
        if not all(same_bits(y[r:r + 1], y1) for y in ys.values()):
            bad.append(r)
    check(f"own {FN[lfm]} kvh{kvh} G tree @{p0}", cut and not bad, f"{n0} rows, chains {starts} cut to "
          f"{[x for x in seq_o.tolist() if x < n0]}: every row == its path's row decoded alone (P2993 off / on × 4 / 8 "
          f"warps)" + (f" — rows {bad} differ" if bad else ""))
    del fc


def own_src4(kvh, lfm, W, step):
    # src = each sequence's own first row == src absent: decode 4 × 16 at 9000 (no straddle: no cut either way)
    fc = Full(4, 9100, kvh, lfm)
    for sl in range(4):
        fc.write(sl, gen_kv(sl, 9000, kvh, lfm)[2])
    pos, slot, seq = [], [], [0]
    for sl in range(4):
        pos += list(range(9000 - 16, 9000))
        slot += [sl] * 16
        seq.append(seq[-1] + 16)
    buf = (2 * torch.randn(64, W, device=dev)).to(BF)
    y_no = step(fc, pos, slot, t32(seq), None, None, 0, buf)
    y_id = step(fc, pos, slot, t32(seq), None, t32(seq), 0, buf)
    check(f"own {FN[lfm]} kvh{kvh} G 4×16 src", same_bits(y_id, y_no), "decode 4 × 16 @8984: src = own first rows == "
          "src absent, bitwise")
    del fc
    torch.cuda.empty_cache()


def test_own_pf(kvh):
    """a prompt-kind S call (2 sequences, kvw: the chunk's rows) with src = own first rows == src absent"""
    QC, KC = 2048 * kvh, 128 * kvh
    ring = torch.zeros(2, RING, rb(kvh, BF16), dtype=U8, device=dev)
    for sl, q0 in ((0, 3000), (1, 5000)):
        ring_fill(ring, sl, gen_kv(sl, q0 + 64, kvh, BF16)[2], q0 - RING, q0)
    pos, slot, seq = rows_of([(0, 3000, 200), (1, 5000, 301)])
    M = pos.numel()
    buf = (2 * torch.randn(M, 2 * QC + 2 * KC, device=dev)).to(BF)
    cs = torch.empty(M, 64, 2, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 1)
    out = []
    for src in (E, seq.clone()):
        b = buf.clone()
        q, k, v, g = b[:, :QC], b[:, QC:QC + KC], b[:, QC + KC:QC + 2 * KC], b[:, QC + 2 * KC:]
        kw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
        r2 = ring.clone()
        m.src(src)
        m.prep(pos, slot, seq, q, k, v, False, kvh, BF16, E, PR, r2, cs, q, kw, 1)
        y = torch.full((M, QC), float("nan"), dtype=BF, device=dev)
        m.core_cs(cs)
        m.core(pos, slot, seq, 0, q, g, False, kvh, BF16, E, PR, r2, kw, E, y, 1)
        m.core_cs(E), m.src(E)
        torch.cuda.synchronize()
        out.append(y)
    check(f"own kvh{kvh} S prompt src", same_bits(out[0], out[1]), "prompt-kind S 200 @3000 + 301 @5000: src = own "
          "first rows == src absent, bitwise")


def tree_rows(trees, p0s):
    """trees: [parents] per slot (pre-order), p0s: each tree's first position → the tree step's AttnRows as model.cc
    lays them out (pos at depth, wpos at index, the chains padded with empty ones to M) + est"""
    pos, wp, slot, starts, base = [], [], [], [], 0
    for sl, (par, p0) in enumerate(zip(trees, p0s)):
        dep = []
        for r, pr in enumerate(par):
            dep.append(0 if pr < 0 else dep[pr] + 1)
        pos += [p0 + d for d in dep]
        wp += [p0 + i for i in range(len(par))]
        slot += [sl] * len(par)
        starts += [base + r for r in range(len(par)) if par[r] != r - 1]
        base += len(par)
    M = base
    seq = starts + [M] * (M + 1 - len(starts))
    return t32(pos), t32(slot), t32(seq), t32(wp), M, -(-M // len(trees))


def tree_layer(fc, ring, trees, p0s, full, kvh, fmt):
    """one decode-kind layer of a tree verify step (prep + core + fold) as a graph → ms fn"""
    QC, KC = 2048 * kvh, 128 * kvh
    pos, slot, seq, wp, M, est = tree_rows(trees, p0s)
    buf = (2 * torch.randn(M, 2 * QC + 2 * KC, device=dev)).to(BF)
    cs = torch.empty(M, 64, 2, device=dev)
    y = torch.empty(M, QC, dtype=BF, device=dev)
    ws = ws_for(M, kvh)
    kvw = torch.zeros(M, rb(kvh, BF16), dtype=U8, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    tab, rng = (fc.table, E) if full else (E, ring)
    q, k, v, g = buf[:, :QC], buf[:, QC:QC + KC], buf[:, QC + KC:QC + 2 * KC], buf[:, QC + 2 * KC:]
    lfm = lf(full, fmt)
    m.pmax(int(pos.max().item()))

    def layer():
        m.wpos(wp)
        m.prep(pos, slot, seq, q, k, v, full, kvh, lfm, tab, PR, rng, E if full else cs, q, kvw, 0)
        m.core(pos, slot, seq, est, q, g, full, kvh, lfm, tab, PR, rng, kvw, ws, y, 0)
        m.wpos(E)
    f = graphed(layer)
    m.pmax(-1)
    keep = (pos, slot, seq, wp, buf, cs, y, kvw)
    return lambda: (f(), keep)[0]


# c1: tree 1 of test_tree (14 rows, 4 chains); c4: 4 slots of a 7-row tree (3 chains each, 28 rows)
TREE_C1 = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 2, 10, 0, 12]
TREE_C4 = [-1, 0, 1, 2, 3, 1, 0]


def time_tree(kvh, fmt):
    RBy, RS, F = rb(kvh, fmt), rb(kvh, BF16), FN[fmt]
    fc = Full(4, 131072 + 64, kvh, fmt)
    fc.fill_rand()
    ring = rand_rows(4, RING, RS, fmt=BF16)
    tot = {}
    for ctx in (8192, 131072):
        for lab, trees in (("c1", [TREE_C1]), ("c4", [TREE_C4] * 4)):
            p0s = [ctx - 64] * len(trees)
            M = sum(len(t) for t in trees)
            for full in (True, False):
                arms = [("off", False, 0), ("on", True, 0)] + ([] if full else [("on 8w", True, 8)])
                t = {}
                for name, on, nw in arms:
                    m.patch("attn_dec_tree", on)
                    m.dec_nw(nw)
                    t[name] = timeit(tree_layer(fc, ring, trees, p0s, full, kvh, fmt))
                    m.dec_nw(0)
                m.patch("attn_dec_tree", True)
                fl = len(trees) * (ctx if full else 2048) * (RBy if full else RS) / BW * 1e3
                for k_, v_ in t.items():
                    tot.setdefault((ctx, lab, k_), {})[full] = v_
                say("ms", f"tree {F:>5} kvh{kvh} {'G' if full else 'S'} {ctx // 1024:>3}K {lab} (M {M:>2}): " +
                    " · ".join(f"{k_} {v_:.4f}" for k_, v_ in t.items()) + f" ms · KV floor {fl:.4f} · on/off "
                    f"{t['on'] / t['off']:.3f}×")
            g = {k_: tot[(ctx, lab, k_)] for k_ in ("off", "on")}
            s8 = tot[(ctx, lab, "on 8w")][False]
            say("ms", f"tree {F:>5} kvh{kvh} step {ctx // 1024:>3}K {lab}: 13 G + 39 S off "
                f"{13 * g['off'][True] + 39 * g['off'][False]:.3f} · on {13 * g['on'][True] + 39 * g['on'][False]:.3f}"
                f" · on (S 8 warps) {13 * g['on'][True] + 39 * s8:.3f} ms")
    del fc
    torch.cuda.empty_cache()


def time_split(kvh, fmt):
    if kvh != 1:
        return
    F, RBy = FN[fmt], rb(kvh, fmt)
    if fmt != BF16:
        say("ms", f"split: the cluster form's resident clusters of 2 ({F}, two tiles a turn): {m.cl_max(fmt)} · SMs "
            f"{torch.cuda.get_device_properties(0).multi_processor_count}")
    ring = rand_rows(1, RING, rb(kvh, BF16), fmt=BF16)  # (G layers only)
    fc = Full(16, 131072 + 64, kvh, fmt)
    fc.fill_rand()
    shapes = ((1, 1), (1, 4), (1, 8), (1, 16), (4, 6), (4, 16), (16, 6), (16, 16)) if fmt != BF16 else \
        ((1, 1), (1, 8), (4, 6), (16, 6))
    for ctx in ((32768, 65536, 131072) if fmt != BF16 else (131072,)):
        m.pmax(ctx - 1)  # (the engine gives the step's largest position)
        for B, n in shapes:
            fg = B * ctx * RBy / BW * 1e3
            # (glspeed4 runs 3–5 also timed probes — the cluster form without its exchange, the in-turn halves without
            # the stash: B 1 ≈ on, B > 1 ≈ off; results/runs/2026-12-23-glspeed/node5 — not again)
            if B == 1 and n <= 8:
                arms = [("off", False, 0), ("on", True, 0), ("in turn", True, -1)]
            else:
                arms = [("off", False, 0), ("on", True, 0), ("cluster", True, 1)]
            t = {}
            for name, on, cl in arms:
                m.patch("attn_dec_split", on)
                m.dec_cl(cl)
                t[name] = timeit(dec_layer(fc, ring, ctx, B, n, True, kvh, fmt))
                m.dec_cl(0)
            m.patch("attn_dec_split", True)
            ctxs = f"{ctx // 1024}K"
            say("ms", f"split {F:>5} kvh{kvh} G dec {ctxs:>4} {B:>2} × {n:<2} (M {B * n:>3}): " +
                " · ".join(f"{k} {v:.4f}" for k, v in t.items()) + f" ms · floor {fg:.4f} · on/off "
                f"{t['on'] / t['off']:.3f}× · on {t['on'] / fg:.2f}× floor")
        m.pmax(-1)
    del fc
    torch.cuda.empty_cache()


if a.own:
    for fmt in FMTS:
        for kvh in KVHS:
            test_own(kvh, fmt)
    for kvh in () if a.own_tree else KVHS:
        test_own_pf(kvh)
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
if a.tree:
    for fmt in FMTS:
        for kvh in KVHS:
            test_tree(kvh, fmt)
    if not a.no_time:  # (P2993: the default kv_dtype's G rows; the S layers bf16)
        for kvh in KVHS:
            time_tree(kvh, FMTS[0])
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
if a.split:
    for kvh in KVHS:
        for fmt in FMTS:
            test_split(kvh, fmt)
    if not a.no_time:
        for kvh in KVHS:
            for fmt in FMTS:
                time_split(kvh, fmt)
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
if a.pf_x:
    for fmt in FMTS:
        for kvh in KVHS:
            test_pf_x(kvh, fmt)
    if not a.no_time:
        time_pf_x(1, FMTS[0])
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
if a.pf_g2:
    for kvh in KVHS:
        for fmt in FMTS:
            test_pf_g2(kvh, fmt)
    if not a.no_time:
        for kvh in KVHS:
            for fmt in FMTS:
                time_pf_g2(kvh, fmt)
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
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
