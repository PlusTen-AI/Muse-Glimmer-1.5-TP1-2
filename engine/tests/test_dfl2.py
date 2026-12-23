#!/usr/bin/env python3
"""test_dfl2.py — Muse Glimmer 1.5's drafter DFlash-2 (model/dflash.h on the common core/drafter.h, Markov kind
kSelector; kernels/dsk dsk + dfl2) on one GPU: the checkpoint's assistant as stored (meta-models/Muse-Glimmer-1.5-30B-
NVFP4-assistant @29586efd: NVFP4 W4A16 linears, BF16 convs / selector), the target's own pieces (its raw NVFP4 embedding
as a bf16 table, its NVFP4 lm_head) and synthetic taps [rows][5 · 6656] (the draft's math does not care where they come
from); the answer key tools/ref/dfl2_ref.py (the maker's forward — Meta muse-inference's forms as the engine's
Config::muse_round: the conv and S at its rounding points, the NVFP4 weights in its 16-bit decode, the candidates on the
bf16 head values, the ring bf16 —, the rest at the dsk points). From GLM-5.3's unit (git f122f28^
models/glm-5.3/engine/tests/test_dfl2.py, passed 12-11). One run:
  python3 engine/tests/test_dfl2.py [--build] [--draft /draft/model.safetensors] [--target /models] [--no-time]
                                    [--gate-only] [--kern] [--zlab]
  k. --kern (then the run ends; no weights): the dfl2 kernels alone on random inputs (H 6656, group 16, block 16, 3
     sequences; rank 256, 3 × 15 drafts): conv2 both forms == the reference's conv (dfl2_ref.conv muse / z-lab) bitwise,
     every side; sel_edges: bf16(S muse) == S z-lab bitwise, S muse vs dfl2_ref.scores (its sum order: max |Δ| said,
     bar a bf16 ulp of the pair term); cand_pack muse == the top 16 of the records' bf16 values (ties: the lower id),
     z-lab == the records' first 16, bitwise (random records with bf16 ties at the cutoff)
  --zlab: 0. and 1. with the drafter at z-lab's forms (Config::muse_round off: z-lab's conv / S points, the exact NVFP4
     operands, fp32-ranked candidates) against the reference's z-lab form (exact weights)
  0. the checkpoint: config.json == the built shape (model/dflash.cc and the reference); the 36 global scales (q = k = v
     and gate = up within a layer; k across layers differ → the context K / V by layer: the loaded drafter says so);
     the stored formats (BF16: the convs, hidden_projection, codebooks); no k / v scales (said)
  1. gate, world 1, greedy, 4 sequences (contexts 1500 / 1100 / 700 / 2600 — the last wraps the 2176-row ring: the
     per-row window bound matters, the ctx calls of 2240 rows leave the ring's newest) vs the reference on the same
     weights, the ring bf16 (muse-inference's draft cache, whatever [model] kv_dtype says): the cache rows
     layer by layer (context and block K / V), the final-norm rows (relative error, bar 3× the reference's own spread:
     fp32 softmax vs bf16 P), the merged top 16 (ids as a set — a difference only between ids within the logit error
     of the 16th value — and unary values), hp, S (the reference's selector on the engine's candidates), every draft ==
     the reference's walk teacher-forced on the engine's drafts (or within the score error of it), the engine's drafts
     == the greedy walk of its own S; max |Δ| per stage; the K / V ranges before rounding (said)
  2. world 2 (two ranks in this process, each cutting the whole file at load; the stand-in collectives) on the
     target's real taps (s1's dumps' first rounds of 4 prompts — the synthetic taps are ill-conditioned for this drafter):
     both ranks the same drafts; drafts == world 1's or off a near-tie of world 1's scores; final rows rel < 5e-2
  3. batch invariance and the library's new paths (world 1): sequence 0 alone == its rows in the 4-sequence
     call, bitwise (drafts, final rows, S), greedy and drawn (T 1, temperature-only draws; the q rows kept for the
     accept == the S rows drawn from, −inf off the 16); 8 sequences in one call (128 block rows > 64: Init::max_rows) ==
     the same in two calls of 4, bitwise; Switches::lengths: every sequence 15 drafts, the same drafts as without, a
     greedy draft's q = softmax(S row at T 1) at its pick; P751 graph + P3108 PDL + P3109 pinned ctx on == off,
     bitwise (a key's eager, capturing and replayed calls), also at anchors 8192 and 20000 (one window bucket)
  5. (before 4.) the target's real taps: s1's dumps (mg15_ref.py, an independent reference — Meta's CUDA rounding: the
     conv once in fp32, S and unary fp32 — drafter K / V bf16): each prompt's first round (r0.aux at r0.cpos, anchor
     rounds.anchor[0] at rounds.pos[0]) on the world 1 instance — drafts == r0.drafts, or the first difference at a
     near-tie of r0.scores (within 2 × the matched scores' max |Δ| + a bf16 ulp); the final rows vs r0.out (rel < 0.1:
     other rounding points), layer 0's context K / V vs d0.kc / d0.vc (rel < 2e-2); the first round's accepted drafts
     against r0.verify, the engine's and the reference's
  4. ms (median of 8 calls), contexts 8K: a block at world 1 (B 1 / 4 / 8) and
     rank 0 of world 2 alone (its cut, no-op collectives; B 1 / 4 / 16), greedy and drawn, graph + PDL on; the context
     rows of a verify step (16 / 64 / 256 rows) and of a prompt chunk's last 2176 rows; vs the floor (each linear
     max(its bytes / 237 GB/s, its FLOP / 103 TFLOPS bf16 MMA) + the other bytes; the context pieces of 1024 rows each
     read the weights)
  6. --rows (then the run ends; 1.–5. not run — they passed with the 64-row passes, and on == off bitwise carries them):
     P3340 dfl_whole_m — every linear of a call at the call's whole M (kernels/linear's paths above 64 rows) vs 64-row
     passes, two instances of each form: world 1 (8 slots) and world 2 (16 slots, both ranks in this process) — the
     ring rows after the context calls (2240-row calls: pieces 1024 / 1024 / 192) and after the drafts, every draft call
     (B 1 / 4 / 8 at world 1, 1 / 16 at world 2; greedy and drawn; the engine's switches: lengths + greedy q rows, agree
     at world 2): drafts, q probabilities, final rows, candidates, unary, hp, S, the q rows kept for the accept — on ==
     off bitwise; batch invariance across the switch (sequence 0 alone, 16 rows: the decode kernel == its rows in 8 / 16
     sequences, 128 / 256 rows: the tiled paths); graph + PDL + pinned (the engine's) == eager. Then the ms of 4. for the
     two forms in one run: world 1 B 1 / 4 / 8, rank 0 of world 2 B 1 / 4 / 8 / 16 (B 1 / 4: on only — at ≤ 64 rows both
     forms run the same kernels), greedy, context rows 256 and 2176, vs the floor
The dbg reads' layout (core/drafter.h): the final rows, candidate ids / unary and hp rows by block row b · 16 + j (draft
t: j = 1 + t; ixc below); S rows [B · 15] at b · 15 + t (ix), every predecessor row of draft 0 the anchor's.
--build: compile only; --gate-only: 0. and 1. only; --rows: 0. and 6. only; --rows --prof: also the kernels' device
times (torch.profiler, eager) of the on form — world 1 B 8, rank 0 of world 2 B 4 / 16, a prompt's last 2176 context rows;
--rows --no-bits: 6.'s bit checks skipped (a run that only measures)."""
import argparse
import json
import math
import os
import statistics
import struct
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--draft", default="/draft/model.safetensors", help="the assistant checkpoint (config.json beside it)")
ap.add_argument("--target", default="/models", help="the target checkpoint (its lm_head and embed_tokens are read)")
ap.add_argument("--real", default="/work/ref/s1", help="s1's reference dumps (tools/ref/mg15_ref.py): <name>.draft"
                ".safetensors — the drafter's first round on the target's real taps (5.; skipped when missing)")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--gate-only", action="store_true")  # 0. and 1. only
ap.add_argument("--rows", action="store_true")  # 0. and 6. only (P3340 dfl_whole_m on == off, ms of both forms)
ap.add_argument("--prof", action="store_true")  # with --rows: also the on form's kernels by device time
ap.add_argument("--no-bits", action="store_true")  # with --rows: 6.'s bit checks skipped (ms / --prof only)
ap.add_argument("--kern", action="store_true")  # k. only: the dfl2 kernels vs the reference (no weights)
ap.add_argument("--zlab", action="store_true")  # 0. and 1. at z-lab's forms (Config::muse_round off)
a = ap.parse_args()
SRC = ["src/model/dflash.cc", "src/model/patches.cc", "src/core/drafter.cc", "src/kernels/dsk/dsk.cu",
       "src/kernels/dsk/dfl2.cu", "src/kernels/linear/linear.cu", "src/kernels/misc/misc.cu",
       "src/kernels/sample/sample.cu", "src/kernels/sample/penalty.cu", "src/kernels/sample/p809_greedy_conf.cu",
       "src/kernels/comm/rdma_ar.cu", "src/kernels/comm/ring.cu", "src/core/cache.cc", "src/core/kv_pool.cc",
       "src/core/step.cc", "src/core/stage.cc", "src/core/spec.cc", "src/core/weights.cc", "src/core/comm.cc",
       "src/core/program.cc", "src/core/lanes.cc"]  # (Mistral 5 Nano's test_mtp core set + the drafter's own)
LM = ext.load("dfl2", SRC, log="/tmp/build-dfl2.log", ldflags=ext.ENGINE_LDFLAGS)
if a.build:
    print("[dfl2] built")
    sys.exit(0)

import dfl2_ref as R  # noqa: E402
from nvfp4_ref import dequant  # noqa: E402
from safetensors import safe_open  # noqa: E402

D = R.D
V, H, B16, ND, K16, NL = D.V, D.H, D.BLOCK, D.ND, D.TOPK, D.NL
DRAFT_DIR = os.path.dirname(a.draft)
t0 = time.time()
ok = True


def say(*x):
    print(f"[dfl2 {time.time() - t0:5.0f}s]", *x, flush=True)


def ix(b, t):
    """row of sequence b's draft t in the S read [B · drafts]"""
    return b * ND + t


def ixc(b, t):
    """row of sequence b's draft t in the candidate / unary / hp reads [block · B] (block row 1 + t)"""
    return b * B16 + 1 + t


def same(x, y):
    """bitwise (bf16 / fp32 / int32)"""
    w = torch.int16 if x.element_size() == 2 else torch.int32
    return x.shape == y.shape and torch.equal(x.contiguous().view(w), y.contiguous().view(w))


def rel(x, y):
    return float((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-30))


def ulp(x):
    """a bf16 unit in the last place at |x|"""
    x = abs(float(x))
    return math.ldexp(1.0, math.frexp(x)[1] - 8) if x > 0 else math.ldexp(1.0, -133)


def where(ids_t, tok):
    hit = (ids_t == int(tok)).nonzero().flatten()
    return int(hit[0]) if hit.numel() else -1


def seq_S(S, b):
    """sequence b's S rows [15][16][16] of a dbg read, draft 0's undefined predecessor rows 1 … 15 zeroed"""
    x = S[[ix(b, t) for t in range(ND)]].clone()
    x[0, 1:] = 0
    return x


# k. the dfl2 kernels alone (no weights): conv2 both forms vs the reference bitwise, sel_edges muse vs z-lab
if a.kern:
    torch.manual_seed(1)
    Bk, Gk, RK = 3, H // D.GROUP, 256
    Mk = Bk * B16
    xk = (torch.randn(Mk, H, device="cuda") * 2.0).bfloat16()
    ck = (torch.randn(Mk, 4 * Gk, device="cuda") * 0.3).bfloat16()
    bk = (1.0 + torch.randn(2, 2, H, device="cuda") * 0.2).bfloat16()  # [side][tap][H]
    kok, kmsg = True, []
    for muse in (True, False):
        for side in (0, 1):
            ye = LM.k_conv2(xk, ck, side, bk[side].contiguous(), B16, D.GROUP, muse)
            yr = torch.cat([R.conv(xk[b * B16:(b + 1) * B16].float(), ck[b * B16:(b + 1) * B16].float(), side,
                                   bk.float(), D, muse) for b in range(Bk)]).bfloat16()
            nd_ = int((ye.view(torch.int16) != yr.view(torch.int16)).sum())
            kok &= nd_ == 0
            kmsg.append(f"{'muse' if muse else 'z-lab'} side {side}: {nd_} of {ye.numel()} differ")
    pk = (torch.randn(Bk * ND * K16, RK, device="cuda")).bfloat16()
    sk = (torch.randn(Bk * ND * K16, RK, device="cuda")).bfloat16()
    hk = (torch.randn(Mk, RK, device="cuda") * 0.5).bfloat16()
    uk = (torch.randn(Mk, K16, device="cuda") * 8.0).bfloat16().float()
    Sm = LM.k_edges(pk, sk, uk, hk, Bk, B16, 1, ND, True)
    Sz = LM.k_edges(pk, sk, uk, hk, Bk, B16, 1, ND, False)
    rel_ = same(Sm.bfloat16(), Sz.bfloat16()) and same(Sm.bfloat16().float(), Sz)
    nfp = int((Sm != Sz).sum())
    dS, dbar = 0.0, 0.0
    for b in range(Bk):  # the reference on the same rows (dfl2_ref.scores: predecessors of draft 0 = one row here)
        for t in range(ND):
            r = b * B16 + 1 + t
            i0 = (b * ND + t) * K16
            pair = R.rbf(torch.einsum("pr,cr->pc", R.rbf(pk[i0:i0 + K16].float() * hk[r].float()), sk[i0:i0 + K16].float()))
            Sr = uk[r][None, :] + pair
            dS = max(dS, float((Sm[b * ND + t] - Sr).abs().max()))
            dbar = max(dbar, ulp(float(pair.abs().max())))
    # cand_pack: records as sample_cands writes them (fp32 larger first, ties to the lower id), values on a coarse bf16
    # grid plus fp32 jitter inside a bf16 step — bf16 ties at the 16th place, fp32 order against the id order
    Mc = 64
    rx = ((torch.randint(0, 24, (Mc, 64), device="cuda").float() * 0.125 + 20.0)
          + torch.rand(Mc, 64, device="cuda") * 0.0625).float()
    rid = torch.stack([torch.randperm(200000, device="cuda")[:64] for _ in range(Mc)]).int()
    o_ = torch.argsort(rid.long(), dim=1, stable=True)
    rx, rid = rx.gather(1, o_), rid.gather(1, o_)
    o_ = torch.sort(rx, dim=1, descending=True, stable=True).indices  # (ids ascending first: ties to the lower id)
    rx, rid = rx.gather(1, o_).contiguous(), rid.gather(1, o_).contiguous()
    cm_i, cm_x = LM.k_cands(rid, rx, True)
    cz_i, cz_x = LM.k_cands(rid, rx, False)
    o_ = torch.argsort(rid.long(), dim=1, stable=True)  # the reference: ids ascending, then bf16 larger first (stable)
    ri_, rb_ = rid.gather(1, o_), R.rbf(rx).gather(1, o_)
    o_ = torch.sort(rb_, dim=1, descending=True, stable=True).indices[:, :K16]
    cok = same(cm_i, ri_.gather(1, o_).contiguous()) and same(cm_x, rb_.gather(1, o_).contiguous()) \
        and same(cz_i, rid[:, :K16].contiguous()) and same(cz_x, rx[:, :K16].contiguous())
    cmov = int((cm_i != cz_i).any(1).sum())
    kok &= rel_ and nfp > 0 and dS <= dbar and cok
    say(f"k. conv2 vs dfl2_ref.conv bitwise: {' · '.join(kmsg)} · sel_edges: bf16(S muse) == S z-lab {rel_} ({nfp} of "
        f"{Sm.numel()} fp32 values differ: the dropped rounding) · S muse vs the reference max |Δ| {dS:.2e} (bar a bf16 "
        f"ulp of the pair term {dbar:.2e}) · cand_pack muse / z-lab == the reference bitwise {cok} ({cmov} of {Mc} rows "
        f"differ between the forms) → {'PASS' if kok else 'FAIL'}")
    sys.exit(0 if kok else 1)
if a.zlab:
    LM.set_zlab(True)
    a.gate_only = True
    say("--zlab: the drafter and the reference at z-lab's forms (Config::muse_round off: conv / S points, exact NVFP4 "
        "operands, fp32-ranked candidates)")
MU = not a.zlab  # Meta muse-inference's forms (the engine's Config::muse_round), or z-lab's


def deq(codes, scales, g, out=torch.float32, rows=8192):
    """NVFP4 → the dequantized matrix on the GPU in row pieces (dequant's int64 temporaries stay small)"""
    n = codes.shape[0]
    o = torch.empty(n, codes.shape[1] * 2, dtype=out, device="cuda")
    for i in range(0, n, rows):
        o[i:i + rows] = dequant(codes[i:i + rows].cuda(), scales[i:i + rows].cuda(), g.cuda()).to(out)
    return o


# 0. the checkpoint: config, global scales, stored formats
mis = R.cfg_check(DRAFT_DIR)
say("0. config.json vs the built shape: " + ("matches" if not mis else "MISMATCH " + " · ".join(mis)))
ok &= not mis
with open(a.draft, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    g2 = {}
    for k, v in hdr.items():
        if k.endswith("_scale_2"):
            f.seek(8 + n + v["data_offsets"][0])
            g2[k[:-len(".weight_scale_2")]] = struct.unpack("<f", f.read(4))[0]
fmt = {k: v["dtype"] for k, v in hdr.items() if k != "__metadata__" and not k.endswith(("_scale", "_scale_2"))}
grp_ok, kdiff = True, False
for l in range(NL):
    p = f"layers.{l}."
    grp_ok &= g2[p + "self_attn.q_proj"] == g2[p + "self_attn.k_proj"] == g2[p + "self_attn.v_proj"]
    grp_ok &= g2[p + "mlp.gate_proj"] == g2[p + "mlp.up_proj"]
    kdiff |= g2[p + "self_attn.k_proj"] != g2["layers.0.self_attn.k_proj"]
bf = sorted({k.split(".")[-2] if k.startswith("layers.") else k for k, t in fmt.items() if t == "BF16" and "norm" not in k
             and "base_kernel" not in k})
kvs = sorted(k for k in hdr if k.endswith(("k_scale", "v_scale")))
say(f"0. global scales: q = k = v and gate = up in every layer {grp_ok} · k_proj's differ across layers {kdiff} (→ the "
    f"context K / V by layer) · stored BF16 (besides norms / base kernels): {', '.join(bf)} · k / v scales in the "
    f"checkpoint: {kvs or 'none'}")
ok &= grp_ok

# the target's pieces: its raw NVFP4 embedding (a bf16 table) and its NVFP4 head
idx = json.load(open(os.path.join(a.target, "model.safetensors.index.json")))["weight_map"]


def target_nvfp4(name):
    with safe_open(os.path.join(a.target, idx[name]), "pt") as f:
        return (f.get_tensor(name).contiguous(), f.get_tensor(name + "_scale").contiguous(),
                f.get_tensor(name + "_scale_2").float().reshape(()))


ec, es, eg = target_nvfp4("model.language_model.embed_tokens.weight")


def deq_embed(codes, scales, g, rows=8192):
    """the raw embedding rows as SGLang gathers them (modelopt_quant.py:831-855, s2c's glue gather): bf16(e2m1 ·
    fl(e4m3 · g)) — the hook's table (the engine's real hook is s2c's NVFP4 gather: the same values)"""
    n = codes.shape[0]
    o = torch.empty(n, codes.shape[1] * 2, dtype=torch.bfloat16, device="cuda")
    E = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    for i in range(0, n, rows):
        c = codes[i:i + rows].cuda()
        c = torch.stack([(c & 15).long(), (c >> 4).long()], -1).view(c.shape[0], -1)
        v = E[c & 7] * torch.where(c >= 8, -1.0, 1.0)
        sg = scales[i:i + rows].cuda().float() * g.cuda()  # fl(e4m3 · g)
        o[i:i + rows] = (v.view(v.shape[0], -1, 16) * sg.unsqueeze(-1)).view(v.shape[0], -1).bfloat16()
    return o


embed = deq_embed(ec, es, eg).contiguous()
del ec, es
hc, hs8, hg = target_nvfp4("lm_head.weight")
hs = hs8.view(torch.uint8).contiguous()
say(f"target pieces: embedding [{V}, {H}] bf16 table (g {float(eg):.3e}), head NVFP4 (g {float(hg):.3e})")

LENS = [1500, 1100, 700, 2600, 900, 2100, 300, 1800]
SLOTS, CROWS, MAXPOS = 8, 2240, 1 << 20  # ctx calls of ≤ 2240 rows (kDflCtxRows): longer than the 2176-row ring, the
PIECE = CROWS                            # call's later rows take the ring rows (CtxRow.last) — the server's case
torch.manual_seed(0)
TAPS = [(torch.randn(n, D.NT * H, device="cuda") * 2.0).bfloat16().contiguous() for n in LENS]
LAST = [int(x) for x in torch.randint(0, 200000, (len(LENS),))]


def seqs(idx, temp=0.0, lens=None):
    lens = lens or LENS
    return [(b, lens[b], LAST[b], temp, 0, 0.95 if temp else 1.0, 0.0, 1234 + b) for b in idx]


def fill(h, lens=LENS, taps=TAPS):
    for b, n in enumerate(lens):
        for i in range(0, n, PIECE):
            m = min(PIECE, n - i)
            LM.ctx(h, taps[b][i:i + m].contiguous(), list(range(i, i + m)), [b] * m)


# floors (ms): each linear max(its bytes / 237 GB/s, its FLOP / 103 TFLOPS — bf16 MMA, the W4A16 kernels' operands) + the
# other bytes; NVFP4 0.5625 B a weight, the convs' kernel_projection and hidden_projection bf16 (whole on every rank)
NV, BW, PEAK = 0.5625, 237e9, 103e12


def lin_ms(n, k, M, bpe, reads=1):
    return max(n * k * bpe * reads / BW, 2.0 * M * n * k / PEAK) * 1e3


def floor_block(W, B, drawn, rowb):
    """a block forward of B sequences (16 · B rows) at world W: (ms, MB read)"""
    M, vp, qn, kvn = B * B16, V // W, D.NQ * 128 // W, D.NKV * 128 // W
    lay = (lin_ms(qn, H, M, NV) + 2 * lin_ms(kvn, H, M, NV) + lin_ms(H, qn, M, NV) + lin_ms(2 * D.INTER // W, H, M, NV)
           + lin_ms(H, D.INTER // W, M, NV) + 2 * lin_ms(4 * D.G, H, M, 2))
    t = NL * lay + lin_ms(D.RANK, H, M, 2) + lin_ms(vp, H, M, NV)
    var = (B * ND * 2 * K16 * D.RANK * 2 + B * NL * (D.WINDOW + B16) * rowb + M * vp * 4 * 2
           + (B * ND * V * 4 * 2 if drawn else 0))
    w = (NL * (H * (2 * qn + 2 * kvn) + 3 * H * D.INTER // W) * NV + NL * 2 * 4 * D.G * H * 2 + D.RANK * H * 2
         + vp * H * NV)
    return t + var / BW * 1e3, (w + var) / 1e6


def floor_ctx(W, rows, rowb):
    """a context call of `rows` rows at world W (pieces of 1024 rows: each reads the weights)"""
    pc, kvn = -(-rows // 1024), D.NKV * 128 // W
    return (lin_ms(H // W, D.NT * H, rows, NV, pc) + NL * 2 * lin_ms(kvn, H, rows, NV, pc)
            + rows * NL * rowb / BW * 1e3)


# 6. --rows: P3340 dfl_whole_m on == off (bitwise), batch invariance across the switch, the ms of both forms; the run
# ends here (docstring)
if a.rows:
    def mk(world, null, slots, on):
        LM.set_patch("dfl_whole_m", on)  # (Dflash2::load reads it: Init::whole_m)
        return LM.make(a.draft, world, null, slots, CROWS, embed, hc, hs, float(hg))

    def sq6(idx, temp, lens):
        return [(b, lens[b], LAST[b % len(LAST)], temp, 0, 0.95 if temp else 1.0, 0.0, 1234 + b) for b in idx]

    def snap(h, idx, temp, lens, ranks=(0,)):
        """the call's outputs per rank: drafts, q probabilities, final rows, candidates, unary, hp, S (+ the q rows kept
        for the accept, drawn)"""
        out = LM.draft(h, sq6(idx, temp, lens), False, MAXPOS)
        r = []
        for rk in ranks:
            ids, ux = LM.cands(h, rk)
            x = dict(d=out[rk][0], q=out[rk][1], h=LM.hrows(h, rk, len(idx) * B16), S=LM.scores(h, rk).clone(),
                     ids=ids, ux=ux, hp=LM.hp(h, rk))
            if temp:
                x["qr"] = torch.stack([LM.qrow(h, rk, b, t) for b in idx for t in range(ND)])
            r.append(x)
        return r

    def diff(A, B):
        """fields that differ (exact: lists; bitwise: tensors)"""
        return sorted({k for x, y in zip(A, B) for k in x if (x[k] != y[k] if k in ("d", "q") else not same(x[k], y[k]))})

    def alone_eq(x1, xn):
        """sequence 0 alone (x1) == its rows in a call of more (xn), bitwise"""
        return (x1["d"][0] == xn["d"][0] and x1["q"][0] == xn["q"][0] and same(x1["h"], xn["h"][:B16])
                and same(seq_S(x1["S"], 0), seq_S(xn["S"], 0)) and same(x1["ids"], xn["ids"][:B16])
                and ("qr" not in x1 or same(x1["qr"], xn["qr"][:ND])))

    def rings_eq(ho, hn, ranks):
        return all(same(LM.ring(ho, rk, l), LM.ring(hn, rk, l)) for rk in ranks for l in range(NL))

    ENG = (False, False, False, False, True, True)  # eager; the engine's lengths (P684) + greedy q rows (P809)
    g6 = True
    # world 1, 8 slots (128 block rows a call)
    G1o, G1n = mk(1, False, SLOTS, False), mk(1, False, SLOTS, True)
    _, ROW1, _, _, gib1, buf1, _ = LM.info(G1n)
    if not a.no_bits:  # (proven on D 12-19 run 1 — the C run measures only)
        for h in (G1o, G1n):
            fill(h)  # ctx calls of ≤ 2240 rows: pieces of 1024 / 1024 / 192
            LM.set_sw(h, *ENG)
        rc1 = rings_eq(G1o, G1n, (0,))
        say(f"6. world 1 (8 slots, {gib1:.2f} GiB, buffers {buf1:.3f} GiB): ring rows after the context calls "
            f"(8 sequences, 300 … 2600 rows) on == off: {rc1}")
        g6 &= rc1
        for temp in (0.0, 1.0):
            res = {}
            for idx in ([0], range(4), range(8)):
                Ao, An = snap(G1o, idx, temp, LENS), snap(G1n, idx, temp, LENS)
                res[len(idx)] = (Ao, An)
                dd = diff(Ao, An)
                g6 &= not dd
                say(f"6. world 1 T {temp} B {len(idx)} ({len(idx) * B16} rows): on == off "
                    + ("bitwise (drafts, q, final rows, candidates, unary, hp, S" + (", q rows)" if temp else ")")
                       if not dd else f"DIFFER in {dd}"))
            bi = alone_eq(res[1][1][0], res[8][1][0]) and alone_eq(res[1][1][0], res[4][1][0])
            LM.set_sw(G1n, True, True, False, True, True, True)  # the engine's graph + PDL + pinned
            gv = all(not diff(res[8][0], snap(G1n, range(8), temp, LENS)) for _ in range(3))  # eager, capture, replay
            LM.set_sw(G1n, *ENG)
            g6 &= bi and gv
            say(f"6. world 1 T {temp}: on — sequence 0 alone (16 rows) == in 4 (64) and in 8 (128 rows): {bi} · graph + PDL "
                f"+ pinned (eager, capture, replay) == off eager, 8 sequences: {gv}")
        rb1 = rings_eq(G1o, G1n, (0,))
        g6 &= rb1
        say(f"6. world 1: ring rows after the drafts (the blocks' own K / V too) on == off: {rb1}")
        # world 2, 16 slots (256 block rows a call), both ranks in this process (the stand-in collectives)
        L16, T16 = LENS + LENS, TAPS + TAPS
        G2o, G2n = mk(2, False, 16, False), mk(2, False, 16, True)
        for h in (G2o, G2n):
            fill(h, L16, T16)
            LM.set_sw(h, False, False, True, False, True, True)  # + agree (P3110, world 2)
        rc2 = rings_eq(G2o, G2n, (0, 1))
        g6 &= rc2
        say(f"6. world 2 (16 slots, both ranks): ring rows after the context calls on == off: {rc2}")
        for temp in (0.0, 1.0):
            A1 = snap(G2n, [0], temp, L16, (0, 1))
            Ao, An = snap(G2o, range(16), temp, L16, (0, 1)), snap(G2n, range(16), temp, L16, (0, 1))
            dd = diff(Ao, An)
            bi = all(alone_eq(A1[rk], An[rk]) for rk in (0, 1))
            g6 &= not dd and bi
            say(f"6. world 2 T {temp} B 16 (256 rows), ranks 0 and 1: on == off " + ("bitwise" if not dd else f"DIFFER in {dd}")
                + f" · on — sequence 0 alone (16 rows) == in 16: {bi}")
        rb2 = rings_eq(G2o, G2n, (0, 1))
        g6 &= rb2
        say(f"6. world 2: ring rows after the drafts on == off: {rb2}")
        ok &= g6
        say(f"6. P3340 dfl_whole_m on == off, batch invariance across the switch: {'PASS' if g6 else 'FAIL'}")
        torch.cuda.empty_cache()

    if not a.no_time:  # the ms of both forms (one run)
        N8 = 8192
        t8 = (torch.randn(CROWS, D.NT * H, device="cuda") * 2.0).bfloat16().contiguous()
        GTo, GTn = mk(2, True, 16, False), mk(2, True, 16, True)
        _, ROWT, _, _, _, _, _ = LM.info(GTn)
        sqT = lambda idx: [(b, N8, LAST[b % len(LAST)], 0.0, 0, 1.0, 0.0, 99 + b) for b in idx]  # noqa: E731

        def tdraft(h, B):
            return statistics.median(LM.time_draft(h, sqT(range(B)), 8, MAXPOS))

        def tctx(h, rows, nb):
            per_s = rows // nb
            pos = [N8 + j for _ in range(nb) for j in range(per_s)]
            slot = [b for b in range(nb) for _ in range(per_s)]
            return statistics.median(LM.time_ctx(h, t8[:rows].contiguous(), pos, slot, 8))

        for tag, W, ho, hn, rowb, on_only, both, nbm in (("world 1", 1, G1o, G1n, ROW1, (1, 4), (8,), 8),
                                                         ("world 2 rank 0", 2, GTo, GTn, ROWT, (1, 4), (8, 16), 16)):
            for h in (ho, hn):
                LM.set_sw(h, True, True, False, True, False, False)  # graph + PDL + pinned (4.'s switches)
                for b in range(nbm):
                    LM.ctx(h, t8, list(range(N8 - CROWS, N8)), [b] * CROWS)
            for B in on_only + both:
                fl, mb = floor_block(W, B, False, rowb)
                off = tdraft(ho, B) if B in both else None
                on = tdraft(hn, B)
                say(f"6. ms {tag} B {B} ({B * B16} rows) greedy, context 8K: "
                    + (f"off {off:.2f} → " if off is not None else "")
                    + f"on {on:.2f} ms (floor {fl:.2f}: on {on / fl:.2f}×" + (f", off {off / fl:.2f}×" if off else "")
                    + f") · {mb:.0f} MB")
            for rows, nb in ((256, nbm), (2176, 1)):
                fl = floor_ctx(W, rows, rowb)
                off, on = tctx(ho, rows, nb), tctx(hn, rows, nb)
                say(f"6. ms {tag} context rows {rows} ({nb} sequences): off {off:.3f} → on {on:.3f} ms (floor {fl:.3f}: "
                    f"on {on / fl:.2f}×, off {off / fl:.2f}×)")
    if a.prof:  # the kernels' device times of the on form (eager: the same kernels as the graph's), by kernel name
        from torch.profiler import ProfilerActivity, profile

        N8 = 8192
        t8 = (torch.randn(CROWS, D.NT * H, device="cuda") * 2.0).bfloat16().contiguous()
        if "GTn" not in globals():
            GTn = mk(2, True, 16, True)

        def short(k):
            k = k.replace("(anonymous namespace)::", "")
            for c in "<(":
                k = k.split(c)[0]
            return k[-60:]

        def prof(tag, fn, n=5):
            fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as pr:
                for _ in range(n):
                    fn()
                torch.cuda.synchronize()
            agg = {}
            for e in pr.key_averages():
                t = getattr(e, "device_time_total", None)
                t = getattr(e, "cuda_time_total", 0) if t is None else t
                if t <= 0 or e.key.startswith(("Memcpy", "Memset", "cuda")):
                    continue
                k = short(e.key)
                x = agg.setdefault(k, [0.0, 0])
                x[0] += t / 1e3 / n
                x[1] += e.count / n
            tot = sum(v[0] for v in agg.values())
            say(f"6p. {tag}: kernels {tot:.2f} ms a call (device time, eager) — "
                + " · ".join(f"{k} {v[0]:.3f} ms ×{v[1]:.0f}" for k, v in sorted(agg.items(), key=lambda x: -x[1][0])[:14]))

        for tag, h, Bs in (("world 1", G1n, (8,)), ("world 2 rank 0", GTn, (4, 16))):
            LM.set_sw(h, False, False, False, True, False, False)
            for b in range(max(Bs)):
                LM.ctx(h, t8, list(range(N8 - CROWS, N8)), [b] * CROWS)
            sqP = lambda idx: [(b, N8, LAST[b % len(LAST)], 0.0, 0, 1.0, 0.0, 99 + b) for b in idx]  # noqa: E731
            for B in Bs:
                prof(f"{tag} B {B} ({B * B16} rows) greedy, context 8K", lambda: LM.draft(h, sqP(range(B)), False, MAXPOS))
            prof(f"{tag} context rows 2176", lambda: LM.ctx(h, t8[:2176].contiguous(), list(range(N8, N8 + 2176)),
                                                             [0] * 2176))
    say("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)

# the reference's weights (decoded as the engine's form) and head
Wd, wfmt = R.load(a.draft, muse=MU)
Wt = R.Weights(Wd)
if Wt.unused:
    say(f"tensors the reference does not use: {Wt.unused}")
head = deq(hc, hs8, hg)  # fp32 [V, H]


# 1. the gate (the ring bf16)
def gate(Wt, head):
    tag = "kv bf16"
    G = LM.make(a.draft, 1, False, SLOTS, CROWS, embed, hc, hs, float(hg))
    Rr, ROW, nd, _, gib, buf, split = LM.info(G)
    KB = D.NKV * 128 * 2  # world 1: 8 kv heads — K, V bf16 2048 B each
    assert nd == ND and ROW == 2 * KB, (nd, ROW)
    say(f"1. {tag}: world 1 loaded (8 slots: 128 rows a call): {gib:.2f} GiB of drafter weights · buffers {buf:.3f} GiB "
        f"· ring {Rr} rows · cache row {ROW} B · context K / V by layer {split}")
    fill(G)
    d1, _ = LM.draft(G, seqs(range(4)), False, MAXPOS)[0]
    H1 = LM.hrows(G, 0, 4 * B16).float()
    I1, X1 = LM.cands(G, 0)
    I1 = I1.long()
    S1 = LM.scores(G, 0).clone()
    P1 = LM.hp(G, 0).float()
    ref = R.Draft(Wt, embed, head, muse=MU)                   # FlashAttention's bf16 P
    ref32 = R.Draft(Wt, embed, head, pv_bf16=False, muse=MU)  # fp32 softmax (its own spread)
    for b in range(4):
        ref.ctx(b, TAPS[b], list(range(LENS[b]))), ref32.ctx(b, TAPS[b], list(range(LENS[b])))
    st = dict(h=0.0, h32=0.0, u=0.0, hp=0.0, S=0.0, hpmax=0.0, Smax=0.0)
    per = []
    for b in range(4):
        Hr = ref.block(b, LENS[b], LAST[b])
        Hr32 = ref32.block(b, LENS[b], LAST[b])
        st["h"] = max(st["h"], rel(H1[b * B16:(b + 1) * B16], Hr))
        st["h32"] = max(st["h32"], rel(Hr32, Hr))
        eid = I1[[ixc(b, t) for t in range(ND)]]
        sel = ref.select(Hr, LAST[b], ids=eid, teacher=d1[b])  # the reference's selector on the engine's candidates
        own = ref.select(Hr, LAST[b])                          # the reference end to end (its own 16, its own walk)
        st["u"] = max(st["u"], float((X1[[ixc(b, t) for t in range(ND)]] - sel["u"]).abs().max()))
        st["hp"] = max(st["hp"], float((P1[b * B16 + 1:(b + 1) * B16] - sel["hp"]).abs().max()))
        st["hpmax"] = max(st["hpmax"], float(sel["hp"].abs().max()))
        Se, Sr = seq_S(S1, b), sel["S"].clone()
        Sr[0, 1:] = 0
        st["S"] = max(st["S"], float((Se - Sr).abs().max()))
        st["Smax"] = max(st["Smax"], float(Sr.abs().max()))
        per.append((b, eid, sel, own, Se))
    bad, cdiff, cbad, selfok = 0, 0, 0, True
    for b, eid, sel, own, Se in per:
        p = 0
        for t in range(ND):
            es_, rs_ = set(eid[t].tolist()), set(own["ids"][t].tolist())
            if es_ != rs_:  # only ids whose reference logit sits at the 16th value within the logit error
                cdiff += 1
                edge = float(own["u"][t, K16 - 1])
                cbad += int(any(abs(float(own["uall"][t, i]) - edge) > 2 * st["u"] + ulp(edge) for i in es_ ^ rs_))
            selfok &= int(eid[t, R.pick(Se[t, p], eid[t])]) == d1[b][t]
            ce = where(eid[t], d1[b][t])
            if ce < 0:
                bad += 1
                break
            row, cr = sel["S"][t, p], sel["picks"][t]
            if cr != ce and float(row[cr]) - float(row[ce]) > 2 * st["S"] + ulp(row[cr]):
                bad += 1
            p = ce
        say(f"1. {tag} seq {b} (context {LENS[b]}): drafts {d1[b]} · reference walk on them {sel['drafts']} · "
            f"reference end to end {own['drafts']}")

    def kv_of(rows):  # cache rows [n][row] → K, V fp32 [n][8][128]
        k, v = rows[:, :KB].contiguous(), rows[:, KB:].contiguous()
        t = torch.bfloat16
        return k.view(t).float().view(-1, D.NKV, 128), v.view(t).float().view(-1, D.NKV, 128)

    kvbad = 0.0
    for l in range(NL):  # every sequence's ring rows (context and block), engine vs reference
        e = dict(ck=0.0, cv=0.0, bk=0.0, bv=0.0)
        for b in range(4):
            n = LENS[b]
            lo = max(0, n + B16 - Rr)
            ke, ve = kv_of(LM.cache_rows(G, 0, l, b, lo, n + B16 - lo))
            kr, vr = ref.K[(b, l)][lo:n + B16], ref.V[(b, l)][lo:n + B16]
            c = n - lo
            e["ck"], e["cv"] = max(e["ck"], rel(ke[:c], kr[:c])), max(e["cv"], rel(ve[:c], vr[:c]))
            e["bk"], e["bv"] = max(e["bk"], rel(ke[c:], kr[c:])), max(e["bv"], rel(ve[c:], vr[c:]))
        kvbad = max(kvbad, e["ck"], e["cv"])
        say(f"1. {tag} layer {l}: context K {e['ck']:.1e} V {e['cv']:.1e} · block K {e['bk']:.1e} V {e['bv']:.1e} "
            f"(max |Δ| / max |ref|, 4 sequences)")
    BAR = 3 * st["h32"]
    kvbar = 2e-2  # one bf16 rounding step apart
    g1 = bad == 0 and cbad == 0 and selfok and st["h"] < BAR and kvbad < kvbar and split == kdiff
    say(f"1. gate {tag} (world 1 vs the reference): final rows rel {st['h']:.2e} (bar 3 × the reference's own spread "
        f"{st['h32']:.2e}) · unary max |Δ| {st['u']:.4f} · hp max |Δ| {st['hp']:.4f} (|hp| ≤ {st['hpmax']:.2f}) · S max "
        f"|Δ| {st['S']:.4f} (|S| ≤ {st['Smax']:.2f}) · candidate sets differing {cdiff}/{4 * ND} (beyond the 16th "
        f"value's error {cbad}) · drafts off the reference's walk beyond the error {bad} · drafts == walk of the "
        f"engine's own S {selfok} · context K / V rel ≤ {kvbad:.1e} (bar {kvbar}) → {'PASS' if g1 else 'FAIL'}")
    say(f"1. {tag} K / V before rounding: " + " · ".join(f"max |{k}| {v:.1f}" for k, v in ref.mx.items()))
    return G, g1, dict(d1=d1, H1=H1, I1=I1, S1=S1, BAR=BAR, st=st, ROW=ROW)


G1, g1, base = gate(Wt, head)
ok &= g1
d1, H1, I1, S1, BAR, st, ROW1 = (base[k] for k in ("d1", "H1", "I1", "S1", "BAR", "st", "ROW"))
del Wt, Wd, head
torch.cuda.empty_cache()
if a.gate_only:
    say("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)

# 2. world 2 in this process (each rank cuts the whole file) on the target's real taps — s1's dumps' first rounds: the
# synthetic taps of 1. are ill-conditioned for this drafter (the reference's own two legitimate attention roundings
# already differ 21–26 % in the final rows, node run 1), so TP2's other reduction order moves candidates there; on real
# taps the engine meets the independent reference at ~1e-2 (5.). Without the dumps: the synthetic comparison, said only.
REAL = ("short", "ko_short", "code", "doc_long", "image", "video")


def real_round(name):
    """s1's first DFlash-2 round of a prompt (or None): its tensors"""
    fn = os.path.join(a.real, f"{name}.draft.safetensors")
    if not os.path.exists(fn):
        return None
    with safe_open(fn, "pt", device="cuda") as f:
        return {k: f.get_tensor(k) for k in ("r0.cpos", "r0.aux", "r0.out", "r0.cand", "r0.unary", "r0.scores",
                                             "r0.drafts", "r0.verify", "rounds.pos", "rounds.anchor",
                                             "rounds.accepted", "d0.kc", "d0.vc")}


def walk_cmp(dA, iA, sA, dB, iB, sB, anc):
    """B's walk against A's (draft t's candidates iA / iB [15][16], scores sA / sB [15][16][16]): the matched scores'
    max |Δ| (same predecessor token, same candidate id) along the shared prefix and the first difference (t, A's pick
    − B's pick in A's row: ≥ 0) — or None"""
    dS, prev, pa_, pb_ = 0.0, anc, {}, {}
    for t in range(ND):
        ca = {int(x): i for i, x in enumerate(iA[t].tolist())}
        cb = {int(x): i for i, x in enumerate(iB[t].tolist())}
        pa = 0 if t == 0 else pa_.get(prev, -1)
        pb = 0 if t == 0 else pb_.get(prev, -1)
        if pa >= 0 and pb >= 0:
            for tok in set(ca) & set(cb):
                dS = max(dS, abs(float(sA[t, pa, ca[tok]]) - float(sB[t, pb, cb[tok]])))
        if dA[t] != dB[t]:
            gap = float(sA[t, pa, ca[dA[t]]]) - float(sA[t, pa, ca[dB[t]]]) if pa >= 0 and dB[t] in ca else math.inf
            return dS, (t, gap, float(sA[t, pa, ca[dA[t]]]) if pa >= 0 else 0.0)
        pa_, pb_, prev = ca, cb, dA[t]
    return dS, None


G2 = LM.make(a.draft, 2, False, 4, CROWS, embed, hc, hs, float(hg))
_, ROW2, _, VP2, gib2, buf2, _ = LM.info(G2)
rr = [(n_, real_round(n_)) for n_ in REAL[:4]]
rr = [(n_, t_) for n_, t_ in rr if t_ is not None]
if rr:
    sq2 = []
    for k, (n_, T2) in enumerate(rr):
        cp = T2["r0.cpos"].long().tolist()
        for G in (G1, G2):
            LM.ctx(G, T2["r0.aux"].bfloat16().contiguous(), cp, [k] * len(cp))
        sq2.append((k, int(T2["rounds.pos"][0]), int(T2["rounds.anchor"][0]), 0.0, 0, 1.0, 0.0, 7))
    w1 = LM.draft(G1, sq2, False, MAXPOS)[0][0]
    h1w, i1w, s1w = LM.hrows(G1, 0, len(sq2) * B16), LM.cands(G1, 0)[0].long(), LM.scores(G1, 0).clone()
    o2 = LM.draft(G2, sq2, False, MAXPOS)
    rk_same = all(o2[r][0] == o2[0][0] for r in range(2))
    d2 = o2[0][0]
    h2w, i2w, s2w = LM.hrows(G2, 0, len(sq2) * B16), LM.cands(G2, 0)[0].long(), LM.scores(G2, 0)
    bad2, ds2, same2, err2 = 0, 0.0, 0, 0.0
    for k in range(len(sq2)):
        rows, srows = slice(k * B16 + 1, (k + 1) * B16), slice(k * ND, (k + 1) * ND)
        dS, div = walk_cmp(w1[k], i1w[rows], s1w[srows], d2[k], i2w[rows], s2w[srows], sq2[k][2])
        ds2 = max(ds2, dS)
        err2 = max(err2, rel(h2w[k * B16:(k + 1) * B16], h1w[k * B16:(k + 1) * B16]))
        same2 += div is None
        bad2 += int(div is not None and div[1] > 2 * dS + ulp(div[2]))
    g2_ = rk_same and bad2 == 0 and err2 < 5e-2
    say(f"2. world 2 (2 ranks, each cutting the whole file, stand-in collectives) on the real taps of "
        f"{', '.join(n_ for n_, _ in rr)}: {gib2:.2f} GiB a rank · buffers {buf2:.3f} GiB · cache row {ROW2} B · ranks "
        f"agree {rk_same} · drafts == world 1's {same2}/{len(sq2)}, the others off a near-tie: {bad2 == 0} · final rows rel "
        f"vs world 1 {err2:.2e} (bar 5e-2: TP2's reduction order) · matched S max |Δ| {ds2:.4f} → {'PASS' if g2_ else 'FAIL'}")
else:
    fill(G2, LENS[:4], TAPS[:4])
    o2 = LM.draft(G2, seqs(range(4)), False, MAXPOS)
    rk_same = all(o2[r][0] == o2[0][0] for r in range(2))
    g2_ = rk_same
    say(f"2. world 2 (no dumps at {a.real}: synthetic taps, ill-conditioned — ranks agree only): {gib2:.2f} GiB a rank · "
        f"ranks agree {rk_same} · final rows rel vs world 1 {rel(LM.hrows(G2, 0, 4 * B16), H1):.2e} (said) → "
        f"{'PASS' if g2_ else 'FAIL'}")
ok &= g2_


# 3. batch invariance and the new paths (world 1)
def call(h, idx, temp=0.0, lens=None):
    d, q = LM.draft(h, seqs(idx, temp, lens), False, MAXPOS)[0]
    return d, LM.hrows(h, 0, len(idx) * B16), LM.scores(h, 0).clone(), LM.cands(h, 0)[0].long(), q


bi, qok, b8, lok, gv = True, True, True, True, True
for temp in (0.0, 1.0):
    dB, hB, sB, iB, _ = call(G1, range(4), temp)
    if temp:  # the q row kept for the accept: S at the predecessor the walk took, at the 16 ids, −inf elsewhere
        for b in range(4):
            p = 0
            for t in range(ND):
                ids_t = iB[ixc(b, t)]
                c = where(ids_t, dB[b][t])
                want = torch.full((V,), float("-inf"), device="cuda")
                want[ids_t] = sB[ix(b, t)][p]
                qok &= c >= 0 and same(LM.qrow(G1, 0, b, t), want)
                p = max(c, 0)
    da, ha, sa, _, _ = call(G1, [0], temp)
    bi &= da[0] == dB[0] and same(ha, hB[:B16]) and same(seq_S(sa, 0), seq_S(sB, 0))
    # 8 sequences in one call (128 block rows: Init::max_rows) == calls of 4 + 4
    d8, h8, s8, _, _ = call(G1, range(8), temp)
    dl, hl, sl, _, _ = call(G1, range(4, 8), temp)
    b8 &= d8 == dB + dl and same(h8, torch.cat([hB, hl])) and all(
        same(seq_S(s8, k), seq_S(sB, k)) for k in range(4)) and all(same(seq_S(s8, 4 + k), seq_S(sl, k)) for k in range(4))
    # Switches::lengths (P684 + P809 as the model wires them): every draft kept, the same drafts, greedy q = softmax(S
    # at T 1) at the pick; drawn q = the draw's own
    LM.set_sw(G1, False, False, False, False, True, True)
    dL, _, sL, iL, qL = call(G1, range(4), temp)
    LM.set_sw(G1, False, False, False, False, False, False)
    lok &= dL == dB and all(len(x) == ND for x in dL)
    if not temp:
        for b in range(4):
            p = 0
            for t in range(ND):
                ids_t = iL[ixc(b, t)]
                c = where(ids_t, dL[b][t])
                pr = torch.softmax(sL[ix(b, t)][p].double(), -1)[c]
                lok &= c >= 0 and abs(float(pr) - qL[b][t]) <= 1e-5 * max(1.0, float(pr))
                p = max(c, 0)
    say(f"3. T {temp}: sequence 0 alone == in 4: {bi} · 8 in one call == 4 + 4: {b8} · lengths: {lok}"
        + (f" · q rows == the S rows drawn from: {qok}" if temp else ""))
# graph + PDL + pinned ctx == eager (a key's eager, capture, replay), also far anchors (one window bucket)
FAR = [8192, 20000]
far_taps = (torch.randn(CROWS, D.NT * H, device="cuda") * 2.0).bfloat16().contiguous()
for temp in (0.0, 1.0):
    for idx in (range(4), [2]):
        LM.set_sw(G1, False, False, False, False, False, False)
        d0, h0, s0, _, _ = call(G1, idx, temp)
        LM.set_sw(G1, True, True, False, True, False, False)
        for _ in range(3):  # eager, capture, replay
            dg, hg_, sg, _, _ = call(G1, idx, temp)
            gv &= dg == d0 and same(hg_, h0) and all(same(seq_S(sg, k), seq_S(s0, k)) for k in range(len(idx)))
    for P in FAR:  # slot 7 at a far anchor: its last 2240 context rows
        LM.set_sw(G1, False, False, False, False, False, False)
        LM.ctx(G1, far_taps, list(range(P - CROWS, P)), [7] * CROWS)
        lens = list(LENS)
        lens[7] = P
        d0, h0, s0, _, _ = call(G1, [7], temp, lens)
        LM.set_sw(G1, True, True, False, True, False, False)
        for _ in range(2):
            dg, hg_, sg, _, _ = call(G1, [7], temp, lens)
            gv &= dg == d0 and same(hg_, h0) and same(seq_S(sg, 0), seq_S(s0, 0))
LM.set_sw(G1, False, False, False, False, False, False)
g3 = bi and qok and b8 and lok and gv
ok &= g3
say(f"3. batch invariance (sequence 0 alone == in 4, greedy and drawn): {bi} · q rows: {qok} · 8 in one call (128 "
    f"rows) == 4 + 4: {b8} · Switches::lengths (15 drafts, same drafts, greedy q = softmax at T 1): {lok} · graph + PDL "
    f"+ pinned ctx == eager (also anchors {FAR}): {gv} → {'PASS' if g3 else 'FAIL'}")
torch.cuda.empty_cache()

# 5. the target's real taps: s1's first DFlash-2 round of each prompt (the dumps' drafter K / V bf16, as the ring)
if os.path.isdir(a.real):
    g5, n5 = True, 0
    for slot, name in enumerate(("short", "ko_short", "code", "doc_long", "image", "video")):
        fn = os.path.join(a.real, f"{name}.draft.safetensors")
        if not os.path.exists(fn):
            continue
        with safe_open(fn, "pt", device="cuda") as f:
            T = {k: f.get_tensor(k) for k in ("r0.cpos", "r0.aux", "r0.out", "r0.cand", "r0.unary", "r0.scores",
                                              "r0.drafts", "r0.verify", "rounds.pos", "rounds.anchor",
                                              "rounds.accepted", "d0.kc", "d0.vc")}
        cpos = T["r0.cpos"].long().tolist()
        P, anc = int(T["rounds.pos"][0]), int(T["rounds.anchor"][0])
        assert cpos[-1] == P - 1 and len(cpos) <= CROWS, (name, cpos[-1], P)
        LM.ctx(G1, T["r0.aux"].bfloat16().contiguous(), cpos, [slot] * len(cpos))
        d, _ = LM.draft(G1, [(slot, P, anc, 0.0, 0, 1.0, 0.0, 7)], False, MAXPOS)[0]
        d = d[0]
        he = LM.hrows(G1, 0, B16).float()
        ie, xe = LM.cands(G1, 0)
        ie, xe = ie.long()[1:], xe[1:]          # block rows 1 … 15
        se = LM.scores(G1, 0)                  # [15][16][16] (one sequence)
        rd, rv = T["r0.drafts"].long().tolist(), T["r0.verify"].long().tolist()
        ri, ru, rs = T["r0.cand"].long(), T["r0.unary"].float(), T["r0.scores"].float()
        # matched scores (same predecessor token, same candidate id) along the shared prefix, unary at common ids
        dS, du, div, prev, ce_prev, cr_prev = 0.0, 0.0, None, anc, {}, {}
        for t in range(ND):
            ce = {int(x): i for i, x in enumerate(ie[t].tolist())}
            cr = {int(x): i for i, x in enumerate(ri[t].tolist())}
            pe = 0 if t == 0 else ce_prev.get(prev, -1)  # (the predecessor's slot among the previous step's candidates)
            pr = 0 if t == 0 else cr_prev.get(prev, -1)
            for tok in set(ce) & set(cr):
                du = max(du, abs(float(xe[t, ce[tok]]) - float(ru[t, cr[tok]])))
                if pe >= 0 and pr >= 0:
                    dS = max(dS, abs(float(se[t, pe, ce[tok]]) - float(rs[t, pr, cr[tok]])))
            if d[t] != rd[t]:
                div = (t, pr, cr)
                break
            ce_prev, cr_prev, prev = ce, cr, d[t]
        ok5 = True
        if div is not None:  # the first difference must sit at a near-tie of the reference's scores
            t, pr, cr = div
            ok5 = pr >= 0 and d[t] in cr and (float(rs[t, pr, cr[rd[t]]]) - float(rs[t, pr, cr[d[t]]])
                                               <= 2 * dS + ulp(rs[t, pr, cr[rd[t]]]))
        hr = rel(he, T["r0.out"])
        n = len(cpos)
        ke = LM.cache_rows(G1, 0, 0, slot, cpos[0], n)
        KBb = D.NKV * 128 * 2
        kk = ke[:, :KBb].contiguous().view(torch.bfloat16).float().view(-1, D.NKV, 128)
        vv = ke[:, KBb:].contiguous().view(torch.bfloat16).float().view(-1, D.NKV, 128)
        kr = rel(kk, T["d0.kc"]), rel(vv, T["d0.vc"])
        common = div[0] if div is not None else ND
        acc_e = 0
        while acc_e < common and d[acc_e] == rv[acc_e]:
            acc_e += 1
        acc_r = int(T["rounds.accepted"][0])
        okp = ok5 and hr < 0.1 and max(kr) < 2e-2
        g5 &= okp
        n5 += 1
        say(f"5. {name} (context {n}, anchor {anc} at {P}): drafts == the reference's "
            f"{'all 15' if div is None else f'first {div[0]}'} · first round accepted {acc_e} (reference {acc_r}) · "
            f"final rows rel {hr:.2e} · unary max |Δ| {du:.3f} · matched S max |Δ| {dS:.3f} · layer 0 context K / V rel "
            f"{kr[0]:.1e} / {kr[1]:.1e} → {'PASS' if okp else 'FAIL'}")
    ok &= g5 and n5 > 0
    say(f"5. real taps (s1's dumps, {n5} prompts): {'PASS' if g5 and n5 else 'FAIL'}")
else:
    say(f"5. real taps: {a.real} missing — skipped")

# 4. ms
if not a.no_time:
    N8 = 8192
    t8 = (torch.randn(CROWS, D.NT * H, device="cuda") * 2.0).bfloat16().contiguous()
    # (the floors: floor_block / floor_ctx above)
    def time_group(h, W, Bs, rowb, tag, ctx_rows=True):
        LM.set_sw(h, True, True, False, True, False, False)
        for b in range(max(Bs)):
            LM.ctx(h, t8, list(range(N8 - CROWS, N8)), [b] * CROWS)
        sq = lambda idx, temp: [(b, N8, LAST[b % len(LAST)], temp, 0, 0.95 if temp else 1.0, 0.0, 99 + b)  # noqa: E731
                                for b in idx]
        for B in Bs:
            ms = {temp: statistics.median(LM.time_draft(h, sq(range(B), temp), 8, MAXPOS)) for temp in (0.0, 1.0)}
            fg, mb = floor_block(W, B, False, rowb)
            fd, _ = floor_block(W, B, True, rowb)
            say(f"4. {tag} B {B} ({B * B16} rows): block greedy {ms[0.0]:.2f} ms (floor {fg:.2f}, ratio "
                f"{ms[0.0] / fg:.2f}) · drawn {ms[1.0]:.2f} ms (floor {fd:.2f}, ratio {ms[1.0] / fd:.2f}) · {mb:.0f} MB")
        for rows in ((16, 64, 256, 2176) if ctx_rows else ()):
            nb = max(1, min(max(Bs), rows // B16)) if rows < 2176 else 1
            per_s = rows // nb
            pos = [N8 + j for _ in range(nb) for j in range(per_s)]
            slot = [b for b in range(nb) for _ in range(per_s)]
            m = statistics.median(LM.time_ctx(h, t8[:nb * per_s].contiguous(), pos, slot, 8))
            say(f"4. {tag} context rows {nb * per_s} ({nb} sequences): {m:.3f} ms (floor {floor_ctx(W, nb * per_s, rowb):.3f})")
        LM.set_sw(h, False, False, False, False, False, False)

    time_group(G1, 1, (1, 4, 8), ROW1, "world 1")
    del G2
    GT = LM.make(a.draft, 2, True, 16, CROWS, embed, hc, hs, float(hg))
    _, ROWT, _, _, gibT, bufT, _ = LM.info(GT)
    say(f"4. rank 0 of world 2 alone (16 slots: 256 rows a call): {gibT:.2f} GiB · buffers {bufT:.3f} GiB")
    time_group(GT, 2, (1, 4, 16), ROWT, "world 2 rank 0")
say("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
