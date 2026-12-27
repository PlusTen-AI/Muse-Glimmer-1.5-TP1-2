#!/usr/bin/env python3
"""gate.py — the correctness gate of Muse Glimmer 1.5: the engine (TP2, both ranks — or one GPU at world 1) against the
reference forward (tools/ref/mg15_ref.py in torch, --tp 1, --kv fp8 | nvfp4 | bf16 (the global layers' KV); its dumps
<ref>/<name>.safetensors, .gen.safetensors, .draft.safetensors, .vision.safetensors). Mistral 5 Nano's gate with
Glimmer's dump keys. Run through tools/tp2.sh (it appends --rank and --head-ip):
  tools/tp2.sh gate python3 /work/src/engine/tests/gate.py --ref /work/ref/s1 --prompts engine/tests/gate_prompts.json
World 1 (one GPU): MG15_WORLD=1 (ext.run_world) and --rank 0, no --head-ip:
  MG15_WORLD=1 python3 engine/tests/gate.py --rank 0 --ref /work/ref/s1 --table /work/ref/s1/table-w1.tsv
The KV form is the engine's [model] kv_dtype (MG15_MODEL_KV_DTYPE: fp8 default | nvfp4 | bf16 — the global layers'
rows; the window layers' and the drafter's bf16 every way) — the reference dir must be the same form (<ref> fp8,
<ref>/kv-nvfp4 nvfp4, <ref>/kv-bf16 bf16). The dumps are --tp 1: at world 2 the engine's o_proj / down partials
round per rank (the reference's --tp 2 form) — judged by the same columns, not bitwise.
Step kinds as the server's: every prompt step a prefill step, every decode step a decode step. Per prompt:
  A. the prompt as prefill: one step (≤ 4096 tokens) or chunks of --chunk, taps at the dump's rows (pos_sel): per layer
     L<l>.a / .y / .h1 / .m / .z / .h (relative L2), embed_raw / embed / hN; logits at the dump's logit rows (pos_lg):
     top-1 agreement, KL(ref ‖ engine), max |Δ|; the prompt's next-token NLL (text next tokens), engine and reference
     side by side (a bug makes the engine systematically worse; rounding noise does not). Media prompts: the
     reference's vision rows (.vision.safetensors "out") given to the tower's rank as the step's media rows (the
     assembly's part: the rows replace h after embed_norm; world 2: rank 1's zeros) — the tower itself: glim-s2e
  B. the same prompt through the caches: prefill chunks of 1000, the rest less 32 as one, the last 32 positions one
     decode step each — logits against the reference and against A (prefill- and decode-kind attention differ in the
     last bits: one pass vs chunk partials — judged by the reference columns)
  G. plain greedy decoding from the prompt's end for the reference's N tokens: the tokens (first difference) and each
     decode step's logits against .gen.safetensors; and the prompt's last row as one prefill step without taps (at
     world 2 with ≥ 2048 rows: the lanes plan, P260 / P261) against A's eager row: bitwise, or the gate fails
  C. a draft round at row T − 1 (bonus = the engine's argmax there): drafts against the reference's first round (same
     bonus: r0.drafts; the reference's selector near-ties may part them — said, not failed)
  D. greedy draft rounds from the prompt's end against plain greedy decoding (the same 33 tokens: identical or the gate
     fails), draft acceptance
The rank that finds the dumps compares and writes <ref>/gate-<name><tag>.txt (the other needs --prompts only)."""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import iface  # noqa: E402  # (server/, on the path through ext)
import pf_rule  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--prompts", default="", help="prompts.json (default <ref>/prompts.json): every rank needs it")
ap.add_argument("--names", default="short,ko_short,code,image,video,doc_long")
ap.add_argument("--model", default="/models")
TABLE = "/work/cache/table.tsv"
ap.add_argument("--table", default=TABLE, help="world ≠ 2, left at this default: this rank's table (ext.rank_table)")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default="", help="the head's address (world 2; world 1 has no bootstrap)")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--chunk", type=int, default=8192, help="A: prefill rows a step for prompts over 4096 tokens")
ap.add_argument("--tag", default="", help="suffix of the summary files")
ap.add_argument("--no-draft", action="store_true", help="no drafter at init: D without drafts, no C")
ap.add_argument("--gen", type=int, default=16, help="G: greedy tokens after the first (the reference's --decode)")
a = ap.parse_args()
WORLD, LINKS = ext.run_world()  # (MG15_WORLD=1: one GPU; else the pair)
if WORLD not in (1, 2) or (WORLD == 2 and not a.head_ip):
    raise SystemExit(f"[gate] world {WORLD}: 2 needs --head-ip (tools/tp2.sh), 1 runs alone (MG15_WORLD=1)")
if WORLD != 2 and a.table == TABLE:
    a.table = ext.rank_table(a.model, a.rank, WORLD, "gate")
R0 = a.rank == 0
PF = pf_rule.names()
ONE = 4096
LAYERS = 52
TAPS = ("a", "y", "h1", "m", "z", "h")
MEDIA = (200092, 200091)  # <|patch|>, <|video|>: rows the vision tower's rows replace


def sel_positions(T, extra=()):
    """the rows the reference saves (tools/ref/mg15_ref.py sel_positions; the dump's pos_sel is checked against it)"""
    if T <= 160:
        return list(range(T))
    return sorted(set(range(16)) | set(range(0, T, 64)) | set(range(T - 32, T)) | {x for x in extra if 0 <= x < T})


def lg_positions(T):
    return sorted(set(range(max(0, T - 32), T)) | set(range(0, T, 256)))


def media_rows(ids):
    return [i for i, t in enumerate(ids) if t in MEDIA]


t0 = time.time()
prompts = json.load(open(a.prompts or os.path.join(a.ref, "prompts.json")))
names = [n for n in a.names.split(",") if n in prompts]
have = {n: os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in names}
CMP = any(have.values())


def say(*x):
    if CMP or R0:
        print(*x, flush=True)


for n in a.names.split(","):
    if n not in prompts:
        say(f"[gate] {n}: not in prompts.json")
# the tower's rank (rank 0: the table's own:0) feeds the reference's vision rows of every media prompt — whether or not it
# holds the prompt's dumps (the comparing rank may be another). Checked here, before init: a rank stopping inside a
# prompt would leave the other ranks waiting in its next collective.
if R0:
    miss = [n for n in names if media_rows(prompts[n]) and
            not os.path.exists(os.path.join(a.ref, f"{n}.vision.safetensors"))]
    if miss:
        raise SystemExit(f"[gate] rank 0 (the tower's) has no reference vision rows for {', '.join(miss)} "
                         f"(<ref>/<name>.vision.safetensors) — copy them beside its prompts.json")


def steps_of(T):
    n = T if T <= ONE else a.chunk
    return [(c0, min(T, c0 + n)) for c0 in range(0, T, n)]


def rows_in(sel, c0, c1):
    return [p - c0 for p in sel if c0 <= p < c1]


Tmax = max([len(prompts[n]) for n in names] + [1])
ctx = -(-(Tmax + 128) // 1024) * 1024
max_rows = ONE if Tmax <= ONE else max(ONE, a.chunk)
LR = max([512] + [len(rows_in(lg_positions(len(prompts[n])), c0, c1)) for n in names
                  for c0, c1 in steps_of(len(prompts[n]))])
LR = -(-LR // 64) * 64
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
import model as M  # noqa: E402  # (server/model.py)
DRAFT = bool(M.DRAFTS) and not a.no_draft
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=DRAFT, world=WORLD,
                   links=LINKS)
facts = E.init(cfg)
ext.after_init(E, M, draft=DRAFT)
DRAFTS = facts.get("drafts", 0)
say(f"[gate] world {WORLD} · ctx {ctx} · max rows {max_rows} · logit rows {LR} · kv {cfg['extra'].get('kv_dtype')} · "
    f"drafts {DRAFTS} · prefill-rule patches {PF or 'none'}")
VIS = {}  # name → the reference's vision rows [n][6656] (the comparing rank's; the tower's rank feeds them)


def feed(name, ids, c0, c1):
    """before a prefill step of rows [c0, c1): the media rows in it (the server's feed: staging rows in prompt order)"""
    mp = media_rows(ids)
    rows = [p for p in mp if c0 <= p < c1]
    if not rows:
        return
    k0 = mp.index(rows[0])
    if VIS.get(name) is not None:
        E.vision_put(VIS[name][k0:k0 + len(rows)])
    elif E.vision_here():
        raise SystemExit(f"[gate] {name}: the tower's rank has no reference vision rows (<ref>/{name}.vision.safetensors)")
    E.set_input_embeds([p - c0 for p in rows])


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def logit_stats(lg, ref_lg):
    """top-1 agreement, KL(ref ‖ lg) mean / max, max |Δ|"""
    lp, lq = torch.log_softmax(ref_lg.float(), -1), torch.log_softmax(lg.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (lg.argmax(-1) == ref_lg.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg - ref_lg).abs().max().item()


def nll_stats(lg, ref_lg, nxt):
    lp, lq = torch.log_softmax(ref_lg.float(), -1), torch.log_softmax(lg.float(), -1)
    t = torch.tensor(nxt, device=lg.device)[:, None]
    conf = lp.max(-1).values.exp() >= 0.5
    agree = (lg.argmax(-1) == ref_lg.argmax(-1))[conf].float()
    return (-lq.gather(1, t).mean().item(), -lp.gather(1, t).mean().item(), agree.mean().item() if conf.any() else
            float("nan"), int(conf.sum()))


def read_A(name, ids, sel, plg):
    """the prompt as prefill steps, taps at sel and logits at plg → (logits [Q, V], taps {key: [P, …]}, s)"""
    T = len(ids)
    E.reset(0)
    lgs, tps = [], []
    t = time.time()
    for c0, c1 in steps_of(T):
        rows = rows_in(sel, c0, c1)
        lrows = rows_in(plg, c0, c1)
        E.set_taps(rows)
        feed(name, ids, c0, c1)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False, lrows or [c1 - c0 - 1])
        if lrows:
            lgs.append(lg[:len(lrows)])
        if rows:
            tps.append(E.taps())
    torch.cuda.synchronize()
    dt = time.time() - t
    E.set_taps([])
    taps = {k: torch.cat([d[k] for d in tps]) for k in tps[0]} if tps and tps[0] else {}
    return torch.cat(lgs), taps, dt


def read_B(name, ids):
    """prefill in chunks of 1000 (the rest less 32 as one), then the last 32 positions as decode steps"""
    T = len(ids)
    E.reset(0)
    tail = min(32, T - 1)
    cut = T - tail
    pos = 0
    t = time.time()
    while pos < cut:
        n = min(1000, cut - pos)
        feed(name, ids, pos, pos + n)
        E.fill(iface.PROMPT, ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], [])
        pos += n
    outs = [E.step(iface.DECODE, [ids[p]], [p], [0], [0, 1], False)[0] for p in range(cut, T)]
    torch.cuda.synchronize()
    return torch.stack(outs), cut, time.time() - t


def layer_lines(taps, D):
    """one line a layer: every tap both sides have (relative L2); the worst of each over the layers"""
    out, worst = [], {}
    for k in ("embed_raw", "embed"):
        if k in taps and k in D:
            r = rel(taps[k], D[k])
            out.append(f"  {k} {r:.2e}")
            worst[k] = r
    for l in range(LAYERS):
        parts = []
        for k in TAPS:
            key = f"L{l}.{k}"
            if key in taps and key in D:
                r = rel(taps[key], D[key])
                parts.append(f"{k} {r:.1e}")
                worst[k] = max(worst.get(k, 0.0), r)
        if parts:
            out.append(f"  L{l:02d} " + " · ".join(parts))
    if "hN" in taps and "hN" in D:
        worst["hN"] = rel(taps["hN"], D["hN"])
        out.append(f"  hN {worst['hN']:.2e}")
    if worst:
        out.append("  worst: " + " · ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    return out


def prefill_last(name, ids):
    E.reset(0)
    lg = None
    for c0, c1 in steps_of(len(ids)):
        feed(name, ids, c0, c1)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False)
    return lg


def nll_N(name, ids):
    """the prompt's next-token NLL and top-1 over every text next token (the reference's own figure: mg15_ref.py run,
    meta.json results) — prefill steps of ≤ LR rows with every row's logits (prefill-kind attention is chunk-invariant:
    the same rows as A's one step)"""
    T, mm = len(ids), set(media_rows(ids))
    E.reset(0)
    nl, hit, n = 0.0, 0, 0
    for c0 in range(0, T, LR):
        c1 = min(T, c0 + LR)
        feed(name, ids, c0, c1)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False, list(range(c1 - c0)))
        k = [i for i in range(c1 - c0) if c0 + i + 1 < T and (c0 + i + 1) not in mm]
        if k:
            t = torch.tensor([ids[c0 + i + 1] for i in k], device=lg.device)
            lp = torch.log_softmax(lg[k].float(), -1)
            nl += -lp.gather(1, t[:, None]).sum().item()
            hit += int((lp.argmax(-1) == t).sum())
            n += len(k)
        del lg
    E.reset(0)
    return nl / max(1, n), hit / max(1, n), n


REF_META = {}
if os.path.exists(os.path.join(a.ref, "meta.json")):
    REF_META = json.load(open(os.path.join(a.ref, "meta.json"))).get("results", {})


def one_pass(name, ids, sel, plg, D):
    T = len(ids)
    L = []
    lg, taps, dt = read_A(name, ids, sel, plg)
    L.append(f"A: {T} tokens as {len(steps_of(T))} prefill step(s) · {dt:.2f} s")
    say(f"[gate] {name}: {L[-1]}")
    ok = True
    if D is not None:
        L += layer_lines(taps, D)
        top1, kl, klmax, dmax = logit_stats(lg, D["logits"])
        L.append(f"A logits at {len(plg)} positions: top-1 agree {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · "
                 f"max |Δ| {dmax:.3f}")
        mm = set(media_rows(ids))
        k = [i for i, p in enumerate(plg) if p + 1 < T and (p + 1) not in mm]
        if k:
            ne, nr, ca, nc = nll_stats(lg[k], D["logits"][k], [ids[plg[i] + 1] for i in k])
            judge = ne - nr <= max(0.05, 0.01 * nr) and (nc == 0 or ca >= 0.97)
            L.append(f"A prompt next-token NLL at {len(k)} positions: engine {ne:.3f} · reference {nr:.3f} · top-1 agree "
                     f"where the reference is sure {ca:.3f} ({nc} positions) · {'PASS' if judge else 'CHECK'} (NLL rise ≤ "
                     f"max(0.05, 1 % of the reference's), sure top-1 ≥ 0.97)")
    del taps
    ne, te, n = nll_N(name, ids)  # (every rank: the steps pair with the other ranks')
    if D is not None and name in REF_META:
        nr, tr = REF_META[name]["nll"], REF_META[name]["top1"]
        judge = ne - nr <= max(0.05, 0.01 * nr)
        L.append(f"N whole prompt, {n} text next tokens: NLL engine {ne:.3f} · reference {nr:.3f} · top-1 engine {te:.3f} · "
                 f"reference {tr:.3f} · {'PASS' if judge else 'CHECK'} (NLL rise ≤ max(0.05, 1 % of the reference's))")
        say(f"[gate] {name}: {L[-1]}")
    lgB, cut, dtb = read_B(name, ids)
    idx = [plg.index(p) for p in range(cut, T) if p in plg]
    rB = [p - cut for p in range(cut, T) if p in plg]
    dA = (lgB[rB] - lg[idx]).abs().max().item()
    line = (f"B cached path (chunks of 1000, then {T - cut} decode steps, {dtb:.1f} s): against A max |Δ| {dA:.3g} · "
            f"KL {logit_stats(lgB[rB], lg[idx])[1]:.2e} (prefill- and decode-kind attention differ in the last bits)")
    if D is not None:
        top1, kl, klmax, dmax = logit_stats(lgB[rB], D["logits"][idx])
        line += f" · against the reference top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e} · max |Δ| {dmax:.3f}"
    L.append(line)
    say(f"[gate] {name}: {L[-1]}")
    # the last row as one prefill step without taps (world 2, ≥ 2048 rows: lanes + SP) against A's eager row
    lgL = prefill_last(name, ids)[-1]
    eager = lg[plg.index(T - 1)]
    bits = torch.equal(lgL.view(torch.int32), eager.view(torch.int32))
    L.append(f"L last row without taps ({E.info()}) vs A's eager row: bitwise {bits}" + ("" if bits else " — FAIL"))
    say(f"[gate] {name}: {L[-1]}")
    ok &= bits
    E.reset(0)
    return ok, L


def greedy_G(name, ids):
    """plain greedy decoding against the reference's .gen.safetensors → lines. Every rank makes the same steps."""
    f = os.path.join(a.ref, f"{name}.gen.safetensors")
    G = load_file(f, device="cuda") if os.path.exists(f) else None
    ref = G["gen_ids"].tolist() if G is not None else [-1] * (a.gen + 1)
    T, N = len(ids), a.gen
    if len(ref) - 1 != N:
        raise SystemExit(f"[gate] {name}: the reference has {len(ref) - 1} greedy tokens, --gen {N}")
    lg = prefill_last(name, ids)
    toks, lgs = [int(lg[-1].argmax())], []
    for i in range(N):
        lg = E.step(iface.DECODE, [toks[-1]], [T + i], [0], [0, 1], False)
        lgs.append(lg[0])
        toks.append(int(lg[0].argmax()))
    first = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), None)
    n = N if first is None else max(0, first)
    line = (f"G greedy {N + 1} tokens: {'identical to the reference' if first is None else f'first difference at {first}'}"
            f" · engine {toks[:12]}… · reference {ref[:12]}…")
    if n:
        top1, kl, klmax, dmax = logit_stats(torch.stack(lgs[:n]), G["gen_logits"][:n])
        line += f" · decode logits of the {n} same-input steps: top-1 {top1:.3f} · KL mean {kl:.2e} max {klmax:.2e}"
    E.reset(0)
    return [line] if G is not None else []


def draft_C(name, ids):
    T = len(ids)
    bonus = int(prefill_last(name, ids)[-1].argmax())
    dr, qp = E.draft_at(0, bonus, T, DRAFTS)
    dr = list(dr)
    line = f"C draft round at row {T - 1}: bonus {bonus} · drafts {dr}"
    fd = os.path.join(a.ref, f"{name}.draft.safetensors")
    fg = os.path.join(a.ref, f"{name}.gen.safetensors")
    if os.path.exists(fd) and os.path.exists(fg):
        F = load_file(fd)
        rb = int(load_file(fg)["gen_ids"][0])
        rd = F["r0.drafts"].tolist()
        n = 0
        while n < min(len(dr), len(rd)) and dr[n] == rd[n]:
            n += 1
        line += (f" vs reference {rd} (first {n} equal)" if rb == bonus else
                 f" · (reference bonus {rb}: not comparable)")
    E.reset(0)
    return [line]


def draft_D(name, ids):
    T, N = len(ids), 32
    lg = prefill_last(name, ids)
    plain, t = [], int(lg[-1].argmax())
    for i in range(N):
        plain.append(t)
        t = int(E.step(iface.DECODE, [t], [T + i], [0], [0, 1], False)[0].argmax())
    plain.append(t)
    prefill_last(name, ids)
    E.spec_stats(True)
    spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    rounds = 0
    while len(spec) < N + 1:
        spec += E.spec_round([0], True, [])[0]
        rounds += 1
    st = E.spec_stats(True)
    same = spec[:N + 1] == plain
    line = (f"D greedy draft rounds from the prompt end: {rounds} rounds, {len(spec)} tokens, identical to plain greedy "
            f"decoding {same}{'' if same else ' — FAIL'} · draft acceptance "
            f"{st['accepted'] / max(1, st['verified']):.3f} · {st['emitted'] / max(1, st['rounds']):.2f} tokens a round")
    E.reset(0)
    return same, [line]


summary, all_ok = [], True
for name in names:
    ids = prompts[name]
    T = len(ids)
    mp = media_rows(ids)
    sel = sel_positions(T, [min(mp), max(mp)] if mp else ())
    plg = lg_positions(T)
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if have[name] else None
    if D is not None:
        assert D["ids"].tolist() == ids, f"{name}: the dump's ids are not prompts.json's"
        assert D["pos_sel"].tolist() == sel, f"{name}: the dump's rows are not sel_positions'"
        assert D["pos_lg"].tolist() == plg, f"{name}: the dump's logit rows are not lg_positions'"
    if mp and (D is not None or E.vision_here()):  # (the tower's rank feeds them, the comparing rank checks the count)
        fv = os.path.join(a.ref, f"{name}.vision.safetensors")
        if not os.path.exists(fv):
            raise SystemExit(f"[gate] {name}: {fv} missing (the media rows)")
        VIS[name] = load_file(fv, device="cuda")[f"{name}.out"].to(torch.bfloat16).contiguous()  # (mg15_vision_ref keys)
        assert VIS[name].shape[0] == len(mp), f"{name}: {VIS[name].shape[0]} vision rows, {len(mp)} media tokens"
    say(f"[gate] {name}: {T} tokens, {len(sel)} tap rows, {len(plg)} logit rows, {len(mp)} media rows")
    ok, lines = one_pass(name, ids, sel, plg, D)
    lines = [f"{name}: {T} tokens"] + lines + greedy_G(name, ids)
    if DRAFT and DRAFTS:
        lines += draft_C(name, ids)
    ok_d, dl = draft_D(name, ids)
    lines += dl
    ok &= ok_d
    all_ok &= ok
    for x in lines[-(len(dl) + (1 if DRAFT and DRAFTS else 0)):]:
        say(f"[gate] {name}: {x}")
    if D is not None:
        say("\n".join(lines))
        open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write("\n".join(lines) + "\n")
        summary.append(f"{name}: {'PASS' if ok else 'FAIL'}")
    VIS.pop(name, None)
    del D
    torch.cuda.empty_cache()
if summary and CMP:
    open(os.path.join(a.ref, f"gate-summary{a.tag}.txt"), "w").write("\n".join(summary) + "\n")
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s" + ("" if all_ok else " · FAILED (D: drafts vs plain greedy, or L: lanes vs eager)"))
sys.exit(0 if all_ok else 1)
