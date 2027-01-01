#!/usr/bin/env python3
"""binv_check.py — batch invariance of the served decode shapes (TP2 through tools/tp2.sh, or MG15_WORLD=1): a slot's
rows must give the same bits whatever other sequences share the step (CLAUDE.md §1; 2027-01-01 mg15-binv: a greedy
reply changed with a second request decoding beside it).
  V  verify steps: slot 0's n0 rows at its history alone, then with slot 1's n1 rows (both orders), three times each
     (eager, captured, replayed step graph) — slot 0's logit rows bitwise against its alone rows
  R  greedy draft rounds (spec_round, the served drafter + P813 trees): slot 0 alone for N tokens, then from the same
     prompt end with slot 1 decoding beside it (slot 1 from its own prompt end) — slot 0's tokens identical
  P  on the first differing V shape (eager): each listed patch switched off at run time, the shape again — which one
     makes slot 0's rows equal (a cause, not a fix)
Run: tools/tp2.sh binv python3 /work/src/engine/tests/binv_check.py"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import torch  # noqa: E402
import iface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default="")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--n0", default="1,2,5,9,16")
ap.add_argument("--n1", default="1,2,4,8,16,17,24,32,33,40,41,48,49,56,57,63")
ap.add_argument("--tokens", type=int, default=256, help="R: slot 0's greedy tokens")
ap.add_argument("--patches", default="")
ap.add_argument("--skip", default="", help="phases to skip: V, R, P, S")
ap.add_argument("--bodies", default="", help="T: the probe's request bodies (JSON list) — slot A prompt 7 with partners")
ap.add_argument("--q", action="store_true", help="Q (with --bodies): prompt 7's rows — plain decode steps against verify steps of other lengths, partners, taps of the first differing row")
ap.add_argument("--spatches", default="", help="S: patches switched off one at a time when slot 0 differs")
a = ap.parse_args()
WORLD, LINKS = ext.run_world()
if a.table == "/work/cache/table.tsv" and not os.path.exists(a.table):
    a.table = ext.rank_table(a.model, a.rank, WORLD, "binv")
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


pr = json.load(open(os.path.join(HERE, "gate_prompts.json")))
doc, code = pr["doc_long"], pr["code"]
P0 = doc + doc[1:]                  # ~9,950 tokens (the failing reply's prompt: 9,179)
P1 = code + doc[1:] + doc[200:3000]  # another text, ~7,960
CONT = doc[1:200]                   # continuation tokens for the verify rows
SRV = "S" not in a.skip or bool(a.bodies)  # (the served form: 16 slots, the pool, checkpoints)
ctx = 1048576 if SRV else 16384
SL = 16 if SRV else 4
t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import model as M  # noqa: E402
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, SL, ctx, 8192, 256, draft=True,
                   pool=SRV, world=WORLD, links=LINKS)
E.init(cfg)
ext.after_init(E, M, draft=True)
if SRV:  # (the server's: serve.toml memory_free_gib 20, kv_pool_gib 81 at world 2, warm; checkpoints 128)
    E.kv_pool_init(20.0, 81.0 if WORLD == 2 else 72.0, True)
    E.ckpt_init(128)
say(f"[binv] world {WORLD} · loaded {time.time() - t0:.0f} s · fitq_act {cfg['extra'].get('fitq_act')}")


def fill(slot, ids):
    E.reset(slot)
    T = len(ids)
    c0 = 0
    while T - c0 > 8192:
        E.fill(iface.PROMPT, ids[c0:c0 + 8192], list(range(c0, c0 + 8192)), [slot], [0, 8192], [ids[c0 + 8192]])
        c0 += 8192
    return E.step(iface.LAST, ids[c0:], list(range(c0, T)), [slot], [0, T - c0], False)


def h(t):
    return hashlib.sha1(t.contiguous().cpu().numpy().tobytes()).hexdigest()[:12]


def vrows(n, base):
    return [CONT[(base + i) % len(CONT)] for i in range(n)]


fill(0, P0)
fill(1, P1)
p0, p1 = E.history(0), E.history(1)
say(f"[binv] slot 0 at {p0}, slot 1 at {p1}")


def verify(parts):
    """parts: [(slot, n)] → {slot: [row hashes]}"""
    ids, pos, sl, ss = [], [], [], [0]
    for s, n in parts:
        b = E.history(s)
        ids += vrows(n, s * 37)
        pos += list(range(b, b + n))
        sl.append(s)
        ss.append(len(ids))
    lg = E.verify(ids, pos, sl, ss)
    out, r = {}, 0
    for s, n in parts:
        out[s] = [h(lg[r + i]) for i in range(n)]
        r += n
    return out


n0s = [int(x) for x in a.n0.split(",")]
n1s = [int(x) for x in a.n1.split(",")]
bad = []
if "V" not in a.skip:
    ref = {}
    for n0 in n0s:
        runs = [verify([(0, n0)])[0] for _ in range(3)]
        if not all(x == runs[0] for x in runs):
            say(f"[binv] V alone n0 {n0}: the three runs differ (eager / capture / replay)")
        ref[n0] = runs[0]
    nv = 0
    for n0 in n0s:
        for n1 in n1s:
            for order in ((0, 1), (1, 0)):
                parts = [(0, n0), (1, n1)] if order == (0, 1) else [(1, n1), (0, n0)]
                for k in range(3):
                    got = verify(parts)[0]
                    nv += 1
                    if got != ref[n0]:
                        first = next(i for i in range(n0) if got[i] != ref[n0][i])
                        bad.append((n0, n1, order, k, first))
    say(f"[binv] V {nv} verify steps · {len(bad)} differ from alone")
    for b in bad[:40]:
        say(f"[binv] V DIFF n0 {b[0]} n1 {b[1]} order {b[2]} run {b[3]} (0 eager, 1 capture, 2 replay): first row {b[4]}")

if "P" not in a.skip and bad:
    n0, n1, order, _, _ = bad[0]
    parts = [(0, n0), (1, n1)] if order == (0, 1) else [(1, n1), (0, n0)]
    E.patch("step_graph", False)
    e_ref, e_got = verify([(0, n0)])[0], verify(parts)[0]
    say(f"[binv] P shape n0 {n0} n1 {n1} order {order} eager: {'differs' if e_got != e_ref else 'EQUAL (graph only)'}")
    names = [x for x in a.patches.split(",") if x]
    for nm in names:
        E.patch(nm, False)
        r, g = verify([(0, n0)])[0], verify(parts)[0]
        E.patch(nm, True)
        say(f"[binv] P -{nm}: {'EQUAL' if r == g else 'differs'}{'' if r == e_ref else ' (alone bits changed)'}")
    E.patch("step_graph", True)

if "R" not in a.skip:
    N = a.tokens
    KS = [63, 31, 16, 8, 1, 48, 40, 57, 24, 0, 33, 12]  # slot 1's copied tokens a round (0: a drafter round for it)

    def first(slot):
        return E.spec_begin(slot, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)

    def decode(mode, lg):
        """slot 0's N greedy tokens — mode alone | draft (slot 1 drafting beside it) | copy (slot 1 verifying copies of
        KS tokens a round, the copy_shared round) → (tokens, {position: hash of the kept row that drew the next token})"""
        fill(0, P0)
        toks, rows = [first(0)], {}
        other = []
        if mode != "alone":
            fill(1, P1)
            other = [first(1)]
        rnd = 0
        while len(toks) < N:
            pos0 = E.spec_pos(0)
            live = [0] + ([1] if mode != "alone" and len(other) < N else [])
            caps = [N - len(toks) if s == 0 else N - len(other) for s in live]
            if mode == "copy" and len(live) > 1 and KS[rnd % len(KS)]:
                k = min(KS[rnd % len(KS)], caps[1] - 1) if caps[1] > 1 else 0
                c0 = 3000 + len(other)
                cp = [[], doc[c0:c0 + k]] if k > 0 else [[], []]
                out = E.spec_round_copy(live, True, caps, cp) if k > 0 else E.spec_round(live, True, caps)
            else:
                out = E.spec_round(live, True, caps)
            rnd += 1
            if lg:
                L = E.spec_logits()
                for j in range(len(out[0])):
                    rows[pos0 + j] = h(L[j])
            toks += out[0]
            if len(live) > 1:
                other += out[1]
        return toks[:N], rows

    for lg in (False, True):
        if lg:
            E.patch("dist_sample", False)  # (the verify's full rows in LOG: spec_logits — the same row bits)
        ta, ra = decode("alone", lg)
        for mode in ("draft", "copy"):
            tb, rb = decode(mode, lg)
            k = next((i for i in range(N) if tb[i] != ta[i]), None)
            msg = f"[binv] R{'-logits' if lg else ''} {mode}: slot 0's {N} greedy tokens {'identical' if k is None else f'DIFFER at token {k}'}"
            if lg:
                com = sorted(set(ra) & set(rb))
                d = [p for p in com if ra[p] != rb[p]]
                msg += f" · kept rows {len(com)} at common positions, {len(d)} differ" + (f" (first position {d[0]})" if d else "")
            else:
                d = []
            say(msg)
            if k is not None or d:
                bad.append(("R", mode, lg, k, d[:1]))
        if lg:
            E.patch("dist_sample", True)

if "S" not in a.skip:
    # the served path of the failing reply (2027-01-01 call trace): slot 0's prompt read cold once (LAST step to its end,
    # ckpt_save_at(len − 1) — server.checkpoint_last), its reply; then each request again: ckpt_restore at len − 1, the
    # 1-row LAST step, last_save, spec_begin, a round alone — and slot 1's prompt (read once, last_save) placed by
    # last_load + spec_begin (server.checkpoint_resend) decoding beside it
    N = a.tokens

    def caps(live, got):
        return [max(1, N - len(got[s])) for s in live]

    def cold(slot, ids, ck):
        E.reset(slot)
        T, c0 = len(ids), 0
        while T - c0 > 8192:
            E.fill(iface.PROMPT, ids[c0:c0 + 8192], list(range(c0, c0 + 8192)), [slot], [0, 8192], [ids[c0 + 8192]])
            c0 += 8192
        E.step(iface.LAST, ids[c0:], list(range(c0, T)), [slot], [0, T - c0], False)
        assert E.ckpt_save_at(slot, ck, T - 1), "ckpt_save_at"

    def again(slot, ids, ck, ck_last):
        T = len(ids)
        assert E.ckpt_restore(slot, ck) == T - 1, "ckpt_restore"
        E.step(iface.LAST, ids[T - 1:], [T - 1], [slot], [0, 1], False)
        E.last_save(slot, ck_last)
        return E.spec_begin(slot, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)

    def served(pair):
        got = {0: [again(0, P0, 0, 1)]}
        got[0] += E.spec_round([0], True, caps([0], got))[0]
        if pair:
            assert E.last_load(1, 3) == len(P1), "last_load"
            got[1] = [E.spec_begin(1, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        while len(got[0]) < N:
            live = [s for s in sorted(got) if len(got[s]) < N]
            out = E.spec_round(live, True, caps(live, got))
            for s, t in zip(live, out):
                got[s] += t
        return got[0][:N]

    cold(0, P0, 0)
    t = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    while len(t) < N:
        t += E.spec_round([0], True, caps([0], {0: t}))[0]
    cold(1, P1, 2)
    assert E.ckpt_restore(1, 2) == len(P1) - 1
    E.step(iface.LAST, P1[-1:], [len(P1) - 1], [1], [0, 1], False)
    assert E.last_save(1, 3), "last_save slot 1"
    ref0 = served(False)
    say(f"[binv] S slot 0 cold reply vs restored alone: {'same' if t[:N] == ref0 else 'DIFFER'}")
    pr_ = served(True)
    k = next((i for i in range(N) if pr_[i] != ref0[i]), None)
    say(f"[binv] S slot 0 restored, slot 1 by last_load beside it: {'identical' if k is None else f'DIFFER at token {k}'}")
    if k is not None:
        bad.append(("S", k))
        for nm in [x for x in a.spatches.split(",") if x]:
            E.patch(nm, False)
            r1, r2 = served(False), served(True)
            E.patch(nm, True)
            k2 = next((i for i in range(N) if r2[i] != r1[i]), None)
            say(f"[binv] S -{nm}: pair vs alone {'identical' if k2 is None else f'differ at {k2}'}"
                f"{'' if r1 == ref0 else ' (alone changed)'}")

if a.bodies:
    # T: the failing reply's own prompt (probe prompt 7, rendered as the server renders it) on the served path, with the
    # probe's prompts 6 and 0 as the partner (the server: P7 differs beside either), a few slot pairs
    import chat as CH  # noqa: E402  (server/chat.py)
    ch = ext.chat(a.model)
    bodies = json.load(open(a.bodies))

    def ids_of(b):
        th, lv = CH.thinking_mode(b)
        rd = ch.render(CH.normalize_messages(b["messages"]), None, th, lv, b.get("chat_template_kwargs"),
                       add_generation_prompt=True)
        return list(ch.encode_chat(rd))

    I = {i: ids_of(bodies[i]) for i in (7, 6, 0)}
    NT = {i: int(bodies[i]["max_tokens"]) for i in I}
    say(f"[binv] T prompt tokens · 7: {len(I[7])} · 6: {len(I[6])} · 0: {len(I[0])}")

    def cold_t(slot, ids, ck, n):
        E.reset(slot)
        T, c0 = len(ids), 0
        while T - c0 > 8192:
            E.fill(iface.PROMPT, ids[c0:c0 + 8192], list(range(c0, c0 + 8192)), [slot], [0, 8192], [ids[c0 + 8192]])
            c0 += 8192
        E.step(iface.LAST, ids[c0:], list(range(c0, T)), [slot], [0, T - c0], False)
        assert E.ckpt_save_at(slot, ck, T - 1), "ckpt_save_at"
        t = [E.spec_begin(slot, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        while len(t) < n:
            t += E.spec_round([slot], True, [n - len(t)])[0]
        return t[:n]

    def restore_t(slot, ids, ck, ck_last):
        T = len(ids)
        assert E.ckpt_restore(slot, ck) == T - 1, "ckpt_restore"
        E.step(iface.LAST, ids[T - 1:], [T - 1], [slot], [0, 1], False)
        E.last_save(slot, ck_last)

    def run_t(sa, sb, ib, pair):
        """slot sa: prompt 7 again (restore + 1-row LAST + last_save + spec_begin, a round alone); pair: slot sb's prompt
        ib placed by last_load + spec_begin, decoding beside it → slot sa's tokens"""
        n = {sa: NT[7], sb: NT[ib]}
        restore_t(sa, I[7], 10 + sa, 40 + sa)
        got = {sa: [E.spec_begin(sa, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]}

        def rnd(live):
            out = E.spec_round(live, True, [max(1, n[s] - len(got[s])) for s in live])
            for s, t in zip(live, out):
                got[s] += t
        rnd([sa])
        if pair:
            assert E.last_load(sb, 70 + sb) == len(I[ib]), "last_load"
            got[sb] = [E.spec_begin(sb, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        while len(got[sa]) < n[sa]:
            rnd([s for s in sorted(got) if len(got[s]) < n[s]])
        return got[sa][:n[sa]]

    if a.q:
        # W: prompt 7 on the served path (T's slots 0 + 1, partner prompt 6), P812 off (full logit rows): plain greedy
        # decode steps from the restored state (the target's own rows), then draft rounds alone and with the partner —
        # each round's kept rows of slot 0 against the plain decode step's row at that position (the first one that
        # differs: its round's shape)
        sa, sb, ib = 0, 1, 6
        L7 = len(I[7])
        cold_t(sa, I[7], 10 + sa, 1)
        cold_t(sb, I[ib], 20 + sb, 1)
        restore_t(sb, I[ib], 20 + sb, 70 + sb)
        E.patch("dist_sample", False)
        restore_t(sa, I[7], 10 + sa, 40 + sa)
        G, Hp = [int(E.last_logits()[0].argmax())], {}
        for jj in range(NT[7] + 64):
            lg = E.step(iface.DECODE, [G[-1]], [L7 + jj], [sa], [0, 1], False)
            Hp[L7 + jj] = h(lg[0])
            G.append(int(lg[0].argmax()))

        def logged(pair):
            n = {sa: NT[7], sb: NT[ib]}
            restore_t(sa, I[7], 10 + sa, 40 + sa)
            got = {sa: [E.spec_begin(sa, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]}
            log, first = [], None

            def rnd(live):
                nonlocal first
                p0 = E.spec_pos(sa)
                st0 = E.spec_stats(False)
                out = E.spec_round(live, True, [max(1, n[s] - len(got[s])) for s in live])
                st1 = E.spec_stats(False)
                L = E.spec_logits()
                nv = list(E.spec_verified())
                info = (len(log), len(live), nv, int(L.shape[0]), int(st1.get("tree_seqs", 0) - st0.get("tree_seqs", 0)),
                        int(st1.get("side_rows", 0) - st0.get("side_rows", 0)), [len(t) for t in out])
                log.append(info)
                for jj in range(len(out[0])):
                    if first is None and h(L[jj]) != Hp.get(p0 + jj):
                        first = (p0 + jj - L7, info)
                for s, t in zip(live, out):
                    got[s] += t
            rnd([sa])
            if pair:
                assert E.last_load(sb, 70 + sb) == len(I[ib]), "last_load"
                got[sb] = [E.spec_begin(sb, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
            while len(got[sa]) < n[sa]:
                rnd([s for s in sorted(got) if len(got[s]) < n[s]])
            return got[sa][:n[sa]], first, log

        def fd(x, y):
            return next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
        ra, fa, la = logged(False)
        rb, fb, lb = logged(True)
        say(f"[binv] W tokens: alone vs plain first differ {fd(ra, G)} · pair vs plain {fd(rb, G)} · pair vs alone {fd(rb, ra)}")
        say(f"[binv] W alone: first kept row ≠ the plain decode row at +{fa[0] if fa else None} · round (index, B, "
            f"verified, rows, tree seqs, side rows, emitted) {fa[1] if fa else None}")
        say(f"[binv] W pair: first kept row ≠ the plain decode row at +{fb[0] if fb else None} · round {fb[1] if fb else None}")
        if fb:
            k = fb[1][0]
            say(f"[binv] W pair rounds {max(0, k - 3)}…{k}: {lb[max(0, k - 3):k + 1]}")
        if fa:
            k = fa[1][0]
            say(f"[binv] W alone rounds {max(0, k - 3)}…{k}: {la[max(0, k - 3):k + 1]}")
        E.patch("dist_sample", True)
        raise SystemExit(0)

    for sa, sb, ib in ((0, 1, 6), (1, 0, 6), (0, 1, 0), (15, 14, 6), (9, 3, 0)):
        first7 = cold_t(sa, I[7], 10 + sa, NT[7])
        cold_t(sb, I[ib], 20 + sb, NT[ib])
        restore_t(sb, I[ib], 20 + sb, 70 + sb)
        ra = run_t(sa, sb, ib, False)
        rb = run_t(sa, sb, ib, True)
        k = next((i for i in range(len(ra)) if ra[i] != rb[i]), None)
        say(f"[binv] T slots {sa}+{sb} partner p{ib}: cold {'= restored' if first7 == ra else '≠ restored'} · alone "
            f"{ch.tok.decode(ra[:24])!r}… · pair {'identical' if k is None else f'DIFFER at token {k}'}")
        if k is not None:
            bad.append(("T", sa, sb, ib, k))
            for nm in [x for x in a.spatches.split(",") if x]:
                E.patch(nm, False)
                r1 = run_t(sa, sb, ib, False)
                r2 = run_t(sa, sb, ib, True)
                E.patch(nm, True)
                k2 = next((i for i in range(len(r1)) if r2[i] != r1[i]), None)
                say(f"[binv] T -{nm}: pair vs alone {'identical' if k2 is None else f'differ at {k2}'}"
                    f"{'' if r1 == ra else ' (alone changed)'}")
            break

say(f"[binv] {'PASS' if not bad else 'FAIL'} · {time.time() - t0:.0f} s")
E.close()
