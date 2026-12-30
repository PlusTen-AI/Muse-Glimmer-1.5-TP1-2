#!/usr/bin/env python3
"""pack_check.py — docs/iface.md §1.3 for server.prefill_pack and server.decode_chunk on this engine: a prompt row gets
the bits it gets in a step of its own sequence alone, whatever rows and sequences share the step and wherever the
prompt's pieces are cut. GPU, one load; world 1 (tools/agent.sh, MG15_WORLD=1) or 2 (tools/tp2.sh: both ranks make the
same calls, rank 0 compares and prints).

Six prompts (doc_long's tokens rotated per prompt and repeated to the length) in six slots, read twice:
  alone   as the server reads a prompt by itself: fills of server.chunk rows, the last piece a LAST step (world 2: one
          sequence of ≥ 2048 rows runs the prefill lanes, P260 / P261); d and e cut at their length − 1024 (P146's
          planned point: a fill, then a LAST of the last 1024 rows); then spec_begin (greedy, its drafts at once)
  packed  the server's packed and cut calls (scheduler._pack / decode_chunk):
          · c's first 4096 rows a fill alone (a decode_chunk piece), then ONE LAST step of a, b and c's rest
          · ONE fill of d's and e's rows before their planned points, then ONE LAST step of both (1024 rows each)
          · f in decode_chunk pieces: fills of 4096 + 4096, then its LAST (alone: one 8192 fill + the same LAST)
          then each sequence's spec_begin from its own logit row without drafts and ONE spec_draft over them (the
          server's packed form, server.prefill_gather_ms)
After each reading ONE decode step of all six slots (each its first token at its length: every cache row a prompt wrote
is read). Compared bitwise, per prompt: the last row's logits, the first token, the 15 greedy drafts (the drafter's
context rows from the prompt's taps), the decode step's logits. Exit 1 on any difference (rank 0).
--resend (server.checkpoint_resend, the binding's last_save / last_load; in place of the reading above): three prompts
(50, 700 and 4,800 rows — the last past the S layers' and the drafter's ring windows) each read alone, last_save right
after its LAST step, spec_begin, two greedy spec rounds (the slot past its prompt: rings and the drafter's rows written
there), last_load → the logit row, first token, 15 drafts and the next decode step's logits = the cold read's (reset,
read, spec_begin, decode), bitwise.
  tools/tp2.sh pack python3 engine/tests/pack_check.py --model /models --table <table> [--prompts <json with doc_long>]
  [--resend]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default=os.path.join(HERE, "gate_prompts.json"), help="a json with doc_long's ids")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29613)
ap.add_argument("--resend", action="store_true", help="server.checkpoint_resend's check only (last_save / last_load)")
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
if a.world != 2 and a.table == ap.get_default("table"):
    a.table = ext.rank_table(a.model, a.rank, a.world, "pack")
R0 = a.rank == 0
CH, DCH = 8192, 4096  # server.chunk, server.decode_chunk
LENS = {"a": 700, "b": 2600, "c": 4800, "d": 3000, "e": 4000, "f": 11000}
if a.resend:
    LENS = {"s": 50, "a": 700, "c": 4800}
NAMES = list(LENS)
SLOT = {n: i for i, n in enumerate(NAMES)}


def say(*x):
    if R0:
        print(*x, flush=True)


d, = ext.prompts(a.prompts, ("doc_long",))
P = {}
for i, n in enumerate(NAMES):
    r = (997 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    P[n] = (rot * (LENS[n] // len(rot) + 1))[:LENS[n]]
CTX = max(LENS.values()) + 64 + (128 if a.resend else 0)  # (--resend: two spec rounds past the prompt)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, len(NAMES), CTX, CH, 64, pool=a.resend,
                    world=a.world, links=a.links))
ext.after_init(E, M)
if a.resend:  # (P146's buffers come out of the KV pool, as the server's)
    E.kv_pool_init(6.0, 4.0, False)
    E.ckpt_init(4)
if not M.DRAFTS:
    raise SystemExit("pack_check: the model drafts (server/model.py DRAFTS)")


def fill(pieces):
    """one fill (kind PROMPT) of the pieces [(name, start, end)], each sequence's rows consecutive"""
    ids, pos, sl, ss, nx = [], [], [], [0], []
    for n, s, e in pieces:
        ids += P[n][s:e]
        pos += list(range(s, e))
        sl.append(SLOT[n])
        ss.append(len(ids))
        nx.append(P[n][e])
    E.fill(iface.PROMPT, ids, pos, sl, ss, nx)


def last(pieces):
    """one LAST step of the pieces (each ends its prompt) → each sequence's last-row logits (cpu)"""
    ids, pos, sl, ss = [], [], [], [0]
    for n, s, e in pieces:
        assert e == LENS[n]
        ids += P[n][s:e]
        pos += list(range(s, e))
        sl.append(SLOT[n])
        ss.append(len(ids))
    return E.step(iface.LAST, ids, pos, sl, ss, False, []).cpu()


def begin(names_, alone):
    """spec_begin of each (greedy) from its logit row of the last step → {name: (first token, drafts)}; alone: its
    drafts at once, else none and one spec_draft over them (the server's packed form)"""
    out = {}
    for j, n in enumerate(names_):
        out[n] = E.spec_begin(SLOT[n], 0.0, 1 + SLOT[n], j, 0, 1.0, 0.0, 1.0, 0.0, 0.0, alone)
    if not alone:
        E.spec_draft([SLOT[n] for n in names_])
    return {n: (t, list(E.spec_drafts(SLOT[n]))) for n, t in out.items()}


def decode(first):
    """one decode step of every slot, each its first token at its length → {name: logits row (cpu)}"""
    lg = E.step(iface.DECODE, [first[n] for n in NAMES], [LENS[n] for n in NAMES], [SLOT[n] for n in NAMES],
                list(range(len(NAMES) + 1)), True, []).cpu()
    return {n: lg[i] for i, n in enumerate(NAMES)}


def alone_read(n):
    """n read as the server reads it alone (fills of CH rows; d, e cut at P146's planned point) → its last-row logits"""
    L = LENS[n]
    cut = L - 1024 if n in ("d", "e") else (L - 1) // CH * CH
    for s in range(0, cut, CH):
        fill([(n, s, min(s + CH, cut))])
    return last([(n, cut, L)])[0]


def reading(kind):
    for n in NAMES:
        E.reset(SLOT[n])
    lg, fd = {}, {}
    if kind == "alone":
        for n in NAMES:
            lg[n] = alone_read(n)
            fd.update(begin([n], True))
    else:
        fill([("c", 0, DCH)])
        rows = last([("a", 0, LENS["a"]), ("b", 0, LENS["b"]), ("c", DCH, LENS["c"])])
        for j, n in enumerate("abc"):
            lg[n] = rows[j]
        fd.update(begin(list("abc"), False))
        fill([("d", 0, LENS["d"] - 1024), ("e", 0, LENS["e"] - 1024)])
        rows = last([("d", LENS["d"] - 1024, LENS["d"]), ("e", LENS["e"] - 1024, LENS["e"])])
        lg["d"], lg["e"] = rows[0], rows[1]
        fd.update(begin(["d", "e"], False))
        for s in range(0, CH, DCH):
            fill([("f", s, s + DCH)])
        lg["f"] = last([("f", CH, LENS["f"])])[0]
        fd.update(begin(["f"], False))
    dec = decode({n: fd[n][0] for n in NAMES})
    return lg, fd, dec


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


def decode1(n, tok):
    """one decode step of n's slot alone, tok at its prompt's length → its logits row (cpu)"""
    return E.step(iface.DECODE, [tok], [LENS[n]], [SLOT[n]], [0, 1], True, []).cpu()[0]


if a.resend:  # server.checkpoint_resend: the cold read with last_save after its LAST step, a reply, then last_load
    rbad = []
    for k, n in enumerate(NAMES):
        sl = SLOT[n]
        E.reset(sl)
        lg0 = alone_read(n)
        saved = E.last_save(sl, k)
        t0, d0 = begin([n], True)[n]
        moved = [len(E.spec_round([sl])[0]) for _ in range(2)]  # (the reply moves the slot past L: tokens a round)
        q = E.last_load(sl, k)
        lg1 = E.last_logits().cpu()[0]
        t1, d1 = begin([n], True)[n]
        dec1 = decode1(n, t1)
        E.reset(sl)  # the cold read's next decode step, again (reset, read, begin, decode)
        alone_read(n)
        begin([n], True)
        dec0 = decode1(n, t0)
        ok = [saved, q == LENS[n], same(lg0, lg1), t0 == t1, d0 == d1, same(dec0, dec1)]
        if not all(ok):
            rbad.append(n)
        say(f"[resend] {n} ({LENS[n]} rows): last_save {saved} · reply rounds {moved} · last_load {q} · logit row "
            f"{'same' if ok[2] else 'DIFFERENT'} · first token {t0}{'' if ok[3] else ' vs ' + str(t1)} · {len(d0)} drafts "
            f"{'same' if ok[4] else 'DIFFERENT'} · next decode-step logits {'same' if ok[5] else 'DIFFERENT'}")
    say(f"[resend] world {a.world} · {'ALL IDENTICAL (resend = cold read, bitwise)' if not rbad else 'DIFFERENT: ' + ','.join(rbad)}")
    E.close()
    sys.exit(1 if rbad and R0 else 0)
ref = reading("alone")
pk = reading("packed")
bad = []
for n in NAMES:
    ok = [same(ref[0][n], pk[0][n]), ref[1][n][0] == pk[1][n][0], ref[1][n][1] == pk[1][n][1], same(ref[2][n], pk[2][n])]
    if not all(ok):
        bad.append(n)
    say(f"[pack] {n} ({LENS[n]} rows): last-row logits {'same' if ok[0] else 'DIFFERENT'} · first token "
        f"{ref[1][n][0]}{'' if ok[1] else ' vs ' + str(pk[1][n][0])} · {len(ref[1][n][1])} drafts "
        f"{'same' if ok[2] else 'DIFFERENT'} · decode-step logits {'same' if ok[3] else 'DIFFERENT'}"
        + ("" if ok[0] else f" (max |d| {float((ref[0][n] - pk[0][n]).abs().max()):.3g})"))
say(f"[pack] world {a.world} · {'ALL IDENTICAL (packed / cut prompt rows = alone, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)
