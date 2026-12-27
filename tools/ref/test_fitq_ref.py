#!/usr/bin/env python3
"""test_fitq_ref.py — the FITQ form of the reference (tools/ref/mg15_fitq_ref.py) on the Mac CPU, on the tiny pack of
tools/test_fitq_table.py (FITQ v2.0.2's own writer: plan-4.0's codes, q / k / v / gate and gate / up sharing their input
signs, head fq6 rot_out 1, int8row embedding). Decides: does the reference run, and do its linears compute the pack's
weights — each output within rounding of a plain fp64 matmul of the reader's W (HxFile.weight, the original basis)?

  PYTHONPATH=<FITQ v2.0.2 tree> MG15_REF_DEV=cpu <venv>/bin/python tools/ref/test_fitq_ref.py --work DIR

  linear  every packed record, 7 random bf16 rows: A16 (fp16 activations) and A8 (int8 per 128-block of the fp32 x_rot)
          against fp64 x · Wᵀ — relative L2 ≤ 2e-3 (A16) / ≤ 3e-2 (A8); o / down's two-rank partials against one sum
  forward the target's prompt pass (a16 and a8_prefill), one decode pass, the logits and head_stats: finite, the dump
          keys there, layer 0's q projection in the dump = fp64 a · Wqᵀ within rounding, a8_prefill's prompt logits apart
          from a16's (its prompt pass A8)
"""
import argparse
import os
import sys
import types

os.environ.setdefault("MG15_REF_DEV", "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402

FAIL = []


def say(name, ok, msg):
    print(f"[test] {name:7s} {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    import test_fitq_table as TT
    from fitq.format.reader import HxFile
    from mg15_fitq_ref import FQ, FitqTarget
    from mg15_ref import BF, new_kv
    pack = os.path.join(a.work, "pack")
    if not os.path.exists(os.path.join(pack, "fitq_manifest.json")):
        TT.build_pack(pack)
    hx = HxFile(pack)
    g = torch.Generator().manual_seed(7)

    # linear: every packed record against fp64 x · Wᵀ of the reader's W
    worst16, worst8, worst_tp, n = 0.0, 0.0, 0.0, 0
    for name, e in hx.tensors.items():
        if e["kind"] != "packed":
            continue
        f = FQ(hx, name)
        x = torch.randn(7, f.K, generator=g).to(BF)
        ref = x.double() @ hx.weight(name).double().t()
        worst16 = max(worst16, rel(f.mm(x), ref))
        worst8 = max(worst8, rel(f.mm(x, a8=True), ref))
        if f.rot_out == 128 and f.K % 256 == 0:
            worst_tp = max(worst_tp, rel(f.mm_rowpar(x, 2, False).float(), f.mm(x).to(BF).float()))
        n += 1
    say("linear", n > 0 and worst16 <= 2e-3 and worst8 <= 3e-2 and worst_tp <= 1e-2,
        f"{n} packed records: A16 rel L2 ≤ {worst16:.2e}, A8 ≤ {worst8:.2e} vs fp64 x·Wᵀ (reader W); TP2 partials vs one "
        f"sum ≤ {worst_tp:.2e}")

    # forward: the target on the pack (a Cfg stand-in with the tiny model's numbers and Glimmer's constants)
    c = types.SimpleNamespace(H=TT.H, NL=TT.NL, NQ=TT.NQ, NKV=TT.NKV, HD=TT.HD, FF=TT.FF, V=TT.V, WIN=2048,
                              kind=["S", "S", "S", "G"], theta=5e5, eps=1e-5, peps=1e-8, q_scale=3.87,
                              scale=TT.HD ** -0.5, mul=0.19611613513818404, cap=20.0, taps=[1])
    out = {}
    for act in ("a16", "a8_prefill"):
        T_ = FitqTarget(pack, c, lambda m: None, act)
        ids = torch.randint(0, TT.V, (37,), generator=torch.Generator().manual_seed(3))
        kv = new_kv(c, 64, "fp8")
        D = {}
        raw, x = T_.embed(ids)
        hN, _ = T_.forward(x, 0, kv, 1, True, {"rows": None, "detail": True, "D": D}, "fp8")
        lg = T_.logits(hN)
        nll, am = T_.head_stats(hN, torch.cat([ids[1:], torch.tensor([-1])]))
        _, xe = T_.embed(am[-1:])
        h1, _ = T_.forward(xe, 37, kv, 1, False, None, "fp8")
        lg1 = T_.logits(h1)
        aq = D["L0.a"]
        qref = (aq.double() @ hx.weight(f"{TT.P}layers.0.self_attn.q_proj.weight").double().t())
        out[act] = dict(lg=lg, lg1=lg1, q=rel(D["L0.q_lin"].float(), qref), keys=sorted(D),
                        fin=bool(torch.isfinite(lg).all() and torch.isfinite(lg1).all() and torch.isfinite(nll).all()))
    keys_ok = all(f"L{l}.{k}" in out["a16"]["keys"] for l in range(TT.NL) for k in ("a", "y", "h1", "m", "z", "h"))
    d_pf = rel(out["a8_prefill"]["lg"], out["a16"]["lg"])
    say("forward", all(v["fin"] for v in out.values()) and keys_ok and out["a16"]["q"] <= 1e-2 and
        out["a8_prefill"]["q"] <= 4e-2 and d_pf > 0,
        f"prompt pass + decode pass + logits + head_stats finite; dump keys L*.a/y/h1/m/z/h present; L0.q_lin vs fp64 "
        f"a·Wqᵀ rel {out['a16']['q']:.2e} (a16) / {out['a8_prefill']['q']:.2e} (a8_prefill); prompt logits a8_prefill "
        f"vs a16 rel {d_pf:.2e}")
    print(f"[test] {'FAIL: ' + ' '.join(FAIL) if FAIL else 'all ok'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
