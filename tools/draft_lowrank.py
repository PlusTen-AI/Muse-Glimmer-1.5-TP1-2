#!/usr/bin/env python3
"""draft_lowrank.py — P3352 dfl_lrhead's file: the rank-R factor's B of the drafter's head scores (Mistral 5 Flash's
tools/draft_lowrank.py --states form, m5f-dec P3241): the R principal directions P [6656][R] of the draft head's inputs
g (the drafter's final-norm rows, MG15_PROF_GDUMP dumps; second moments, no centring — the score is linear in g),
written as B = Pᵀ raw bf16 row-major [R][6656] (lr_b.bin). The engine makes A itself at load: this rank's head logits
of B's rows (fitq_head, W · P), so no head decoding here and one file for every world. It scores A · (B · g) only to
pick each row's candidates; their logits are the head's own (fitq_rerank): the verify is unchanged.
Prints the second-moment energy the R directions keep, in-sample and on held-out blocks (--holdout N: every N-th block
of 1,024 rows left out of the factor).
  node, dev container (GPU or CPU):  python3 tools/draft_lowrank.py <pack> <out dir> --states <states.bin>[,<more>]
  [--rank 256] [--holdout 8]   (Flash's form — server/lrbuild.py calls it so; <pack> is not read: A is the engine's)
  lr.json: {"rank", "hidden", "rows", "energy", "energy_holdout", "lr_b.bin": sha256}"""
import argparse
import hashlib
import json
import os

import torch

H = 6656


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", help="(not read: the engine makes A from the pack's head)")
    ap.add_argument("out")
    ap.add_argument("--states", required=True, help="comma list of raw bf16 [rows][6656] files (the engine's draft_gdump)")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--holdout", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G = torch.cat([torch.frombuffer(bytearray(open(f, "rb").read()), dtype=torch.bfloat16).view(-1, H)
                   for f in a.states.split(",")]).to(dev).float()
    G = G[G.abs().sum(1) > 0]
    Gh = None
    if a.holdout:
        blk = torch.arange(G.shape[0], device=dev) // 1024
        Gh, G = G[blk % a.holdout == a.holdout - 1], G[blk % a.holdout != a.holdout - 1]
    R = a.rank
    C = (G.t().double() @ G.double()) / G.shape[0]
    ev, P = torch.linalg.eigh(C)
    P = P[:, -R:].flip(1)  # [6656, R], the largest first
    e_in = float(ev[-R:].sum() / ev.sum())
    e_out = None
    if Gh is not None and Gh.shape[0]:
        Gd = Gh.double()
        e_out = float(((Gd @ P) ** 2).sum() / (Gd ** 2).sum())
    print(f"[lr] states {G.shape[0]} rows (+{0 if Gh is None else Gh.shape[0]} held out) · rank {R} · energy kept "
          f"{e_in:.4f} in-sample" + ("" if e_out is None else f", {e_out:.4f} held out"), flush=True)
    B = P.t().float().bfloat16().contiguous().cpu()
    os.makedirs(a.out, exist_ok=True)
    b = B.view(torch.uint8).numpy().tobytes()
    with open(os.path.join(a.out, "lr_b.bin"), "wb") as fh:
        fh.write(b)
    meta = {"rank": R, "hidden": H, "rows": int(G.shape[0]), "energy": e_in, "energy_holdout": e_out,
            "lr_b.bin": hashlib.sha256(b).hexdigest()}
    with open(os.path.join(a.out, "lr.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[lr] wrote {a.out}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
