#!/usr/bin/env python3
"""test_fitq_table.py — the FITQ form of tools/tensor_table.py against a pack written by FITQ v2.0.2's own writer (Mac
CPU, no weights, no GPU). Decides: does the table resolve every tensor of a FITQ v2.0.2 manifest into the rows the
engine's loader reads (model/load_fitq.cc), at world 1 and world 2?

  PYTHONPATH=<FITQ v2.0.2 tree: git -C ref/fitq-2.0 archive v2.0.2> <venv with torch + numpy + safetensors>/bin/python \
      tools/test_fitq_table.py --work DIR

  pack    a tiny Glimmer-shaped model (hidden 256, 4 layers [S S S G], 4 q / 2 kv heads × 128, FFN 512, vocabulary 1056 —
          not a multiple of 128, as the real 202,048 — a one-layer vision tower) written by fitq.format.writer.write as
          the converter lays it out: every trunk linear packed with its own code (cycling over plan-4.0's fq3 … fq6),
          q / k / v / gate sharing one input signs record and gate / up another (the profile's engine groups), rot_in
          128, rot_out 128; lm_head fq6 rot_out 1; the embedding int8row; norms and the vision tower exact BF16; the
          streams random but valid (CPU has no trellis encoder); config.json with FITQ's quantization_config.
  table   tensor_table.py at world 1 and 2: every manifest record resolved (packed → streams / s_row / out_signs /
          sign_in rows with the record's code, unit, rotations in the part column; int8row → q / scales; exact as
          stored), every row's bytes the record's part bytes, the splits as the loader expects (each rank's local
          shapes and bytes, 128-blocks, the head at 16-row tiles), the per-code summary line.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P = "model.language_model."
CODES = ("fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")  # plan-4.0's codes (results/runs/2026-12-27-mg15-convert)
H, NL, NQ, NKV, HD, FF, V = 256, 4, 4, 2, 128, 512, 1056
FAIL = []


def say(name, ok, msg):
    print(f"[test] {name:6s} {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def packed(name, layer, N, K, code, sign_in, rot_out, role, g):
    from fitq.format.codes import CodeChoice
    from fitq.format.container import PackedTensor, rings_to_states, split_ring_words, split_rings_to_states
    cc = CodeChoice(code, snapshot="2.0")
    ns, B = 256 // cc.V, (N // 16) * (K // 16)
    if cc.pm.is_split:
        wc, wf = split_ring_words(ns, cc.pm.kS_c, cc.pm.f_bits)
        words = torch.randint(0, 2 ** 32, (B, wc + wf), generator=g, dtype=torch.int64)
        st = split_rings_to_states(words.numpy().astype(np.uint32), cc.L, cc.pm.kS_c, cc.pm.f_bits, ns, name)
    else:
        words = torch.randint(0, 2 ** 32, (B, ns * cc.kS // 32), generator=g, dtype=torch.int64)
        st = rings_to_states(words, cc.L, cc.kS, ns)
    st = torch.as_tensor(st).reshape(N // 16, K // 16, ns)
    return PackedTensor(name=name, layer=layer, shape=(N, K), code=cc.describe(), states=st,
                        s_row=(torch.rand(N, generator=g) + 0.5).to(torch.float32), sign_in=sign_in, rot_in=128,
                        out_neg=(torch.rand(N, generator=g) < 0.5) if rot_out > 1 else None, rot_out=rot_out, role=role)


def build_pack(out):
    from fitq.format.container import NAMES_01, ExactTensor, SignVector
    from fitq.format.tables import TableRowsTensor
    from fitq.format.writer import write
    g = torch.Generator().manual_seed(1227)
    bf = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    recs, ci = [], 0
    shapes = {"self_attn.q_proj": (NQ * HD, H), "self_attn.k_proj": (NKV * HD, H), "self_attn.v_proj": (NKV * HD, H),
              "self_attn.gate_proj": (NQ * HD, H), "self_attn.o_proj": (H, NQ * HD), "mlp.gate_proj": (FF, H),
              "mlp.up_proj": (FF, H), "mlp.down_proj": (H, FF)}
    groups = (("self_attn.q_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj")),
              ("self_attn.o_proj", ("self_attn.o_proj",)), ("mlp.gate_proj", ("mlp.gate_proj", "mlp.up_proj")),
              ("mlp.down_proj", ("mlp.down_proj",)))
    for l in range(NL):
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                  "post_feedforward_layernorm"):
            recs.append(ExactTensor(name=f"{P}layers.{l}.{n}.weight", tensor=bf(H), role="norms"))
        for lead, mem in groups:
            key = f"L{l}.in.{lead}"
            recs.append(SignVector(key=key, neg=torch.rand(shapes[lead][1], generator=g) < 0.5, block=128))
            for s in mem:
                N, K = shapes[s]
                recs.append(packed(f"{P}layers.{l}.{s}.weight", l, N, K, CODES[ci % len(CODES)], key, 128,
                                   "attn" if s.startswith("self_attn") else "mlp", g))
                ci += 1
    recs.append(ExactTensor(name=f"{P}norm.weight", tensor=bf(H), role="norms"))
    recs.append(SignVector(key="HEAD.in.lm_head", neg=torch.rand(H, generator=g) < 0.5, block=128))
    recs.append(packed("lm_head.weight", -1, V, H, "fq6", "HEAD.in.lm_head", 1, "head", g))
    ew = torch.randn(V, H, generator=g)
    sc = (ew.abs().amax(1) / 127).to(torch.float16)
    u8 = (torch.round(ew / sc.float()[:, None]) + 128).clamp(1, 255).to(torch.uint8)
    recs.append(TableRowsTensor(name=f"{P}embed_tokens.weight", kind="int8row", shape=(V, H), scale=sc, data=u8,
                                role="embedding"))
    vt = "model.vision_tower."
    for n, t in ((f"{vt}patch_embedder.patch_embedding.weight", bf(64, 1176)),
                 (f"{vt}layers.0.attn.q_proj.weight", bf(64, 64)), (f"{vt}layers.0.attn.q_proj.bias", bf(64)),
                 (f"{vt}layers.0.mlp.fc1.weight", bf(128, 64)), ("model.vision_adapter.fc1.weight", bf(64, 256)),
                 ("model.vision_projection.weight", bf(H, 64))):
        recs.append(ExactTensor(name=n, tensor=t, role="vision"))
    if os.path.exists(out):
        shutil.rmtree(out)
    write(out, recs, {"snapshot": "2.0", "names": NAMES_01.as_dict(), "partial": None, "a8_block_size": 128})
    cfg = {"model_type": "muse_glimmer",
           "text_config": {"hidden_size": H, "num_hidden_layers": NL, "num_attention_heads": NQ,
                           "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": FF, "vocab_size": V},
           "vision_config": {"num_hidden_layers": 1},
           "quantization_config": {"quant_method": "fitq", "version": "2.0", "tile_order": "input_major",
                                   "manifest": "fitq_manifest.json"}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"))
    say("pack", os.path.exists(os.path.join(out, "fitq_manifest.json")),
        f"{out}: {len(recs)} records by FITQ v2.0.2's writer (codes {' '.join(CODES)} + head fq6, int8row, exact)")


def read_table(path):
    with open(path) as f:
        cols = f.readline().rstrip("\n").split("\t")
        return {r["name"]: r for r in (dict(zip(cols, ln.rstrip("\n").split("\t"))) for ln in f)}


def local(row, rk, W):
    """(local shape, local bytes) of a row on rank rk as core/weights.cc cuts it (rep · own:k · d<k>)"""
    d = [int(x) for x in row["shape"].split("x")] if row["shape"] != "-" else []
    tp, nb = row["tp"], int(row["nbytes"])
    if tp == "rep":
        return d, nb
    if tp.startswith("own:"):
        return (d, nb) if int(tp[4:]) == rk else ([0] + d[1:], 0)
    k = int(tp[1:])
    d2 = list(d)
    d2[k] //= W
    return d2, nb // W


def t_table(pack, work, W):
    out = os.path.join(work, f"table-w{W}.tsv")
    r = subprocess.run([sys.executable, os.path.join(HERE, "tensor_table.py"), pack, out, "--world", str(W)],
                       capture_output=True, text=True)
    if r.returncode:
        say(f"w{W}", False, r.stdout + r.stderr)
        return
    T = read_table(out)
    man = json.load(open(os.path.join(pack, "fitq_manifest.json")))["tensors"]
    wm = json.load(open(os.path.join(pack, "model.safetensors.index.json")))["weight_map"]
    bad = []

    def st_bytes(src):  # the tensor's bytes as safetensors stores them (header offsets read here, not the table's)
        with open(os.path.join(pack, wm[src]), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            a, b = json.loads(fh.read(n))[src]["data_offsets"]
            fh.seek(8 + n + a)
            return fh.read(b - a)

    def same_bytes(row, src):
        want = st_bytes(src)
        with open(os.path.join(pack, row["file"]), "rb") as fh:
            fh.seek(int(row["offset"]))
            return fh.read(int(row["nbytes"])) == want

    n_packed = 0
    for name, rec in man.items():
        k = rec["kind"]
        if k == "signs":
            continue
        if k == "exact":
            row = T.get(name)
            if not row or not same_bytes(row, rec["parts"]["data"]):
                bad.append(f"{name}: exact row")
            elif name.startswith("model.vision") and row["tp"] != "own:0":
                bad.append(f"{name}: vision rule {row['tp']}")
            continue
        if k == "int8row":
            for part, ours in (("u8", ".q"), ("scale", ".scales")):
                row = T.get(P + "embed_tokens" + ours)
                if not row or not same_bytes(row, rec["parts"][part]) or row["tp"] != "d0":
                    bad.append(f"{name}: {ours}")
            continue
        n_packed += 1
        key = name[:-len(".weight")]
        N, K = rec["shape"]
        want_meta = f"fitq:{rec['code']}:{struct.pack('>f', rec['unit']).hex()}:{rec['rot_in']}:{rec['rot_out']}"
        st = T.get(key + ".streams")
        if not st or st["part"] != want_meta:
            bad.append(f"{key}.streams meta {st and st['part']} want {want_meta}")
            continue
        for p in ("streams", "s_row") + (("out_signs",) if rec["rot_out"] > 1 else ()):
            if key + "." + p not in T or not same_bytes(T[key + "." + p], rec["parts"][p]):
                bad.append(f"{key}.{p}")
        if (key + ".out_signs" in T) != (rec["rot_out"] > 1):
            bad.append(f"{key}.out_signs presence")
        sg = man[rec["sign_in"]]["parts"]["bits"]
        if key + ".sign_in" not in T or not same_bytes(T[key + ".sign_in"], sg):
            bad.append(f"{key}.sign_in")
        # the loader's view on each rank (load_fitq.cc): streams [in/16][out/16][W], s_row [out], signs [in/32] /
        # [out/32]; in / out split by the linear's rule
        lin = T[key + ".streams"]["lin"]
        o_r, i_r = (N // W, K) if lin == "out" else (N, K // W)
        for rk in range(W):
            ls, _ = local(st, rk, W)
            if ls[:2] != [i_r // 16, o_r // 16]:
                bad.append(f"{key}: rank {rk} streams {ls}")
            if local(T[key + ".s_row"], rk, W)[0] != [o_r] or local(T[key + ".sign_in"], rk, W)[0] != [i_r // 32]:
                bad.append(f"{key}: rank {rk} s_row / sign_in")
            if rec["rot_out"] > 1 and local(T[key + ".out_signs"], rk, W)[0] != [o_r // 32]:
                bad.append(f"{key}: rank {rk} out_signs")
            blk_o = 128 if rec["rot_out"] > 1 else 16
            if o_r % blk_o or i_r % 128:
                bad.append(f"{key}: rank slice {o_r} × {i_r} not whole blocks")
    extra = [n for n in T if not any(n == x or n.startswith(x[:-len('weight')]) for x in man) and
             not n.startswith(P + "embed_tokens")]
    summary = [ln for ln in r.stdout.splitlines() if "FITQ 2.0 pack" in ln]
    say(f"w{W}", not bad and not extra and len(summary) == 1,
        f"{len(T)} rows, {n_packed} packed records resolved (bytes, code / unit / rotations, rank slices){'' if not bad else ' · ' + '; '.join(bad[:4])}"
        f"{'' if not extra else ' · rows of no record ' + str(extra[:3])}\n         {r.stdout.strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    pack = os.path.join(a.work, "pack")
    build_pack(pack)
    for W in (1, 2):
        t_table(pack, a.work, W)
    print(f"[test] {'FAIL: ' + ' '.join(FAIL) if FAIL else 'all ok'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
