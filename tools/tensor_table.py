#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for the checkpoint. Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--world W]   (W ranks, default 2: server/model.py WORLDS)

Reads every *.safetensors header in the directory and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global (MODEL: other groups, e.g. a draft head's layers)
  block   the model's tensor families (MODEL: classify() names them: embed, lm_head, attention, experts, …)
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h; the engine loads it with its world):
            rep · own:k · d<k> (dim k in W parts) · heads:G:<n><r|s>,… · rng:b0,…,bW (dim0 row ranges) ·
            seg:n0,n1,… (dim0 segments, each in W parts) · csf:<rule> (a csf-encoded scale plane) · skip
  lin     for a linear stored as several tensors (a quantized format's parts, FORMAT_PARTS): the linear's split —
          out (output features) | in (input features) | rep; '-' for plain tensors

TP plan (docs/model.md "KV and state"; world W = 1 or 2 — server/model.py WORLDS):
  NVFP4 linears (U8 codes [N, K/2] · F8_E4M3 block scales [N, K/16] · F32 weight_scale_2 · F32 input_scale on the FFN):
    out (column-parallel, rows split d0): q / k / v / gate projections (q 32 heads → 16 a rank; k / v 2 kv heads → 1),
      mlp gate / up (19968 → 9984 a rank), lm_head and embed_tokens (vocabulary rows 202,048 → 101,024 a rank: the
      embedding is a gather of the rank's rows + an all-reduce, the head fp32 logits of its rows)
    in (row-parallel, K split d1 on the codes and the scales): o_proj (the rank's 16 heads = 2048 input columns),
      mlp down (the rank's 9984 FFN columns; the W4A4 activation blocks of 16 never cross the halves)
    weight_scale_2 / input_scale: rep (per tensor)
  norms (4 a layer, the final one): rep
  the vision tower, adapter and projection (MXFP8 / NVFP4 / BF16): own:0 (rank 0 runs it, the rows go to the prompt)
  W = 1: every rule keeps the whole tensor. The DFlash-2 drafter (its own folder) is read by the engine from its file
  (core/drafter.h StFile), not through this table.
check() adds the checkpoint's own checks against config.json: every layer's 31 tensors and their shapes (hidden, heads,
head_dim, FFN, vocabulary), the FFN's input_scale (the W4A4 label), the vision tower's layers, NVFP4 parts that agree.
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
# MODEL: the tensor-name suffixes of one linear of a multi-tensor weight format (e.g. a quantized format's packed
# weights + scales); empty = every tensor is plain
FORMAT_PARTS = ("weight", "weight_scale", "weight_scale_2", "input_scale")


P = "model.language_model."
ATTN_OUT = ("q_proj", "k_proj", "v_proj", "gate_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
CFG = {}  # config.json (main() reads it)


def classify(name):
    """→ (layer, block, part, rule) for one tensor name; unknown names fail"""
    if name.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
        m = re.match(r"model\.vision_tower\.layers\.(\d+)\.(.+)$", name)
        return (int(m.group(1)) if m else -1), "vision", (m.group(2) if m else name.split(".", 1)[1]), "tp:own:0"
    if name.startswith(P + "embed_tokens."):
        return -1, "embed", name[len(P):], "out"
    if name.startswith("lm_head."):
        return -1, "lm_head", name, "out"
    if name == P + "norm.weight":
        return -1, "norm", "norm", "tp:rep"
    m = re.match(re.escape(P) + r"layers\.(\d+)\.(.+)$", name)
    if m:
        l, rest = int(m.group(1)), m.group(2)
        parts = rest.split(".")
        if parts[0] in NORMS and rest == parts[0] + ".weight":
            return l, "norm", rest, "tp:rep"
        if len(parts) == 3 and parts[0] == "self_attn" and parts[1] in ATTN_OUT + ("o_proj",):
            return l, "attn", rest, "in" if parts[1] == "o_proj" else "out"
        if len(parts) == 3 and parts[0] == "mlp" and parts[1] in ("gate_proj", "up_proj", "down_proj"):
            return l, "ffn", rest, "in" if parts[1] == "down_proj" else "out"
    raise SystemExit(f"tensor_table: no rule for {name}")


def format_tp(name, lin, shapes):
    """tp of one NVFP4 part: out → d0 (the rows), in → d1 (the K columns, whole 16-element blocks a rank)"""
    suf = name.rsplit(".", 1)[-1]
    d = shapes[name]
    if suf in ("weight_scale_2", "input_scale"):
        if math.prod(d) != 1:
            raise SystemExit(f"{name}: a per-tensor scale of shape {d}")
        return "rep"
    base = name.rsplit(".", 1)[0]
    c, sc = shapes.get(base + ".weight"), shapes.get(base + ".weight_scale")
    if c is None or sc is None or len(c) != 2 or c[0] != sc[0] or c[1] * 2 != sc[1] * 16:
        raise SystemExit(f"{base}: NVFP4 parts disagree (codes {c}, scales {sc})")
    if lin == "out":
        if c[0] % WORLD:
            raise SystemExit(f"{name}: {c[0]} rows in {WORLD} parts")
        return "d0"
    if lin == "in":
        if sc[1] % WORLD:
            raise SystemExit(f"{name}: {sc[1]} scale blocks in {WORLD} parts")
        return "d1"
    raise SystemExit(f"{name}: linear rule {lin}")


def rng_rule(r, by, ckpt):
    raise SystemExit(f"tensor_table: no rng rule in this checkpoint ({r['name']})")


def read_tensor(path, off, nbytes, fmt):
    with open(path, "rb") as fh:
        fh.seek(off)
        b = fh.read(nbytes)
    return list(struct.unpack("<" + fmt * (nbytes // struct.calcsize(fmt)), b))


def build(ckpt):
    """The checkpoint's files as HF loaders read them: with model.safetensors.index.json each tensor from the file its
    weight_map names only (a sidecar shard the index re-points some keys to replaces them; their old copies and files
    the index never names stay unread; a header tensor not in the index fails); no index: every *.safetensors of the
    folder, a name in two files fails."""
    rows = []
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    wm = json.load(open(idx))["weight_map"] if os.path.exists(idx) else None
    files = sorted(set(wm.values())) if wm is not None else \
        sorted(os.path.basename(p) for p in glob.glob(os.path.join(ckpt, "*.safetensors")))
    for f in files:
        with open(os.path.join(ckpt, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if wm is not None:
                if k not in wm:
                    raise SystemExit(f"{f}: {k} is not in model.safetensors.index.json")
                if wm[k] != f:
                    continue  # the index reads it from another file
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=8 + n + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    if wm is not None:
        have = {r["name"] for r in rows}
        miss = [k for k in wm if k not in have]
        if miss:
            raise SystemExit(f"{len(miss)} index entries not found in their shard, e.g. {miss[0]}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    by = {r["name"]: r for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = bool(FORMAT_PARTS) and r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        elif rule == "rep":
            r["tp"], r["lin"] = "rep", "-"  # plain tensors under a replicated block
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        if r["tp"] == "rng":
            r["tp"] = rng_rule(r, by, ckpt)
    return rows


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree. → per-rank bytes by block.
    MODEL: add the checkpoint's own shape checks (layer kinds against config.json) at the end."""
    G = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        isz = ISZ[r["dtype"]]
        for rk in range(WORLD):
            if tp == "skip":
                b = 0
            elif tp == "rep":
                b = r["nbytes"]
            elif tp.startswith("own:"):
                b = r["nbytes"] if int(tp[4:]) == rk else 0
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            elif tp.startswith("heads:"):
                _, g, fl = tp.split(":")
                g, fl = int(g), [(int(x[:-1]), x[-1]) for x in fl.split(",")]
                if g * sum(n for n, _ in fl) != d[0] or g % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = sum(n * (g if k == "r" else g // WORLD) for n, k in fl) * (r["nbytes"] // d[0])
            elif tp.startswith("rng:"):
                a = [int(x) for x in tp[4:].split(",")]
                if len(a) != WORLD + 1:
                    raise SystemExit(f"{r['name']}: {tp} is not {WORLD + 1} bounds")
                b = (a[rk + 1] - a[rk]) * (r["nbytes"] // d[0])
            elif tp.startswith("seg:"):
                n = [int(x) for x in tp[4:].split(",")]
                if sum(n) != d[0] or any(x % WORLD for x in n):
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            G[r["block"]][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    model_check(rows)
    return G


def model_check(rows):
    """the checkpoint against config.json: every layer's tensors and shapes, the vision tower's layer count"""
    t = CFG.get("text_config", CFG)
    if not t:
        return
    H, NL, NQ, NKV, HD, FF, V = (t[k] for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size"))
    sh = {r["name"]: r["dims"] for r in rows}
    want = {P + "embed_tokens": (V, H), "lm_head": (V, H)}
    for l in range(NL):
        p = f"{P}layers.{l}."
        for n in NORMS:
            if sh.get(p + n + ".weight") != [H]:
                raise SystemExit(f"{p}{n}: {sh.get(p + n + '.weight')}, want [{H}]")
        for n, (o, i) in (("self_attn.q_proj", (NQ * HD, H)), ("self_attn.k_proj", (NKV * HD, H)),
                          ("self_attn.v_proj", (NKV * HD, H)), ("self_attn.gate_proj", (NQ * HD, H)),
                          ("self_attn.o_proj", (H, NQ * HD)), ("mlp.gate_proj", (FF, H)), ("mlp.up_proj", (FF, H)),
                          ("mlp.down_proj", (H, FF))):
            want[p + n] = (o, i)
            if n.startswith("mlp.") and p + n + ".input_scale" not in sh:
                raise SystemExit(f"{p}{n}: no input_scale (the NVFP4 W4A4 label)")
    for b, (o, i) in want.items():
        if sh.get(b + ".weight") != [o, i // 2] or sh.get(b + ".weight_scale") != [o, i // 16]:
            raise SystemExit(f"{b}: codes {sh.get(b + '.weight')} / scales {sh.get(b + '.weight_scale')}, want "
                             f"[{o}, {i // 2}] / [{o}, {i // 16}]")
    if sh.get(P + "norm.weight") != [H]:
        raise SystemExit(f"final norm {sh.get(P + 'norm.weight')}")
    nn = sum(1 for r in rows if r["block"] == "norm")
    if nn != 4 * NL + 1:
        raise SystemExit(f"{nn} norms, want {4 * NL + 1}")
    vc = CFG.get("vision_config")
    if vc:
        vl = {r["layer"] for r in rows if r["block"] == "vision" and r["layer"] >= 0}
        if vl != set(range(vc["num_hidden_layers"])):
            raise SystemExit(f"vision layers {len(vl)}, want {vc['num_hidden_layers']}")
    text = [r for r in rows if r["block"] != "vision"]
    if len(text) != NL * 31 + 7:
        raise SystemExit(f"{len(text)} text tensors, want {NL * 31 + 7}")


def main():
    global WORLD
    args = sys.argv[1:]
    if "--world" in args:
        i = args.index("--world")
        WORLD = int(args[i + 1])
        del args[i:i + 2]
    ckpt, out = args[0], args[1]
    cp = os.path.join(ckpt, "config.json")
    if os.path.exists(cp):
        CFG.update(json.load(open(cp)))
    rows = build(ckpt)
    G = check(rows)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in range(WORLD)]
    n_skip = sum(r["tp"] == "skip" for r in rows)
    print(f"[table] TP{WORLD} · {len(rows)} tensors ({n_skip} skipped) → {out} · per rank "
          f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB: " +
          " · ".join(f"{k} {v[0] / 2**30:.2f}" + ("" if len(set(v)) == 1 else "/" + "/".join(f"{x / 2**30:.2f}" for x in v[1:]))
                     for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if any(v)))


if __name__ == "__main__":
    main()
