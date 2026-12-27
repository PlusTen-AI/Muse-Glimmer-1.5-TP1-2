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

FITQ (the second form, 12-27): a folder with fitq_manifest.json is a FITQ 2.0 pack of the BF16 original
(meta-models/Muse-Glimmer-1.5-30B; FITQ v2.0.2 FORMAT.md: standard safetensors shards + model.safetensors.index.json +
the canonical manifest) and takes this form — the same placement, the pack's records as rows:
  packed (every trunk linear, its own code; lm_head fq6 with rot_out 1): our key = the record name less ".weight" →
    <key>.streams U32 [K/16, N/16, W] input-major (W the code's words a 16 × 16 tile), <key>.s_row F32 [N],
    <key>.out_signs U32 [N/32] (rot_out 128 only — the head has none), <key>.sign_in U32 [K/32] = the bits of its
    sign_in signs record (a record several linears share — q / k / v / gate, gate / up — gives each its own row of the
    same bytes: each takes its own split). The .streams row's part column carries the record's FITQ fields for the
    loader, which has no manifest: "fitq:<code>:<unit as fp32 hex>:<rot_in>:<rot_out>" (FORMAT.md §1.3: decoders use the
    stored unit). Splits: out = streams d1 + s_row d0 + out_signs d0 (sign_in rep); in = streams d0 + sign_in d0
    (s_row, out_signs rep) — rotated cuts at multiples of 128 (the Hadamard blocks), the head's output (no rotation)
    at multiples of 16 (one tile: 202,048 / 2 = 101,024 a rank, the NVFP4 form's vocabulary halves).
  int8row (embed_tokens, FITQ's default): <P>embed_tokens.q U8 [V, H] and <P>embed_tokens.scales F16 [V] — the
    vocabulary rows split (d0 both), w = fp32(scale) · (u − 128).
  exact (norms; the vision tower's biases, norms and patch embedding — BF16 as stored): under their names, the NVFP4
    form's rules. The vision linears (q / k / v / proj / fc1 / fc2, the adapter's fc1 / fc2, the projection) may be
    packed too (e.g. fq6, rot_out 1, each its own input signs): the same rows, own:0 (rank 0's tower, whole).
  signs: read through the packed records' sign_in only.
Checked: format FITQ / version 2 / input_major, meta.partial null, no meta.trim, no meta.required_features, a8 block
128; the kinds above only (plain8, packedrow, an exact trunk linear: refused); rot_in 128, rot_out 128 (head 1); the
code's tile words; every index tensor read by one record and every record's parts in the index; the shapes against
config.json (the BF16 original's, as the pack carries it).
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
FORM = "nvfp4"  # "nvfp4" (the checkpoint) | "fitq" (a FITQ 2.0 pack: module doc "FITQ")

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
    if FORM == "fitq":
        fitq_model_check(rows)
    else:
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


# ---- a FITQ 2.0 pack (module doc "FITQ") -----------------------------------------------------------------------------
FITQ_MANIFEST, FITQ_INDEX = "fitq_manifest.json", "model.safetensors.index.json"
FITQ_PARTS = ("streams", "s_row", "out_signs", "sign_in")  # a packed linear's rows (sign_in: its signs record's bits)
EMB_PARTS = ("q", "scales")                                 # the int8row embedding's rows
# FITQ 2.0's 15 codes → uint32 words of one 16 × 16 tile (FORMAT.md §2 "W"); the engine takes the ones its common
# library has (kernels/fitq/fitq_dense.h fitq_code — the load fails on another)
FITQ_WORDS = {"fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14, "fq2": 16, "fq2p5": 20,
              "fq3": 24, "fq3p5": 28, "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48}
TILE = 128  # the Hadamard block: every rotated cut a multiple of it
FCODE = {}  # (fitq) our key → (code, unit hex, rot_in, rot_out, N, K)
VIS = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection")  # the tower's tensors (rank 0)
FITQ_NOTE = {}  # (fitq) the manifest's facts for the summary line


def fitq_tp(name, lin, shapes):
    """tp of one FITQ row (module doc "FITQ"): out = streams d1 + s_row d0 + out_signs d0 (sign_in rep), in = streams d0 +
    sign_in d0 (s_row, out_signs rep); the embedding's q / scales d0. Rotated cuts at 128-blocks, the head's output
    (rot_out 1) at 16-row tiles."""
    key, part = name.rsplit(".", 1)
    if part in EMB_PARTS:
        d = shapes[name]
        if lin != "out" or d[0] % WORLD or (d[0] // WORLD) % 16:
            raise SystemExit(f"{name}: embedding rows {d[0]} in {WORLD} parts (rule {lin})")
        return "d0"
    if lin == "rep":
        return "rep"
    code, _, rin, rout, N, K = FCODE[key]
    n = N if lin == "out" else K
    blk = (TILE if rout > 1 else 16) if lin == "out" else rin
    if n % WORLD or (n // WORLD) % blk:
        raise SystemExit(f"{key}: {lin} split of {n} in {WORLD} parts is not whole {blk}-blocks")
    dim = {"out": {"streams": 1, "s_row": 0, "out_signs": 0}, "in": {"streams": 0, "sign_in": 0}}[lin].get(part)
    return "rep" if dim is None else f"d{dim}"


def fitq_config(pack):
    """config.json of the pack (the BF16 original's + FITQ's quantization_config) → CFG; the pointer checked"""
    cp = os.path.join(pack, "config.json")
    if not os.path.exists(cp):
        raise SystemExit(f"{pack}: no config.json (a FITQ 2.0 pack carries the original's)")
    c = json.load(open(cp))
    qc = c.get("quantization_config") or {}
    if (qc.get("quant_method"), str(qc.get("version")), qc.get("tile_order"), qc.get("manifest")) != \
            ("fitq", "2.0", "input_major", FITQ_MANIFEST):
        raise SystemExit(f"{pack}: config.json quantization_config {qc} (want fitq 2.0, input_major, {FITQ_MANIFEST})")
    CFG.update(c)


def fitq_rows(pack):
    """the pack's tensors as table rows (module doc "FITQ"): every index tensor read by one record, every record's parts
    in the index; kinds, codes, units, rotations, tile order checked → rows"""
    man = json.load(open(os.path.join(pack, FITQ_MANIFEST)))
    if (man.get("format"), man.get("version"), man.get("tile_order")) != ("FITQ", 2, "input_major"):
        raise SystemExit(f"{FITQ_MANIFEST}: {man.get('format')} {man.get('version')} {man.get('tile_order')} "
                         "(want FITQ 2, input_major)")
    meta = man.get("meta") or {}
    if meta.get("partial") is not None or meta.get("trim") is not None:
        raise SystemExit(f"{FITQ_MANIFEST}: a partial / trimmed checkpoint (partial {meta.get('partial')}, trim "
                         f"{meta.get('trim')}) — not a complete model")
    if meta.get("required_features"):
        raise SystemExit(f"{FITQ_MANIFEST}: required_features {meta['required_features']} (this engine: none)")
    if meta.get("a8_block_size", 128) != 128:
        raise SystemExit(f"{FITQ_MANIFEST}: a8_block_size {meta.get('a8_block_size')} (the engine's A8 blocks: 128)")
    FITQ_NOTE.update(snapshot=meta.get("snapshot"), bpw=meta.get("final_bpw"), sha=str(meta.get("weights_sha256", ""))[:12])
    T = man["tensors"]
    wm = json.load(open(os.path.join(pack, FITQ_INDEX)))["weight_map"]
    by = {}
    for f in sorted(set(wm.values())):
        with open(os.path.join(pack, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if k.startswith("__fitq_"):  # the writer's alignment pads (U8, not in the index)
                if v["dtype"] != "U8" or k in wm:
                    raise SystemExit(f"{f}: {k} ({v['dtype']}) is not an alignment pad")
                continue
            if k not in wm:
                raise SystemExit(f"{f}: {k} is not in {FITQ_INDEX}")
            if wm[k] != f:
                continue
            a, b = v["data_offsets"]
            by[k] = dict(name=k, file=f, offset=8 + n + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                         shape="x".join(map(str, v["shape"])) or "-")
    miss = [k for k in wm if k not in by]
    if miss:
        raise SystemExit(f"{len(miss)} index entries not in their shard, e.g. {miss[0]}")
    out, used = [], set()

    def take(src, name, dtype, dims=None):
        if src not in by:
            raise SystemExit(f"{FITQ_MANIFEST}: {src} is not in {FITQ_INDEX}")
        used.add(src)
        r = dict(by[src])
        if r["dtype"] != dtype or (dims is not None and list(r["dims"]) != list(dims)):
            raise SystemExit(f"{src}: {r['dtype']} {r['dims']}, want {dtype} {dims}")
        r["name"] = name
        out.append(r)
        return r

    lins = {f"self_attn.{x}" for x in ATTN_OUT + ("o_proj",)} | {f"mlp.{x}" for x in ("gate_proj", "up_proj", "down_proj")}
    for name, rec in T.items():
        kind = rec["kind"]
        if kind == "signs":
            continue  # (read through the packed records' sign_in)
        if kind == "exact":
            m = re.match(re.escape(P) + r"layers\.\d+\.(\w+\.\w+)\.weight$", name)
            if name == "lm_head.weight" or name == P + "embed_tokens.weight" or (m and m.group(1) in lins):
                raise SystemExit(f"{name}: kept exact in the pack — this engine runs every trunk linear, the head and "
                                 "the embedding from FITQ records (packed / int8row)")
            if rec["parts"] != {"data": name}:
                raise SystemExit(f"{name}: exact record parts {rec['parts']}")
            take(name, name, rec["dtype"], rec["shape"])
        elif kind == "int8row":
            if name != P + "embed_tokens.weight":
                raise SystemExit(f"{name}: an int8row table (this engine: the embedding only)")
            V, H = rec["shape"]
            take(rec["parts"]["u8"], P + "embed_tokens.q", "U8", [V, H])
            take(rec["parts"]["scale"], P + "embed_tokens.scales", "F16", [V])
        elif kind == "packed":
            if not name.endswith(".weight"):
                raise SystemExit(f"{name}: a packed record not named <linear>.weight")
            key, code, (N, K) = name[:-len(".weight")], rec["code"], rec["shape"]
            if code not in FITQ_WORDS:
                raise SystemExit(f"{name}: code {code!r} (FITQ 2.0: {', '.join(FITQ_WORDS)})")
            u = rec["unit"]
            uh = struct.pack(">f", u).hex()
            if not isinstance(u, float) or struct.unpack(">f", bytes.fromhex(uh))[0] != u:
                raise SystemExit(f"{name}: unit {u!r} is not an exact fp32 value")
            rin, rout = rec["rot_in"], rec["rot_out"]
            head = key == "lm_head"
            vis = key.startswith(VIS)  # (a vision linear: rank 0's tower, output not split — rot_out 1 or 128)
            if rec.get("tile_order") != "input_major" or rin != TILE or \
                    not (rout in (1, TILE) if vis else rout == (1 if head else TILE)):
                raise SystemExit(f"{name}: tile order {rec.get('tile_order')}, rotation in {rin} / out {rout} (this "
                                 f"engine: input_major, 128 / {'1 or 128' if vis else 1 if head else 128})")
            want = {"streams", "s_row"} | ({"out_signs"} if rout > 1 else set())
            if set(rec["parts"]) != want or not rec.get("sign_in"):
                raise SystemExit(f"{name}: parts {sorted(rec['parts'])}, sign_in {rec.get('sign_in')}")
            if key in FCODE:
                raise SystemExit(f"{name}: a second record of {key}")
            FCODE[key] = (code, uh, rin, rout, N, K)
            r = take(rec["parts"]["streams"], f"{key}.streams", "U32", [K // 16, N // 16, FITQ_WORDS[code]])
            r["meta"] = f"fitq:{code}:{uh}:{rin}:{rout}"
            take(rec["parts"]["s_row"], f"{key}.s_row", "F32", [N])
            if rout > 1:
                take(rec["parts"]["out_signs"], f"{key}.out_signs", "U32", [(N + 31) // 32])
            sr = T.get(rec["sign_in"]) or {}
            if sr.get("kind") != "signs" or sr.get("n") != K or sr.get("block") != rin or list(sr.get("parts", {})) != ["bits"]:
                raise SystemExit(f"{name}: sign_in {rec['sign_in']} {sr}")
            take(sr["parts"]["bits"], f"{key}.sign_in", "U32", [(K + 31) // 32])
        else:
            raise SystemExit(f"{name}: record kind {kind} (this engine: packed, int8row, exact, signs)")
    unread = sorted(set(by) - used)
    if unread:
        raise SystemExit(f"{len(unread)} tensors of the index no record reads, e.g. {unread[:3]}")
    return out


def table_fitq(pack):
    """→ rows placed and checked (FORM fitq), per-rank bytes by block"""
    global FORM
    FORM = "fitq"
    fitq_config(pack)
    rows = fitq_rows(pack)
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("two rows of one name")
    shapes = {r["name"]: r["dims"] for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=r.pop("meta", part))
        suf = r["name"].rsplit(".", 1)[-1]
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        elif suf in FITQ_PARTS or suf in EMB_PARTS:
            r["tp"], r["lin"] = fitq_tp(r["name"], rule, shapes), rule
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
    return rows, check(rows)


def fitq_model_check(rows):
    """the pack against config.json: every layer's 8 linears (shapes), 4 norms, the head, the embedding, the final norm,
    the vision tower's layers"""
    t = CFG.get("text_config", CFG)
    H, NL, NQ, NKV, HD, FF, V = (t[k] for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size"))
    sh = {r["name"]: r["dims"] for r in rows}
    want = {"lm_head": (V, H)}
    for l in range(NL):
        p = f"{P}layers.{l}."
        for n in NORMS:
            if sh.get(p + n + ".weight") != [H]:
                raise SystemExit(f"{p}{n}: {sh.get(p + n + '.weight')}, want [{H}]")
        for n, oi in (("self_attn.q_proj", (NQ * HD, H)), ("self_attn.k_proj", (NKV * HD, H)),
                      ("self_attn.v_proj", (NKV * HD, H)), ("self_attn.gate_proj", (NQ * HD, H)),
                      ("self_attn.o_proj", (H, NQ * HD)), ("mlp.gate_proj", (FF, H)), ("mlp.up_proj", (FF, H)),
                      ("mlp.down_proj", (H, FF))):
            want[p + n] = oi
    for k, (o, i) in want.items():
        if k not in FCODE:
            raise SystemExit(f"{k}: no FITQ record")
        if FCODE[k][4:] != (o, i):
            raise SystemExit(f"{k}: FITQ record {FCODE[k][4]} × {FCODE[k][5]}, the model's {o} × {i}")
    extra = sorted(k for k in set(FCODE) - set(want) if not k.startswith(VIS))
    if extra:
        raise SystemExit(f"FITQ records the model has no linear for: {extra[:3]}")
    if sh.get(P + "embed_tokens.q") != [V, H] or sh.get(P + "embed_tokens.scales") != [V]:
        raise SystemExit(f"embedding q {sh.get(P + 'embed_tokens.q')} / scales {sh.get(P + 'embed_tokens.scales')}")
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


def fitq_code_bytes(rows):
    """{code: (linears, bytes of the whole pack: streams + s_row + out_signs)} and the sign records' bytes (unique)"""
    by = defaultdict(lambda: [0, 0])
    for k, v in FCODE.items():
        by[v[0]][0] += 1
    sig = {}
    for r in rows:
        key, part = r["name"].rsplit(".", 1)
        if key in FCODE and part in ("streams", "s_row", "out_signs"):
            by[FCODE[key][0]][1] += r["nbytes"]
        elif key in FCODE and part == "sign_in":
            sig[(r["file"], r["offset"])] = r["nbytes"]
    return by, sum(sig.values())


def main():
    global WORLD
    args = sys.argv[1:]
    if "--world" in args:
        i = args.index("--world")
        WORLD = int(args[i + 1])
        del args[i:i + 2]
    ckpt, out = args[0], args[1]
    if os.path.exists(os.path.join(ckpt, FITQ_MANIFEST)):  # the form: a FITQ 2.0 pack (module doc "FITQ")
        rows, G = table_fitq(ckpt)
    else:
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
    if FORM == "fitq":
        by, sig = fitq_code_bytes(rows)
        print(f"[table] FITQ 2.0 pack (snapshot {FITQ_NOTE.get('snapshot')}, final_bpw {FITQ_NOTE.get('bpw')}, weights "
              f"{FITQ_NOTE.get('sha')}) · {len(FCODE)} packed linears, whole-pack GiB by code: " +
              " · ".join(f"{c} {by[c][1] / 2**30:.3f} ({by[c][0]})" for c in sorted(by, key=lambda c: FITQ_WORDS[c])) +
              f" · signs {sig / 2**20:.2f} MiB · head {FCODE['lm_head'][0]} · embedding int8row")


if __name__ == "__main__":
    main()
