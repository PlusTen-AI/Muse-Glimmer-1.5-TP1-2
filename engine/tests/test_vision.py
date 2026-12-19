#!/usr/bin/env python3
"""test_vision.py — Muse Glimmer 1.5's vision path (engine/src/model/vision.{h,cc}, kernels/vision/tower.cu, the common
vit.cu at head_dim 96, kernels/gemm MXFP8) on one GPU, against the official arithmetic (tools/ref/mg15_tower_ref.py
Tower), plus the common vit attention's old paths (head_dim 64 and 128) against another revision's vit.cu, bit for bit.

  python3 engine/tests/test_vision.py build [--old <dir>]                 compile the bindings only
  python3 engine/tests/test_vision.py u6 --model /models --old <dir>    the speed stream's run (glim-u6): vit64 / vit128
      old paths bitwise (as check), q_rows 128 (P2934) == 64 bitwise at head_dim 64 / 96 / 128 × forms 0 / 1 / 2, the
      tower's three-item call with P2934 / P2935 / P2936 each on and all on == all off on every tap and the output
      (bitwise), then per image size (128 × 128, 32 × 32 patches) the wall ms (median of 3 after a warm-up) and the
      GPU ms of each stage (event marks, mean of 2) all off vs all on, beside each stage's floor
  python3 engine/tests/test_vision.py u9 --model /models                 the glim-u9 run (P2941 pf_mx4: the MXFP8
      prefill GEMM at k ≥ 4096 — fc2 — on 256 × 128 warp-specialized tiles): the three-item call with the u6 patches on
      and each --bits state (default P2941) == the u6 patches alone on every tap and the output (bitwise), then per
      image size (128 × 128, 32 × 32) the wall ms and the stage ms of each --ms state beside the floors (u6's report); no
      vit checks (vit untouched)
  python3 engine/tests/test_vision.py check --model /models [--old <dir>]  one run of what decides:
      vit64 / vit128  (--old: a folder holding that revision's kernels/vision/vit.{h,cu}) random qkv, sequences 100 / 64
              / 257 rows, GLM's shape {16, 3072, 1024, 2048, 1024} at 64 and Nano's {16, 6144, 2048, 4096, 2048} at 128,
              forms base / P901 / P902 — this tree's build bitwise the old one's
      vit96   the attention alone at 16 × 96 on random qkv (sequences 300 / 1024 / 37): rms error vs fp32 SDPA ≤ 1.25 × the
              served bf16 SDPA's
      tower   one call of three items: an image 1568 × 1176 px (84 × 112 patches: 3 × 4 windows, partial ones), a video
              of 8 frames 336 × 224 (4 groups of 16 × 24 patches: pooled), an image 420 × 616 (44 × 30) — synthetic
              pictures through the processor's normalization and patch layout (resizing is the server's):
              order   the engine's window order = transformers' get_vision_window_index, bitwise
              rope    the engine's cos / sin tables bitwise torch's (cos / sin of fp32(pos) · inv on the GPU, bf16) on its
                      inverse frequencies, and those within 1 ulp of this torch's module buffer (cpu pow: torch builds
                      differ there; the counts printed)
              kernels every stage on the engine's own previous tap: rms error vs the fp32 op ≤ 1.25 × the served bf16 op's
              end     the output rows' rms error vs the fp32 forward ≤ 1.25 × the served bf16 forward's
              batch   the small image alone and the video alone: their rows bitwise their rows in the three-item call
                      (batch invariance; the image alone from bf16 rows, the call from server/media.py's uint8 rows +
                      table: the two input paths agree), and the three-item call again bitwise (run to run)
              hooks   the staging copy and put_rows bitwise
      ms      one encode each of the largest image (1792 × 1792 px = 128 × 128 patches, 4096 rows) and a 448 × 448 one
              (32 × 32): median of 3 after a warm-up, beside the FLOP floor (MXFP8 at 206 TFLOPS measured, bf16 at 103
              assumed) — the speed stage's starting number, decides nothing here
  <model>: the checkpoint folder; the table: <work>/dev/vision/table.tsv (written here from the file headers, every
  vision tensor `rep`)."""
import argparse
import contextlib
import hashlib
import io
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(HERE)  # engine/
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "tools", "ref"))
import mg15_tower_ref as R  # noqa: E402

WD = "/work/dev/vision" if os.path.isdir("/work") else "/tmp"
SRC = ["src/model/vision.cc", "src/kernels/vision/tower.cu", "src/kernels/vision/vit.cu", "src/kernels/gemm/gemm.cu",
       "src/core/weights.cc", "src/model/patches.cc"]
BF = torch.bfloat16
PEAK_MX, PEAK_BF = 206e12, 103e12  # GB10: FP8 block-scaled MMA (measured), bf16 MMA (assumed half)


def mod():
    os.makedirs(WD, exist_ok=True)
    log = f"{WD}/vision-build.log"
    try:
        return ext.load("vision_test", SRC, log=log, ldflags=["-lcuda"])
    except Exception as x:  # noqa: BLE001
        print(f"[vision] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


_VIT = {}


def vit_mod(tag, inc_first=None):
    """the vit binding over this tree's vit.cu (tag new) or another revision's (tag old: its folder first); built and
    imported once a process"""
    if tag in _VIT:
        return _VIT[tag]
    from torch.utils import cpp_extension
    inc = ([inc_first] if inc_first else []) + [os.path.join(ROOT, "src")]
    src = [os.path.join(ROOT, "tests", "bind", "vit_test.cpp"), os.path.join(inc[0], "kernels", "vision", "vit.cu")]
    bdir = os.path.join(ext.CACHE, f"vit_{tag}")
    os.makedirs(bdir, exist_ok=True)
    os.makedirs(WD, exist_ok=True)
    buf, t = io.StringIO(), time.time()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=f"{ext.nm.SHORT}_vit_{tag}", sources=src, extra_include_paths=inc,
                                   build_directory=bdir, extra_cflags=["-O3", "-std=c++17", "-fvisibility=hidden"] +
                                   ext.NAMES, extra_cuda_cflags=ext.FLAGS + ["-Xcompiler", "-fvisibility=hidden"],
                                   with_cuda=True, verbose=True)
    except Exception as x:  # noqa: BLE001
        with open(f"{WD}/vit-{tag}-build.log", "w") as f:
            f.write(buf.getvalue())
        print(f"[vision] vit {tag} build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {WD}/vit-{tag}-build.log")
        sys.exit(1)
    print(f"[vision] built vit_{tag} ({src[1]}) · {time.time() - t:.0f} s")
    _VIT[tag] = m
    return m


def model_dir(model):
    import names
    d = os.path.join(model, names.CKPT)
    return d if os.path.isdir(d) else model


def table(model):
    """a tensor table of the vision tensors (every one `rep`) → table path"""
    os.makedirs(WD, exist_ok=True)
    path = f"{WD}/table.tsv"
    cols = "name file offset nbytes dtype shape layer block part tp lin".split()
    with open(path, "w") as fo:
        fo.write("\t".join(cols) + "\n")
        for f in R.shard_files(model):
            n, hdr = R.header(f)
            for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
                if k == "__metadata__" or not k.startswith(R.KEYS):
                    continue
                a, b = v["data_offsets"]
                row = dict(name=k, file=os.path.relpath(f, model), offset=8 + n + a, nbytes=b - a, dtype=v["dtype"],
                           shape="x".join(map(str, v["shape"])) or "-", layer=-1, block="vision", part="-", tp="rep",
                           lin="-")
                fo.write("\t".join(str(row[c]) for c in cols) + "\n")
    return path


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def ref_attn(qkv, seqs, heads, hd, dtype):
    """per sequence SDPA on qkv rows (q ‖ k ‖ v head-major) in dtype → [rows, heads·hd] fp32"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    D = heads * hd
    q, k, v = (qkv[:, i * D:(i + 1) * D].to(dtype).reshape(-1, heads, hd).transpose(0, 1) for i in range(3))
    out, s0 = [], 0
    be = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if dtype == BF else [SDPBackend.EFFICIENT_ATTENTION]
    for s in seqs:
        with sdpa_kernel(be):
            o = torch.nn.functional.scaled_dot_product_attention(q[None, :, s0:s0 + s], k[None, :, s0:s0 + s],
                                                                 v[None, :, s0:s0 + s], scale=hd ** -0.5)[0]
        out.append(o.transpose(0, 1).reshape(s, D).float())
        s0 += s
    return torch.cat(out)


def check_vit(a):
    ok = True
    new = vit_mod("new")
    g = torch.Generator(device="cuda").manual_seed(5)
    if a.old:
        old = vit_mod("old", os.path.abspath(a.old))
        seqs = [100, 64, 257]
        for hd, (ld, ok_, ov, lo) in ((64, (3072, 1024, 2048, 1024)), (128, (6144, 2048, 4096, 2048))):
            qkv = (torch.randn(sum(seqs), ld, device="cuda", generator=g) * 2).to(BF)
            same = []
            for form in (0, 1, 2):
                on = new.attn(qkv, seqs, 16, ok_, ov, lo, hd, form, 64, False)
                oo = old.attn(qkv, seqs, 16, ok_, ov, lo, hd, form, 64, False)
                same.append(torch.equal(on.view(torch.int16), oo.view(torch.int16)))
                print(f"[vision] vit{hd} form {form}: new {sha(on)} · old {sha(oo)} · {'bitwise' if same[-1] else 'DIFFER'}")
            ok &= all(same)
    else:
        print("[vision] vit64 / vit128: no --old, not compared")
    seqs = [300, 1024, 37]
    qkv = (torch.randn(sum(seqs), 4608, device="cuda", generator=g) * 1.5).to(BF)
    eng = new.attn(qkv, seqs, 16, 1536, 3072, 1536, 96, 0, 64, False).float()
    t32, s16 = ref_attn(qkv, seqs, 16, 96, torch.float32), ref_attn(qkv, seqs, 16, 96, BF)
    er, sr = R.rel(eng, t32)[1], R.rel(s16, t32)[1]
    good = er <= R.BF16_MARGIN * sr
    ok &= good
    print(f"[vision] vit96 (16 × 96, seqs {seqs}) rms rel vs fp32 SDPA: engine {er:.2e} · served bf16 {sr:.2e} "
          f"(× {er / max(sr, 1e-30):.2f}) · {'ok' if good else 'FAIL'}")
    return ok


def check_q128(forms=("q128",)):
    """P2934 q_rows 128 / P2939 turns == the base (q_rows 64), bitwise, head_dim 64 / 96 / 128 × forms 0 / 1 / 2
    (sequences with partial tiles, one under a tile, exact tile multiples)"""
    new = vit_mod("new")
    g = torch.Generator(device="cuda").manual_seed(7)
    ok = True
    for hd, (ld, ok_, ov, lo), seqs in ((64, (3072, 1024, 2048, 1024), [100, 64, 257, 5]),
                                        (96, (4608, 1536, 3072, 1536), [300, 1024, 37, 130, 5, 128, 192]),
                                        (128, (6144, 2048, 4096, 2048), [100, 64, 257, 5])):
        qkv = (torch.randn(sum(seqs), ld, device="cuda", generator=g) * 2).to(BF)
        for form in (0, 1, 2):
            a64 = new.attn(qkv, seqs, 16, ok_, ov, lo, hd, form, 64, False)
            for fm in forms:
                ax = new.attn(qkv, seqs, 16, ok_, ov, lo, hd, form, 128, fm == "turns")
                same = torch.equal(a64.view(torch.int16), ax.view(torch.int16))
                ok &= same
                print(f"[vision] vit{hd} form {form} {fm} vs q_rows 64 (seqs {seqs}): {'bitwise' if same else 'DIFFER'}")
    return ok


U6_PATCHES = ("vit_q128", "vis_fc1_q8", "vis_ln_q8", "vis_fc1_w4", "vis_rope_v", "vit_turns", "vit_q8out")
U9_PATCHES = ("pf_mx4",)  # glim-u9: P2941 (the tower's MXFP8 prefill GEMM at k ≥ 4096: fc2)


def u6_state(spec):
    """'off' → none, 'all' → every U6 patch, 'all+a+b' → every U6 patch and a, b, else '+'-joined names"""
    if spec == "off":
        return ()
    if spec == "all" or spec.startswith("all+"):
        return U6_PATCHES + tuple(x for x in spec.split("+")[1:] if x)
    return tuple(spec.split("+"))


def set_u6(m, on):
    for n in U6_PATCHES + U9_PATCHES:
        m.set_patch(n, n in on)


def stage_floor(side):
    """floor ms of each stage of one encode of a side × side image: FLOPs at the MMA peaks (MXFP8 206, bf16 103 TFLOPS),
    the memory-bound ops' bytes at 237 GB/s (base form; ln1 / fc1 with their q8 forms' bytes noted in u6_report)"""
    P, L = side * side, side * side // 4
    D, I, nf = R.DEPTH, R.INTER, sum(R.LAYER_FULL)
    nw = D - nf
    win = [min(32, side - r) * min(32, side - c) for r in range(0, side, 32) for c in range(0, side, 32)]
    per = 4.0 * R.HD * R.HEADS
    BW = 237e9
    f = {"patch": 2.0 * P * 1216 * R.DIM / PEAK_BF,
         "qkv": D * 2.0 * P * R.DIM * 3 * R.DIM / PEAK_MX, "proj": D * 2.0 * P * R.DIM * R.DIM / PEAK_MX,
         "fc2": D * 2.0 * P * I * R.DIM / PEAK_MX, "fc1": D * 2.0 * P * R.DIM * I / PEAK_BF,
         "attn.full": nf * per * P * P / PEAK_BF, "attn.win": nw * per * sum(s * s for s in win) / PEAK_BF,
         "adapter": 2.0 * L * (R.SHUF * R.PROJ + R.PROJ * R.PROJ) / PEAK_BF,
         "projection": 2.0 * L * R.PROJ * R.OUT / PEAK_BF,
         "upload+pack": P * (1176 * 2 + 2432) / BW, "pos_ln": P * 6144 / BW,
         "ln1": D * P * 12288 / BW, "qkv.q": D * P * (3072 + 1584) / BW, "rope": D * P * 12288 / BW,
         "proj.q": D * P * (3072 + 1584) / BW, "ln2": (D + 1) * P * 12288 / BW,
         "fc2.q": D * P * (2 * I + I + I // 32) / BW, "shuffle": (P * 3072 + L * 12288) / BW,
         "rms": L * 26624 / BW}
    return {k: v * 1e3 for k, v in f.items()}


def u6_ms(m, side, tag):
    it = R.image_item(R.synthetic(side * 14, side * 14, 3))
    ms = m.time_encode(as_args([it]), 4)[1:]
    st = dict(m.prof_encode(as_args([it]), 2))
    print(f"[vision] u6 ms {tag} image {side}×{side} patches: wall median {statistics.median(ms):.1f} ms (min "
          f"{min(ms):.1f}, max {max(ms):.1f}) · GPU stages {sum(v for k, v in st.items() if k != 'host maps'):.1f} ms "
          f"· host maps {st.get('host maps', 0.0):.1f} ms")
    return statistics.median(ms), st


def u6_report(side, res):
    """res: [(state, (wall ms, {stage: ms}))] of one image size — a column a state"""
    fl = stage_floor(side)
    names = []
    for _, (_, st) in res:
        names += [k for k in st if k not in names]
    print(f"[vision] u6 stages {side}×{side} ({side * side} patches): stage · " +
          " · ".join(f"{n} ms (×floor)" for n, _ in res) + " · floor ms")
    for k in names:
        f = fl.get(k, 0.0)
        cols = "".join(f" {st.get(k, 0.0):9.2f} ({st.get(k, 0.0) / f if f else 0:5.2f})" for _, (_, st) in res)
        print(f"[vision]   {k:12s}{cols} {f:9.2f}")
    tot_fl = floor_ms([(1, side, side, False)])
    print(f"[vision] u6 total {side}×{side}: wall " + " · ".join(f"{n} {w:.1f} ms (× {w / tot_fl:.2f})" for n, (w, _) in res) +
          f" · FLOP floor {tot_fl:.1f} ms")


FC1_FORMS = ["k_gemm geluQ", "k_gemm4 geluQ (P2937)"]


def bench_fc1(m):
    """block 0's fc1 at 4096 rows (a tower MLP pass): ms a call by kernel / epilogue / knockout (decides nothing alone:
    where fc1's time goes)"""
    M = 4096
    fl = 2.0 * M * R.DIM * R.INTER / PEAK_BF * 1e3
    for f, name in enumerate(FC1_FORMS):
        ms = m.bench_fc1(f, M, 20)
        print(f"[vision] fc1 bench M {M}: {name:28s} {ms:7.3f} ms · floor {fl:.3f} · × {ms / fl:.2f}")


def run_u6(a, base="off"):
    """u6 (base 'off': the vit checks, then the tower states vs all off) / u9 (base 'all': no vit checks, the tower
    states vs the u6 patches alone)"""
    ok = True
    if a.what == "u6":
        ok &= check_vit(a)
        ok &= check_q128(tuple(x for x in a.vit_forms.split(",") if x))
    m = mod()
    md = model_dir(a.model)
    gib = m.init(md, table(md), 4096)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + buffers of its own)")
    imgA = R.image_item(R.synthetic(1568, 1176, 1))
    vid = R.video_item(np.stack([R.synthetic(336, 224, 10 + s) for s in range(8)]))
    imgB = R.image_item(R.synthetic(420, 616, 2))
    items = [imgA, vid, imgB]
    set_u6(m, u6_state(base))
    print(f"[vision] u6 patches at the base state ({base}): " +
          ", ".join(f"{n} {m.patch_on(n)}" for n in U6_PATCHES + U9_PATCHES))
    out0, _ = m.encode(as_args(items), True)
    ref = dict(m.taps())
    for spec in a.bits.split(","):
        on = u6_state(spec)
        set_u6(m, on)
        out, _ = m.encode(as_args(items), True)
        tp = dict(m.taps())
        bad = [k for k in ref if not torch.equal(ref[k].view(torch.int16), tp[k].view(torch.int16))]
        same = torch.equal(out.view(torch.int16), out0.view(torch.int16)) and not bad and set(tp) == set(ref)
        ok &= same
        print(f"[vision] u6 bits {'+'.join(on)} vs {base}: out {'bitwise' if torch.equal(out.view(torch.int16), out0.view(torch.int16)) else 'DIFFER'} "
              f"· {len(ref) - len(bad)} / {len(ref)} taps bitwise{(' · differ: ' + ', '.join(bad[:6])) if bad else ''} · "
              f"{'ok' if same else 'FAIL'}")
        del tp
    del ref
    torch.cuda.empty_cache()
    if a.bench_fc1:
        bench_fc1(m)
    for side in ((128, 32) if a.ms else ()):
        res = []
        for spec in a.ms.split(","):
            set_u6(m, u6_state(spec))
            res.append((spec, u6_ms(m, side, spec)))
        u6_report(side, res)
    m.close()
    return ok


def as_args(items, key="bytes"):
    """the binding's items: the processor's uint8 rows (server/media.py's form, the default) or the bf16 rows"""
    return [(it[key], it["t"], it["h"], it["w"], it["video"]) for it in items]


def floor_ms(grids_video):
    """FLOP floor of one encode: grids [(t, h, w, video)]"""
    mx = bf = at = 0.0
    for t, h, w, video in grids_video:
        P = t * h * w
        L = P // (16 if video else 4)
        mx += 2.0 * P * R.DIM * (3 * R.DIM + R.DIM + R.INTER) * R.DEPTH
        bf += 2.0 * P * R.DIM * R.INTER * R.DEPTH + 2.0 * P * 1216 * R.DIM
        bf += 2.0 * L * (R.SHUF * R.PROJ + R.PROJ * R.PROJ + R.PROJ * R.OUT)
        win = [min(32, h - r) * min(32, w - c) for r in range(0, h, 32) for c in range(0, w, 32)]
        per = 4.0 * R.HD * R.HEADS
        at += t * per * (sum(s * s for s in win) * sum(not f for f in R.LAYER_FULL) + (h * w) ** 2 * sum(R.LAYER_FULL))
    return 1e3 * (mx / PEAK_MX + (bf + at) / PEAK_BF)


def check_tower(a):
    m = mod()
    md = model_dir(a.model)
    tbl = table(md)
    gib = m.init(md, tbl, 4096)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + buffers of its own)")
    imgA = R.image_item(R.synthetic(1568, 1176, 1))
    vid = R.video_item(np.stack([R.synthetic(336, 224, 10 + s) for s in range(8)]))
    imgB = R.image_item(R.synthetic(420, 616, 2))
    items = [imgA, vid, imgB]
    out, off = m.encode(as_args(items), True)
    taps = dict(m.taps())
    P = sum(it["t"] * it["h"] * it["w"] for it in items)
    print(f"[vision] items image {imgA['h']}×{imgA['w']} + video {vid['t']}×{vid['h']}×{vid['w']} + image "
          f"{imgB['h']}×{imgB['w']} = {P} patches → {out.shape[0]} output rows (offsets {off})")
    ok = True
    if a.tail_only:  # (the checks before batch already passed in a run of this code: their log)
        return tail_checks(m, items, out, off, True)
    # window order
    win, _ = R.window_index([(it["t"], it["h"], it["w"]) for it in items])
    o_ok = m.window_order() == win.tolist()
    ok &= o_ok
    print(f"[vision] window order vs get_vision_window_index: {'bitwise' if o_ok else 'DIFFER'}")
    # rope tables
    inv, cos, sin = m.rope()
    want_inv = R.inv_freq()  # this torch's (the engine's constants are torch 2.15's on the cpu)
    ulp = (inv.view(torch.int32) - want_inv.view(torch.int32)).abs()
    f = torch.arange(cos.shape[0], device="cuda").float()[:, None] * inv.cuda()[None, :]
    nc = int((cos.view(torch.int16) != f.cos().to(BF).view(torch.int16)).sum())
    ns = int((sin.view(torch.int16) != f.sin().to(BF).view(torch.int16)).sum())
    fw = torch.arange(cos.shape[0], device="cuda").float()[:, None] * want_inv.cuda()[None, :]
    nw = int((cos.view(torch.int16) != fw.cos().to(BF).view(torch.int16)).sum() +
             (sin.view(torch.int16) != fw.sin().to(BF).view(torch.int16)).sum())
    r_ok = int(ulp.max()) <= 1 and nc == 0 and ns == 0
    ok &= r_ok
    print(f"[vision] rope: inv_freq vs this torch's: {int((ulp > 0).sum())} of 24 differ (max {int(ulp.max())} ulp) · the "
          f"tables vs torch on the engine's inv: cos {nc} / sin {ns} of {cos.numel()} differ · vs this torch's inv: {nw} · "
          f"{'ok' if r_ok else 'FAIL'}")
    # kernels: every stage on the engine's own input
    torch.backends.cuda.matmul.allow_tf32 = False
    sd = R.load_vision_state(md)
    W = R.Tower.weights(sd, "cuda")
    del sd
    names = R.stage_names()
    t16, t32 = R.Tower(W, "cuda", BF), R.Tower(W, "cuda", torch.float32)
    loc16 = t16.local(items, taps)
    loc32 = t32.local(items, taps)
    rows = R.stage_gate(taps, loc16, loc32, names)
    del loc16, loc32
    key = ("patch", "embed", "block0", "block3", "block25", "block49", "post", "shuffled", "adapter", "proj", "out")
    worst = (0.0, "")
    for k, er, sr, bit, good in rows:
        worst = max(worst, (er / max(sr, 1e-30), k))
        if k in key or not good:
            print(f"[vision] kernel {k:8s} on the engine's input, rms rel vs fp32 op: engine {er:.2e} · served {sr:.2e} "
                  f"(× {er / max(sr, 1e-30):.2f}) · bitwise vs served {bit * 100:5.1f} % · {'ok' if good else 'FAIL'}")
    kok = all(r[4] for r in rows)
    ok &= kok
    print(f"[vision] kernels: worst engine / served {worst[0]:.2f} ({worst[1]}) · {'OK' if kok else 'FAIL'} "
          f"(≤ {R.BF16_MARGIN}) · served SDPA {t16.sdpa_used}, fp32 SDPA {t32.sdpa_used}")
    # the whole forward
    ref32 = t32.run(items)
    ref16 = t16.run(items)
    for k in ("embed", "block0", "block25", "block49", "post", "shuffled", "proj"):
        print(f"[vision] carried  {k:8s} rms rel vs fp32: engine {R.rel(taps[k], ref32[k])[1]:.2e} · served "
              f"{R.rel(ref16[k], ref32[k])[1]:.2e}")
    er, sr, bar, good = R.end_gate(out, ref32["out"], ref16["out"])
    ok &= good
    print(f"[vision] end (out) rms rel vs fp32: engine {er:.2e} · served {sr:.2e} (× {er / max(sr, 1e-30):.2f}) · "
          f"{'OK' if good else 'FAIL'} (≤ {bar:.2e})")
    del ref16, ref32, t16, t32, W
    torch.cuda.empty_cache()
    return tail_checks(m, items, out, off, ok)


def tail_checks(m, items, out, off, ok):
    imgB, vid = items[2], items[1]
    # batch invariance, run to run
    again, _ = m.encode(as_args(items), False)
    rr = torch.equal(again.view(torch.int16), out.view(torch.int16))
    aloneB, _ = m.encode(as_args([imgB], "pix"), False)  # (the bf16 rows: also the byte path = the bf16 path)
    batB = torch.equal(aloneB.view(torch.int16), out[off[2]:].view(torch.int16))
    aloneV, _ = m.encode(as_args([vid]), False)
    batV = torch.equal(aloneV.view(torch.int16), out[off[1]:off[2]].view(torch.int16))
    # staging, put_rows (the last encode: the video alone)
    sg = m.stage(5, 60, 7, 67)  # (the video alone: 96 rows)
    stg = torch.equal(sg[7:67].view(torch.int16), aloneV[5:65].view(torch.int16))
    e = torch.randn(300, R.OUT, device="cuda").to(BF)
    ridx = torch.tensor([3, 50, 299], dtype=torch.int32, device="cuda")
    src = aloneV[:3].contiguous()
    e1, e2 = e.clone(), e.clone()
    m.put_rows(e1, ridx, src, False)
    m.put_rows(e2, ridx, src, True)
    keep = torch.ones(300, dtype=torch.bool, device="cuda")
    keep[ridx.long()] = False
    hook = (torch.equal(e1[ridx.long()].view(torch.int16), src.view(torch.int16)) and
            bool((e2[ridx.long()] == 0).all()) and torch.equal(e1[keep], e[keep]) and torch.equal(e2[keep], e[keep]))
    ok &= rr and batB and batV and stg and hook
    print(f"[vision] run to run bitwise {rr} · image B alone (bf16 rows) bitwise its rows (byte rows) {batB} · video alone "
          f"bitwise its rows {batV} "
          f"· staging {stg} · put_rows {hook}")
    # ms (decides nothing here: the speed stage's start)
    for side in (128, 32):
        it = R.image_item(R.synthetic(side * 14, side * 14, 3))
        ms = m.time_encode(as_args([it]), 4)[1:]
        fl = floor_ms([(1, side, side, False)])
        med = statistics.median(ms)
        print(f"[vision] ms image {side * 14}×{side * 14} px ({side * side} patches, {side * side // 4} rows): median "
              f"{med:.1f} ms (min {min(ms):.1f}, max {max(ms):.1f}) · floor {fl:.1f} ms · × {med / fl:.2f}")
    m.close()
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check", "u6", "u9"])
    ap.add_argument("--model", default="/models")
    ap.add_argument("--old", default="", help="a folder with another revision's kernels/vision/vit.{h,cu}")
    ap.add_argument("--bits", default="all", help="u6: patch states compared with all off on every tap (comma list of "
                    "'all' or '+'-joined names)")
    ap.add_argument("--ms", default="off,all", help="u6: patch states timed (comma list: off, all, '+'-joined names)")
    ap.add_argument("--bench-fc1", action="store_true", help="u6: fc1's kernel / epilogue / knockout bench")
    ap.add_argument("--vit-forms", default="q128,turns", help="u6: vit forms compared with q_rows 64 (q128, turns)")
    ap.add_argument("--tail-only", action="store_true",
                    help="only batch / run to run / hooks / ms (after a run whose earlier checks passed)")
    a = ap.parse_args()
    if a.what == "build":
        mod()
        vit_mod("new")
        if a.old:
            vit_mod("old", os.path.abspath(a.old))
        print("[vision] built")
        sys.exit(0)
    if a.what == "u9":
        if a.bits == "all":
            a.bits = "all+pf_mx4"
        if a.ms == "off,all":
            a.ms = "all,all+pf_mx4"
        ok = run_u6(a, "all")
        print(f"[vision] {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    if a.what == "u6":
        ok = run_u6(a)
        print(f"[vision] {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    ok = True if a.tail_only else check_vit(a)
    ok &= check_tower(a)
    print(f"[vision] {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
