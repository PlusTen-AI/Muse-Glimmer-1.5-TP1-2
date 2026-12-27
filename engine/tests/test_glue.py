#!/usr/bin/env python3
"""test_glue.py — the glue family (engine/src/kernels/glue), one GPU run:
1. norm_weight == fp32(w) + 1 / fp32(w) (bits)
2. embed_gather vs muse-inference's NVFP4 embedding in torch (bits; executorch backends/cuda @3c0b0e2a
   triton/kernels/nvfp4_quantized_gemm.py:1509-1538 with DIV_PTS: bf16(e2m1 · fl(e4m3 / gs)), gs the embedding's
   global scale as muse's converter makes it — examples/models/muse-glimmer loaders/convert_hf_checkpoint.py:433-485):
   the checkpoint's own rows when /models holds it (64 token ids: 0 … 199999, the specials 200000 / 200008 / 201818 /
   202047), else random codes; a vocabulary part (v0 > 0: ids outside → 0 rows)
3. embed_out / post_add_norm / rms_norm vs the transformers form in torch (MuseGlimmerRMSNorm / CenteredRMSNorm, the
   sandwich: fp32 norm, × (1 + w), one rounding, bf16 add) — share of values differing < 0.2 % (the sum order: a
   last-bit rstd) and rel rms < 1e-3 (max rel as info: a 1-ulp z under a cancelling h + z is large relative to h');
   media rows taken as is; zero rows (ε 1e-8); a row alone == inside the batch (bits)
3b. --ref DIR (tools/ref/mg15_ref.py's dumps, short and doc_long): embed_gather on the kept rows' ids == embed_raw
   (bits), embed_out vs embed and L0.a, and every layer's two boundaries from the dump's own inputs — (y, h_prev) →
   h1, m and (z, h1) → h, the next layer's a (the last: hN) — same bounds as 3
3c. post_add_norm with the ablit edit ([model] ablit: a ← a − s·v·(vᵀa) before the post norm; --ablit FILE = OpenUncensored's
   abliteration_edit.safetensors: three writers' V / s, their gain as w_post and the direction r; else a random unit r,
   v = w_post ⊙ r normalized, s 1): off (ab_v empty) == post_add_norm (bits); on vs the torch form (a' = a − s·v·(vᵀa)
   fp32, then the boundary) — the bounds of 3; with h = 0 (h' = z exactly) every row's |rᵀz| / ‖z‖ ≤ 5e-4 (the edit
   removes r after the norm; Mac calibration 12-19: ≤ 8.5e-5 from bf16 z), a row with a planted v component > 0.1 off;
   a row alone (dec form) == inside the batch (bits)
3d. P4733 ffn_inq × ablit: post_add_norm_q (the boundary + the FFN input's NVFP4 bytes, gate ‖ up's gs / rgs from the
   checkpoint's layer-0 input_scale, os_div on — the engine's muse form) == post_add_norm(_ab) + gemm_act_quant_nv4 (the
   ffn_inq-off path) — h, x, codes, scales bitwise; ablit off and on (3c's writers); x not written (the engine's form)
   and a row alone (dec form) the same; and the off path's codes / scales == muse's torch quantizer (nvfp4_tensor.py
   _activation_reference: os = gs / bs, +0 codes where bs = 0) on the same x
3e. P4739 fitq_a8in (the FITQ form): post_add_norm_a8 (the boundary + the next FITQ linears' A8 operand, packed rows
   [a | s | S] in a 13,312-byte row) == post_add_norm(_ab)'s h and, on its x, FORMAT.md §4's operand as common quant_k
   makes it (test_fitqd.py's numpy reference: x · σ_in, fwht128's butterflies, · kHad each fp32; amax, fl(127 / amax),
   rne, fl(amax / 127); S: 32 fma chains then the xor butterfly) — a, s, S bitwise; ablit off and on; a row alone (dec
   form) the same
4. logit_softcap vs muse's _soft_cap in fp32 torch (model/model.py:690-694 on the head's bf16 value: fl(bf16(z) ·
   0.196…) not rounded, / 20 → tanh → × 20), −inf past vreal
5. ms (L2 flushed, CUDA events, median of 7) vs the bytes floor at 237.6 GB/s: post_add_norm at M 1 / 4 / 16 / 64 /
   8192, embed_gather + embed_out at M 64 / 8192, logit_softcap 16 / 64 rows × 101,024 (TP2's head half)
  tools/agent.sh s2c --gpu python3 engine/tests/test_glue.py      (--build: compile only; --no-time)"""
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-glue.log")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--model", default="/models", help="the checkpoint folder (real embedding rows / norm weights if there)")
ap.add_argument("--ref", default="", help="the reference dumps' folder (3b)")
ap.add_argument("--ablit", default="", help="OpenUncensored's abliteration_edit.safetensors (3c; else a random v)")
a = ap.parse_args()
m = ext.load("glue", ["src/kernels/glue/glue.cu", "src/kernels/gemm/gemm.cu", "src/core/weights.cc", "src/model/patches.cc"],
             log=a.log, ldflags=["-lcuda"])  # (gemm.cu: 3d's ffn_inq-off quantization, gemm_act_quant_nv4)
if a.build:
    print("[glue] built", flush=True)
    sys.exit(0)
dev = "cuda"
BF, U8, I32, F8 = torch.bfloat16, torch.uint8, torch.int32, torch.float8_e4m3fn
H, V = m.H, 202048
BW = 237.6e9
MULT = torch.tensor(0.19611613513818404, dtype=torch.float32, device=dev)
CAP = 20.0
fails = []
g0 = torch.Generator(device=dev).manual_seed(7)


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def check(tag, ok, msg):
    say(tag, ("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(tag)


def same_bits(x, y):
    return torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


def cmp_stats(got, ref):  # (values differing, values, Σ(got − ref)², Σ ref², max rel (|ref| ≥ 1e-3 as the floor), NaN)
    gv, rv = got.double(), ref.double()
    bad = gv != rv
    rel = ((gv - rv).abs() / rv.abs().clamp(min=1e-3)).max().item()
    return [bad.sum().item(), bad.numel(), (gv - rv).pow(2).sum().item(), rv.pow(2).sum().item(), rel,
            bool(torch.isnan(gv).any().item())]


def cmp_judge(tag, st, share=2e-3):
    nb, n, se, sr, rel, nan = st
    rr = (se / max(sr, 1e-300)) ** 0.5
    check(tag, nb / n < share and rr < 1e-3 and not nan,
          f"{nb} / {n} values differ, rel rms {rr:.1e} (max rel {rel:.4f}, info)")


def cmp_bf(tag, got, ref, share=2e-3):
    cmp_judge(tag, cmp_stats(got, ref), share)


# ---- the checkpoint (optional): real embedding rows and layer-0 / final norm weights -----------------------------------
ck = None
idx = os.path.join(a.model, "model.safetensors.index.json")
if os.path.exists(idx):
    from safetensors import safe_open
    wm = json.load(open(idx))["weight_map"]
    _open = {}

    def tensor(name, rows=None):
        f = wm[name]
        if f not in _open:
            _open[f] = safe_open(os.path.join(a.model, f), "pt")
        if rows is None:
            return _open[f].get_tensor(name)
        sl = _open[f].get_slice(name)
        one = [sl[r:r + 1][0] for r in rows]  # 1-byte types (U8 codes, F8_E4M3 scales) stacked as bytes
        return torch.stack([t.view(torch.uint8) if t.element_size() == 1 else t for t in one])
    ck = tensor
    say("glue", f"checkpoint rows from {a.model}")
else:
    say("glue", f"no checkpoint at {a.model}: random codes and weights")

P = "model.language_model."


def norm_w(name, offset):  # (bf16 weight [H], fp32 w' as the reference uses it)
    w = ck(P + name).to(dev) if ck else (0.3 * torch.randn(H, device=dev, generator=g0)).to(BF)
    return w, w.float() + (1.0 if offset else 0.0)


# ---------------------------------------------------------------------------------------------------- 1. norm weights
W = {}
for name, off in (("layers.0.input_layernorm.weight", True), ("layers.0.post_attention_layernorm.weight", True),
                  ("layers.0.pre_feedforward_layernorm.weight", True), ("norm.weight", False)):
    w, wr = norm_w(name, off)
    out = torch.empty(H, device=dev)
    m.norm_weight(w, off, out)
    check(f"norm_weight {name.split('.')[-2]}", torch.equal(out, wr), f"== fp32(w){' + 1' if off else ''} (bits)")
    W[name.split(".")[-2]] = out
w_in, w_post, w_pre, w_fin = W["input_layernorm"], W["post_attention_layernorm"], W["pre_feedforward_layernorm"], W["norm"]


# ---------------------------------------------------------------------------------------------------- 2. embedding
LUT = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=dev)


def emb_ref(codes, scales, gs):  # muse _embedding (DIV_PTS): vals · fl(scale.float() / gs) → bf16
    rows = codes.shape[0]
    c = torch.empty(rows, H, dtype=U8, device=dev)
    c[:, 0::2] = codes & 0x0F
    c[:, 1::2] = codes >> 4
    mag = LUT[(c & 0x7).long()]
    vals = torch.where(c & 0x8 != 0, -mag, mag)
    eff = scales.view(F8).float() / gs.float()
    return (vals.view(rows, H // 16, 16) * eff.unsqueeze(-1)).view(rows, H).to(BF)


def muse_gs(ws2):  # muse's global scale of a group (convert_hf_checkpoint.py:440, 323-327 — the engine's load.cc muse_scale)
    amax = (ws2.float().reshape(()).cpu() * 2688.0).bfloat16()
    return (torch.reciprocal(amax.float().clamp(min=1e-12)) * 2688.0).reshape(1).to(dev)


toks = list(range(0, 200000, 3301))[:59] + [200000, 200008, 201818, 202047, 199999]
if ck:
    codes = ck(P + "embed_tokens.weight", toks).to(dev)
    scales = ck(P + "embed_tokens.weight_scale", toks).view(U8).to(dev)
    gsc = muse_gs(ck(P + "embed_tokens.weight_scale_2"))
else:
    codes = torch.randint(0, 256, (len(toks), H // 2), dtype=U8, device=dev, generator=g0)
    scales = (torch.rand(len(toks), H // 16, device=dev, generator=g0) * 300 + 1).to(F8).view(U8)
    gsc = muse_gs(torch.tensor(1.3e-3))
n = len(toks)
tk = torch.arange(n, dtype=I32, device=dev)  # the sampled rows as a table of their own
e = torch.empty(n, H, dtype=BF, device=dev)
m.embed_gather(tk, codes, scales, gsc, 0, e, False)
er = emb_ref(codes, scales, gsc)
check("embed_gather", same_bits(e, er), f"{n} rows{' of the checkpoint' if ck else ''} == muse's gather (bits)")
# a vocabulary part: rows [v0, v0 + n) of a table; ids below / above → 0 rows
v0 = 1000
tp = torch.tensor([v0 - 1, v0, v0 + 5, v0 + n - 1, v0 + n, -1, 3], dtype=I32, device=dev)
ep = torch.full((tp.numel(), H), float("nan"), dtype=BF, device=dev)
m.embed_gather(tp, codes, scales, gsc, v0, ep, True)
want = torch.zeros(tp.numel(), H, dtype=BF, device=dev)
want[1], want[2], want[3] = er[0], er[5], er[n - 1]
check("embed_gather part", same_bits(ep, want), "ids in [v0, v0 + nv) → their rows, the others → 0 (bits; dec form)")


def rms_tf(x, eps):  # MuseGlimmerRMSNorm / CenteredRMSNorm's fp32 normalization (no weight)
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------------------------------- 3. row kernels
# embed_out: e rows of the checkpoint (or random), two media rows from a tower stand-in
M = n
vis = (torch.randn(3, H, device=dev, generator=g0)).to(BF)
vrow = torch.full((M,), -1, dtype=I32, device=dev)
vrow[4], vrow[9] = 2, 0
h = torch.empty(M, H, dtype=BF, device=dev)
x = torch.empty(M, H, dtype=BF, device=dev)
m.embed_out(e, vrow, vis, h, w_in, x, False)
h_ref = rms_tf(e, 1e-5).to(BF)  # embed_norm (TF: x · pow(mean + ε, −½); rsqrt here — the same formula)
h_ref[4], h_ref[9] = vis[2], vis[0]
x_ref = (rms_tf(h_ref, 1e-5) * w_in).to(BF)
med = torch.tensor([4, 9], device=dev)
check("embed_out media", same_bits(h[med], h_ref[med]), "media rows: h = the tower's row (bits)")
cmp_bf("embed_out h0", h, h_ref)
cmp_bf("embed_out x", x, x_ref)
h1, x1 = torch.empty(1, H, dtype=BF, device=dev), torch.empty(1, H, dtype=BF, device=dev)
m.embed_out(e[7:8], torch.full((1,), -1, dtype=I32, device=dev), vis, h1, w_in, x1, True)
check("embed_out bits", same_bits(h1, h[7:8]) and same_bits(x1, x[7:8]), "a row alone (dec form) == inside the batch")

# the boundary: a = branch rows of mixed scales (incl. a zero row: ε 1e-8), h = residual rows
M = 96
scl = torch.rand(M, 1, device=dev, generator=g0) * 40 + 0.01
av = (torch.randn(M, H, device=dev, generator=g0) * scl).to(BF)
av[5] = 0
hv = (torch.randn(M, H, device=dev, generator=g0) * 3).to(BF)
h = hv.clone()
x = torch.empty(M, H, dtype=BF, device=dev)
tap = torch.empty(M, H, dtype=BF, device=dev)
m.post_add_norm(av, w_post, h, w_pre, x, tap, False)
z_ref = (rms_tf(av, 1e-8) * w_post).to(BF)
h_ref = (hv.float() + z_ref.float()).to(BF)
x_ref = (rms_tf(h_ref, 1e-5) * w_pre).to(BF)
cmp_bf("post_add_norm h", h, h_ref)
cmp_bf("post_add_norm x", x, x_ref)
check("post_add_norm tap", same_bits(tap, h), "tap == the new h (bits)")
check("post_add_norm zero row", same_bits(h[5], hv[5]), "a zero branch row adds 0 (ε 1e-8: no NaN)")
h1 = hv[11:12].clone()
x1 = torch.empty(1, H, dtype=BF, device=dev)
m.post_add_norm(av[11:12], w_post, h1, w_pre, x1, torch.empty(0, device=dev), True)
check("post_add_norm bits", same_bits(h1, h[11:12]) and same_bits(x1, x[11:12]),
      "a row alone (dec form, no tap) == inside the batch")
xf = torch.empty(M, H, dtype=BF, device=dev)
m.rms_norm(h, w_fin, xf, False)
cmp_bf("rms_norm final", xf, (rms_tf(h, 1e-5) * w_fin).to(BF))

# ---------------------------------------------------------------------------------------------------- 3c. ablit
E0 = torch.empty(0, device=dev)
if a.ablit:
    from safetensors.torch import load_file
    AF = load_file(a.ablit)
    r_dir = AF["direction"].to(dev).float()
    writers = [(l_, k_, AF[f"V.layers.{l_}.{k_}.V"][:, 0].to(dev).contiguous(), float(AF[f"V.layers.{l_}.{k_}.s"][0]),
                AF[f"gain.{l_}.{k_}"].to(dev).float().contiguous()) for l_, k_ in ((0, "attn"), (28, "mlp"), (51, "mlp"))]
    say("glue", f"ablit: writers L0 attn, L28 mlp, L51 mlp of {a.ablit}")
else:
    r_dir = torch.randn(H, device=dev, generator=g0)
    r_dir /= r_dir.norm()
    vv = w_post * r_dir
    writers = [(0, "random", (vv / vv.norm()).contiguous(), 1.0, w_post)]
    say("glue", "ablit: a random unit r, v = w_post ⊙ r / ‖·‖, s 1 (no --ablit file)")
for l_, k_, v_, s_, wp_ in writers:
    tg = f"ablit L{l_} {k_}"
    avb = av.clone()
    avb[7] = (av[7].float() + 50 * av[7].float().norm() / 10 * v_).to(BF)  # a strong v component
    # off: the kernel without the edit, bit for bit
    h0, x0 = hv.clone(), torch.empty(M, H, dtype=BF, device=dev)
    h1, x1 = hv.clone(), torch.empty(M, H, dtype=BF, device=dev)
    m.post_add_norm(avb, wp_, h0, w_pre, x0, E0, False)
    m.post_add_norm_ab(avb, wp_, h1, w_pre, x1, E0, False, E0, 0.0)
    check(f"{tg} off", same_bits(h0, h1) and same_bits(x0, x1), "ab_v empty == post_add_norm (bits)")
    # on vs the torch form
    h1, x1 = hv.clone(), torch.empty(M, H, dtype=BF, device=dev)
    m.post_add_norm_ab(avb, wp_, h1, w_pre, x1, E0, False, v_, s_)
    af = avb.float()
    ap_ = af - s_ * (af @ v_)[:, None] * v_[None, :]
    z_ref = (rms_tf(ap_, 1e-8) * wp_).to(BF)
    h_ref = (hv.float() + z_ref.float()).to(BF)
    cmp_bf(f"{tg} h", h1, h_ref)
    cmp_bf(f"{tg} x", x1, (rms_tf(h_ref, 1e-5) * w_pre).to(BF))
    # h = 0: h' = z — the direction r after the post norm
    zon, zoff = torch.zeros(M, H, dtype=BF, device=dev), torch.zeros(M, H, dtype=BF, device=dev)
    xs = torch.empty(M, H, dtype=BF, device=dev)
    m.post_add_norm_ab(avb, wp_, zon, w_pre, xs, E0, False, v_, s_)
    m.post_add_norm_ab(avb, wp_, zoff, w_pre, xs, E0, False, E0, 0.0)
    nz = zon.float().norm(dim=1) > 0
    fon = ((zon.float() @ r_dir).abs() / zon.float().norm(dim=1).clamp(min=1e-30))[nz]
    foff = ((zoff.float() @ r_dir).abs() / zoff.float().norm(dim=1).clamp(min=1e-30))
    check(f"{tg} r removed", fon.max().item() <= 5e-4 and foff[7].item() > 0.1,
          f"|rᵀz| / ‖z‖ on ≤ {fon.max().item():.1e} (bound 5e-4; median off {foff.median().item():.1e}), the planted "
          f"row off {foff[7].item():.3f}")
    # a row alone (dec form) == inside the batch
    hr, xr = hv[7:8].clone(), torch.empty(1, H, dtype=BF, device=dev)
    m.post_add_norm_ab(avb[7:8], wp_, hr, w_pre, xr, E0, True, v_, s_)
    check(f"{tg} bits", same_bits(hr, h1[7:8]) and same_bits(xr, x1[7:8]), "a row alone (dec form) == inside the batch")

# ---------------------------------------------------------------------------------------------------- 3d. ffn_inq × ablit
# ffn_inq on (post_add_norm_q: one kernel) vs off (post_add_norm(_ab) → x → gemm_act_quant_nv4), ablit off and on
if ck:
    isc = max(ck(P + f"layers.0.mlp.{n_}.input_scale").float().reshape(-1)[0] for n_ in ("gate_proj", "up_proj"))
else:
    isc = torch.tensor(20.0 / 2688.0)
gs_t = torch.tensor(1.0) / isc.float()  # (gemm_upload: gs = 1.0f / is, rgs = 1.0f / gs — fp32; muse's div_rn too)
rgs_t = torch.tensor(1.0) / gs_t
gs_, rgs_ = gs_t.item(), rgs_t.item()
say("glue", f"ffn_inq: gs {gs_:.6g} (input_scale {isc.item():.6g}{' of layer 0' if ck else ', no checkpoint'})")
FQ, FQS = H // 2, H // 16


def muse_act(x, act_scale):  # muse's torch quantizer (nvfp4_tensor.py:103-119, 153-178, "qat" order) → packed codes, scales
    mx, k = x.shape
    xb = x.to(torch.bfloat16).float()
    blocks = torch.where(xb.isnan(), 0.0, xb).reshape(mx, k // 16, 16)
    block_max = blocks.abs().amax(2)
    gs = torch.ones_like(block_max[:, :1]) / act_scale.float().reshape(1, 1).to(dev)
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=dev)
    sf = ((block_max.float() * sixth) * gs).clamp(0, 448).to(F8)
    sf32 = sf.float()
    nz = sf32 != 0
    mult = gs / torch.where(nz, sf32, 1.0)
    v = torch.where(nz[:, :, None], blocks * mult[:, :, None], 0.0)
    aa = v.abs()
    cd = sum((aa > t) if st else (aa >= t) for t, st in zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (1, 0) * 4))
    cd = torch.where(v.isnan(), 0, cd | (v.signbit().long() << 3)).reshape(mx, k).to(U8)
    return cd[:, 0::2] | (cd[:, 1::2] << 4), sf.view(U8)


for l_, k_, v_, s_, wp_ in [(None, "off", E0, 0.0, w_post)] + writers:
    tg = "ffn_inq ablit off" if l_ is None else f"ffn_inq ablit L{l_} {k_}"
    avb = av.clone()
    if l_ is not None:
        avb[7] = (av[7].float() + 50 * av[7].float().norm() / 10 * v_).to(BF)  # (3c's planted row)
    hA, xA = hv.clone(), torch.empty(M, H, dtype=BF, device=dev)
    qA, sA = torch.zeros(M, FQ, dtype=U8, device=dev), torch.zeros(M, FQS, dtype=U8, device=dev)
    m.post_add_norm_ab(avb, wp_, hA, w_pre, xA, E0, False, v_, s_)
    m.act_quant_nv4(xA, gs_, rgs_, True, qA, sA)
    hB, xB = hv.clone(), torch.empty(M, H, dtype=BF, device=dev)
    qB, sB = torch.full((M, FQ), 0x5A, dtype=U8, device=dev), torch.full((M, FQS), 0x5A, dtype=U8, device=dev)
    m.post_add_norm_q(avb, wp_, hB, w_pre, xB, gs_, rgs_, True, qB, sB, False, v_, s_)
    check(f"{tg} (x written)", same_bits(hA, hB) and same_bits(xA, xB) and torch.equal(qA, qB) and torch.equal(sA, sB),
          "h, x, codes, scales == off path (bits)")
    hC = hv.clone()
    qC, sC = torch.full((M, FQ), 0xA5, dtype=U8, device=dev), torch.full((M, FQS), 0xA5, dtype=U8, device=dev)
    m.post_add_norm_q(avb, wp_, hC, w_pre, E0, gs_, rgs_, True, qC, sC, False, v_, s_)
    check(f"{tg} (no x)", same_bits(hA, hC) and torch.equal(qA, qC) and torch.equal(sA, sC),
          "h, codes, scales == off path (bits)")
    hr = hv[7:8].clone()
    qr, sr = torch.zeros(1, FQ, dtype=U8, device=dev), torch.zeros(1, FQS, dtype=U8, device=dev)
    m.post_add_norm_q(avb[7:8], wp_, hr, w_pre, E0, gs_, rgs_, True, qr, sr, True, v_, s_)
    check(f"{tg} bits", same_bits(hr, hA[7:8]) and torch.equal(qr, qA[7:8]) and torch.equal(sr, sA[7:8]),
          "a row alone (dec form) == inside the batch")
    say("glue", f"{tg}: nonzero code bytes {int((qA != 0).sum())} / {qA.numel()}, scale bytes {int((sA != 0).sum())} / "
        f"{sA.numel()}")
    if l_ is None:  # the off path's bytes vs muse's torch quantizer on the same x (os = gs / bs, +0 where bs = 0)
        cq, sq = muse_act(xA, isc)
        check(f"{tg} muse", torch.equal(qA, cq) and torch.equal(sA, sq),
              "codes, scales == muse's _activation_reference (nvfp4_tensor.py:153-178) on the same x (bits)")

# ---------------------------------------------------------------------------------------------------- 4. logits
R, NV = 16, 4096
z = torch.randn(R, NV, device=dev, generator=g0) * 60
mz = z.to(torch.bfloat16).float() * MULT  # muse: the head's bf16 value × 0.196 in fp32 (not rounded)
zr = torch.tanh(mz / CAP) * CAP
col0, vreal = 3 * NV, 3 * NV + NV - 100
zr[:, NV - 100:] = float("-inf")
zk = z.clone()
m.logit_softcap(zk, col0, vreal)
fin = torch.isfinite(zr)
same = (zk[fin] == zr[fin]).float().mean().item()
err = (zk[fin] - zr[fin]).abs().max().item()
check("logit_softcap", err <= 4e-6 * CAP and torch.equal(torch.isinf(zk), ~fin),
      f"vs tanh(fl(bf16(z)·0.196)/20)·20 fp32: {100 * same:.2f} % bitwise equal, max |diff| {err:.2e}; −inf at ids ≥ "
      "vreal")


# ---------------------------------------------------------------------------------------------------- 3e. fitq_a8in
def a8_ref(xb, si):
    """quant_k's operand of bf16 rows xb [M, H] (numpy, test_fitqd's reference) → (a int8 [M, H], s [M, 52], S [M])"""
    import numpy as np
    sys.path.insert(0, HERE)
    import test_fitqd as TF
    Mr = xb.shape[0]
    xr = (TF.fwht_f32((xb.float().cpu().numpy() * si.float().cpu().numpy()[None, :]).astype(np.float32)) *
          TF.KHAD).astype(np.float32).reshape(Mr, H // 128, 128)
    amax = np.maximum(np.abs(xr).max(-1), np.float32(1e-8)).astype(np.float32)
    inv = (np.float32(127.0) / amax).astype(np.float32)
    ar = np.rint((xr * inv[..., None]).astype(np.float32)).astype(np.int64)
    sr = (amax / np.float32(127.0)).astype(np.float32)
    sa = ar.sum(-1)
    ch = np.zeros((Mr, 32), np.float32)
    for kb in range(H // 128):
        ch[:, kb % 32] = TF.fma32(sr[:, kb], sa[:, kb].astype(np.float32), ch[:, kb % 32])
    for i in range(5):
        ch = (ch + ch[:, np.arange(32) ^ (1 << i)]).astype(np.float32)
    return ar.reshape(Mr, H).astype(np.int8), sr, ch[:, 0]


def test_a8():
    import numpy as np
    NKB, RB = H // 128, 2 * H
    si = (torch.randint(0, 2, (H,), device=dev, generator=g0) * 2 - 1).half()
    for ab in (False, True):
        M = 300
        av = (torch.randn(M, H, device=dev, generator=g0) * 0.5).to(BF)
        h0 = (torch.randn(M, H, device=dev, generator=g0) * 0.5).to(BF)
        abv = writers[0][2] if ab else torch.empty(0, device=dev)
        h1, x1 = h0.clone(), torch.empty(M, H, dtype=BF, device=dev)
        m.post_add_norm_ab(av, w_post, h1, w_pre, x1, torch.empty(0, device=dev), False, abv, 1.0)
        h2, q = h0.clone(), torch.zeros(M, RB, dtype=U8, device=dev)
        m.post_add_norm_a8(av, w_post, h2, w_pre, si, q, False, abv, 1.0)
        ar, sr, Sr = a8_ref(x1, si)
        qc = q.cpu()
        a_ = qc[:, :H].view(torch.int8).numpy()
        s_ = qc[:, H:H + 4 * NKB].contiguous().view(torch.float32).numpy()
        S_ = qc[:, H + 4 * NKB:H + 4 * NKB + 4].contiguous().view(torch.float32).numpy()[:, 0]
        q1 = torch.zeros(1, RB, dtype=U8, device=dev)
        h3 = h0[7:8].clone()
        m.post_add_norm_a8(av[7:8], w_post, h3, w_pre, si, q1, True, abv, 1.0)
        ok = (same_bits(h2, h1) and np.array_equal(a_, ar) and np.array_equal(s_, sr) and np.array_equal(S_, Sr) and
              torch.equal(q1[0, :H + 4 * NKB + 4], q[7, :H + 4 * NKB + 4]) and same_bits(h3, h1[7:8]))
        check(f"fitq_a8in{' + ablit' if ab else ''}", ok,
              f"h == post_add_norm's; a / s / S == quant_k's on its x (a {int((a_ != ar).sum())}, s "
              f"{int((s_ != sr).sum())}, S {int((S_ != Sr).sum())} differ); a row alone == in the batch")


test_a8()


# ---------------------------------------------------------------------------------------------------- 3b. the dumps
def test_ref():
    from safetensors import safe_open
    NL = 52
    wts = {}
    for l in range(NL):  # the four norms of every layer as the loader makes them (fp32 of bf16(w + 1): muse's gain)
        for nm_ in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            w = ck(P + f"layers.{l}.{nm_}.weight").to(dev)
            wts[(l, nm_)] = (w + 1.0).float()  # (w bf16: the sum rounded to bf16, model/load.cc norm1p)
    wf = torch.empty(H, device=dev)
    m.norm_weight(ck(P + "norm.weight").to(dev), False, wf)
    for name in ("short", "doc_long"):
        path = os.path.join(a.ref, name + ".safetensors")
        if not os.path.exists(path):
            check(f"ref {name}", False, f"{path} missing")
            continue
        f = safe_open(path, "pt", device="cpu")
        g = lambda k: f.get_tensor(k).to(dev)  # noqa: E731
        pos = f.get_tensor("pos_sel").long()
        tok = f.get_tensor("ids")[pos].tolist()
        Pn = len(tok)
        uniq = sorted(set(tok))
        cr = ck(P + "embed_tokens.weight", uniq).to(dev)
        sr = ck(P + "embed_tokens.weight_scale", uniq).view(U8).to(dev)
        gs = muse_gs(ck(P + "embed_tokens.weight_scale_2"))
        ix = torch.tensor([uniq.index(t_) for t_ in tok], dtype=I32, device=dev)
        e = torch.empty(Pn, H, dtype=BF, device=dev)
        m.embed_gather(ix, cr, sr, gs, 0, e, False)
        check(f"ref {name} embed_gather", same_bits(e, g("embed_raw")), f"{Pn} kept rows == the dump's embed_raw (bits)")
        h = torch.empty(Pn, H, dtype=BF, device=dev)
        x = torch.empty(Pn, H, dtype=BF, device=dev)
        m.embed_out(g("embed_raw"), torch.empty(0, device=dev), torch.empty(0, device=dev), h, wts[(0, "input_layernorm")],
                    x, False)
        cmp_bf(f"ref {name} embed_out h0", h, g("embed"))
        cmp_bf(f"ref {name} embed_out x (L0.a)", x, g("L0.a"))
        acc = {k_: [0, 0, 0.0, 0.0, 0.0, False] for k_ in ("h1", "m", "h", "a/hN")}

        def add(k_, st):
            s_ = acc[k_]
            for i in range(4):
                s_[i] += st[i]
            s_[4] = max(s_[4], st[4])
            s_[5] = s_[5] or st[5]
        for l in range(NL):
            hp = g("embed") if l == 0 else g(f"L{l - 1}.h")
            hh = hp.clone()
            xx = torch.empty(Pn, H, dtype=BF, device=dev)
            m.post_add_norm(g(f"L{l}.y"), wts[(l, "post_attention_layernorm")], hh, wts[(l, "pre_feedforward_layernorm")],
                            xx, torch.empty(0, device=dev), False)
            add("h1", cmp_stats(hh, g(f"L{l}.h1")))
            add("m", cmp_stats(xx, g(f"L{l}.m")))
            hh = g(f"L{l}.h1").clone()
            wn = wts[(l + 1, "input_layernorm")] if l + 1 < NL else wf
            m.post_add_norm(g(f"L{l}.z"), wts[(l, "post_feedforward_layernorm")], hh, wn, xx, torch.empty(0, device=dev),
                            False)
            add("h", cmp_stats(hh, g(f"L{l}.h")))
            add("a/hN", cmp_stats(xx, g(f"L{l + 1}.a") if l + 1 < NL else g("hN")))
        for k_, st in acc.items():
            cmp_judge(f"ref {name} boundaries {k_}", st)


if a.ref:
    if ck:
        test_ref()
    else:
        check("ref", False, "--ref needs the checkpoint (--model) for the embedding rows and norm weights")


# ---------------------------------------------------------------------------------------------------- 5. ms
def timeit(fn, n=7):
    ts = []
    for _ in range(n):
        m.flush()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


if not a.no_time:
    for M in (1, 4, 16, 64, 8192):
        av = torch.randn(M, H, device=dev).to(BF)
        h = torch.randn(M, H, device=dev).to(BF)
        x = torch.empty(M, H, dtype=BF, device=dev)
        t = timeit(lambda: m.post_add_norm(av, w_post, h, w_pre, x, torch.empty(0, device=dev), M <= 64))
        fl = (M * H * 2 * 4 + 2 * H * 4) / BW * 1e3
        say("ms", f"post_add_norm M {M:>5}: {t * 1e3:8.1f} µs · floor {fl * 1e3:7.1f} µs ({t / fl:.2f}×) → 104 a step "
            f"{104 * t:.3f} ms")
        v0_ = writers[0][2]
        tb = timeit(lambda: m.post_add_norm_ab(av, w_post, h, w_pre, x, torch.empty(0, device=dev), M <= 64, v0_, 1.0))
        say("ms", f"post_add_norm + ablit M {M:>5}: {tb * 1e3:8.1f} µs (+{(tb - t) * 1e3:.1f} µs a boundary, "
            f"+{104 * (tb - t):.3f} ms a step)")
    for M in (64, 8192):
        tk = torch.randint(0, n, (M,), dtype=I32, device=dev)
        e = torch.empty(M, H, dtype=BF, device=dev)
        h = torch.empty(M, H, dtype=BF, device=dev)
        x = torch.empty(M, H, dtype=BF, device=dev)
        t1 = timeit(lambda: m.embed_gather(tk, codes, scales, gsc, 0, e, M <= 64))
        t2 = timeit(lambda: m.embed_out(e, torch.empty(0, device=dev), vis, h, w_in, x, M <= 64))
        f1 = M * (H // 2 + H // 16 + 2 * H) / BW * 1e3
        f2 = M * 3 * 2 * H / BW * 1e3
        say("ms", f"embed M {M:>5}: gather {t1 * 1e3:.1f} µs ({t1 / f1:.2f}× floor) · embed_out {t2 * 1e3:.1f} µs "
            f"({t2 / f2:.2f}×)")
    for R in (16, 64):
        z = torch.randn(R, 101024, device=dev)
        t = timeit(lambda: m.logit_softcap(z, 0, V))
        fl = R * 101024 * 8 / BW * 1e3
        say("ms", f"logit_softcap {R} × 101024: {t * 1e3:.1f} µs ({t / fl:.2f}× floor {fl * 1e3:.1f} µs)")
say("glue", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
