#!/usr/bin/env python3
"""mg15_ref.py — reference forward of Muse Glimmer 1.5 30B (NVFP4) and its DFlash-2 drafter in plain PyTorch: the answer
key of the correctness gate (engine/tests/gate.py) and of the kernel streams' op checks.

Written from the model maker's serving code, not from this engine (docs/model.md has the math and the file:line refs):
SGLang PR #59492 @871b8b40 (SG = python/sglang/srt/) as the numerics, vLLM PR #75696 @9a768a06 (VL) and transformers
muse_glimmer @6829bfa6 (TF) for the structure, the quantized forms in tools/ref/mg15_quant.py:
  · embedding: NVFP4 gather bf16(e2m1 · fp32(e4m3 · g)) (SG modelopt_quant.py:831-855), then the weightless embed_norm
    (TF MuseGlimmerRMSNorm: x · (mean x² + ε)^−½ in fp32, one rounding); image / video rows: the vision reference's rows
    in place (no embed_norm on them: TF:885, VL:1878)
  · per layer (TF:362-395, SG:395-405): a = bf16(rms(h) · (1 + w_in)) (the (1+w) in fp32, TF centered norm);
    q, k, v, gate = W4A16 NVFP4 (y = bf16(g · Σ x·w)); q, k = weightless per-head RMSNorm (one rounding), RoPE neox
    θ 5e5 on S layers (cos / sin of fp32 pos · inv_freq rounded to bf16 — SG's cache — fp32 rotation, one rounding);
    softmax(q·kᵀ · 3.87·√128/128) in fp32 (SG folds qk_scale_factor into the scale: the q dumped is before it), S:
    keys j ∈ [i − 2047, i], G: j ≤ i; o = bf16(Σ p·v) (fp32 p); og = bf16(o · σ(gate)) (SG fused_sigmoid_mul, fp32);
    y = W4A16 o_proj; h1 = bf16(h + bf16(rms(y, 1e-8) · (1 + w)));
    m = bf16(rms(h1) · (1 + w)); gate‖up W4A4: m → NVFP4 with G = fp32(1 / max(is_g, is_u)), α = max(is) · max(ws2)
    (SG merges gate‖up: modelopt_quant.py:2147-2152); u = bf16(silu(gate) · up) (fp32); down W4A4 with its own
    input_scale; h = bf16(h1 + bf16(rms(z, 1e-8) · (1 + w)))
    --ffn a16: the FFN as W4A16 instead (SGLang's Marlin path on SM12x, decision D2's other side: no activation quant)
    --kv fp8 (default, the boss's 12-19 choice): every K / V row the cache keeps is e4m3_rn with scale 1 (SGLang
    --kv-cache-dtype fp8_e4m3 with the checkpoint's scales — it has none), and attention reads every key back from the
    cache (the pass's own rows too); --kv bf16: the official default. The drafter's K / V stay bf16.
  · hN = bf16(rms(h) · w_final) (weight as is); logits = 20 · tanh(fp32(hN · W_head · g) · 0.196… / 20) in fp32
--tp 2 rounds where a TP2 placement does (tools/tensor_table.py --world 2): o_proj and down_proj are row-parallel —
each rank's partial (its 16 heads' 2048 input columns, its 9984 FFN columns; the NVFP4 blocks of u do not cross the
halves) rounded to bf16, then the bf16 all-reduce bf16(p0 + p1); the drafter's o_proj / down_proj the same. --tp 1
(default): one sum.
DFlash-2 drafter (vLLM qwen3_dflash2.py + dflash2/speculator.py, the verified torch form of GLM-5.3-Flash's
engine/tests/test_dflash.py reference with Glimmer's shapes): context rows = the target's residual after layers
1/13/25/37/49 → fc (W4A16) → hidden_norm; block = [anchor, mask × 15] embedded raw (the target's NVFP4 embedding,
no embed_norm) at positions p … p+15; 5 layers of vLLM RMSNorm (bf16(bf16(x·r)·w)), grouped conv (taps 2, group 16,
fp32) before / after attention and MLP, attention non-causal over context + block within ±2047, q/k RMSNorm with weight,
RoPE θ 5e5; final norm; candidates = top 16 of the target head's raw fp32 logits (no 0.196 / softcap) on rows 1 … 15;
selector scores u_c + Σ_r bf16(A[prev]·hp)[r] · B[c][r]; greedy walk from the anchor. W4A16 drafter linears that the
official runtimes fuse (q‖k‖v, gate‖up) use the fused global scale max(g) (SG modelopt_quant.py:2482-2492).

One prompt at a time from position 0, KV cache of every position (bf16): pass 0 = the whole prompt; then --decode greedy
one-row passes; then DFlash-2 greedy rounds from the prompt's end (block 16 = the official 15 drafts) until --gen tokens:
each round drafts, verifies the block with the target, keeps the accepted rows' cache and taps, rolls back the rest.
Weights resident in the stored form (~17.4 GB target + 1.9 GB drafter + the vision tower), dequantized per use.

  python3 tools/ref/mg15_ref.py --out <dir> [--model /models] [--draft /draft] [--names short,…] [--decode 16]
        [--gen 48] [--tp 1|2] [--ffn a4|a16] [--kv fp8|bf16] [--repeat short,image]
  python3 tools/ref/mg15_ref.py --compare <dirA> <dirB>      (every tensor's sha256 in the two runs)
--repeat: after the dumps, those prompts once more in the same process into <out>/repeat, then the hash comparison of
their files (the determinism check of the dump: same input → same bits).

Writes per prompt (P = sel_positions(T); Q = logit rows):
  <name>.safetensors        ids [T] · pos_sel [P] · pos_lg [Q] · logits [Q,V] fp32 (final, after 0.196 and the softcap)
                            · embed_raw [P,H] (gathered rows; vision rows for media) · embed [P,H] (the first layer's
                            input) · hN [P,H] · per layer l: L{l}.a / .y / .h1 / .m / .z / .h [P,H] bf16 (attention
                            input, o_proj output (after the all-reduce), residual after attention, FFN input, down output,
                            layer output) · detail layers (0, 3, 48, 51): L{l}.q_lin [P,4096] · .k_lin [P,256] · .q
                            [P,32,128] (normed + roped, before the 3.87 scale) · .k / .v [T,2,128] (the cache rows: --kv fp8 the e4m3
                            values, exact in bf16) · .g
                            [P,4096] (gate projection) · .o [P,4096] (attention output) · .og [P,4096] (gated) · .gu
                            [P,39936] (gate ‖ up output) · .u [P,19968] · .mq / .ms (m's NVFP4 codes u8 [P,3328] /
                            scale bytes u8 [P,416]) · .uq / .us (u's [P,9984] / [P,1248])
  <name>.gen.safetensors    gen_ids [N+1] (row T−1's argmax, then one per decode pass) · gen_pos [N] · gen_logits [N,V] ·
                            the decode passes' layer taps (L{l}.a / .y / .h1 / .m / .z / .h, [N,H]) · gen_hN [N,H]
  <name>.draft.safetensors  the first round (anchor = gen_ids[0] at position T): r0.cpos [n] · r0.aux [n,5H] (context
                            rows in the window) · r0.ctx [n,H] (hidden_norm(fc(aux))) · per drafter layer d: d{d}.kc / .vc
                            [n,8,128] · .x / .xc / .q / .kb / .vb / .o / .a / .ac / .x2 / .xc2 / .act / .dn / .mc (block
                            rows) · .cfa / .cfm [16,1664] (conv coefficients) · r0.out [16,H] · r0.cand [15,16] int32 ·
                            r0.unary [15,16] fp32 · r0.hp [15,256] · r0.scores [15,16,16] fp32 · r0.drafts [15] ·
                            r0.verify [16] (the target's argmax on the block) · and every round: rounds.pos / .anchor /
                            .accepted [R] · rounds.drafts [R,15] · rounds.verify [R,16]
  <name>.vision.safetensors the vision reference's taps (image / video prompts)
  prompts.json (ids) · meta.json · hashes.json (sha256 of every tensor saved, per file)"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # (deterministic cuBLAS; before CUDA starts)
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg15_quant import BF, DEV, E2M1, F32, Ckpt, nvfp4_act, nvfp4_embed_rows  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.use_deterministic_algorithms(True)

P = "model.language_model."
DETAIL = (0, 3, 48, 51)
CH = 8192        # weight rows dequantized at a time
QCH = 512        # query rows an attention chunk
SG_COMMIT = "SGLang PR #59492 @871b8b40bbc70334b8384e1d7f8f60dcc05a7b00 · vLLM PR #75696 @9a768a06 · transformers @6829bfa6"


# ---------------------------------------------------------------------------------------------------------- numerics
_LUT2 = {}


def deq(c, s):
    """codes u8 [n, k/2] × e4m3 [n, k/16] → fp32 [n, k] = e2m1 · e4m3 (exact)"""
    d = c.device
    if d not in _LUT2:
        e = torch.tensor(E2M1, dtype=F32, device=d)
        b = torch.arange(256, device=d)
        _LUT2[d] = torch.stack((e[b & 15], e[b >> 4]), -1)            # [256, 2]
    n = c.shape[0]
    v = _LUT2[d][c.long()].view(n, -1, 16)
    return (v * s.float().view(n, -1, 1)).view(n, -1)


class NV:
    """one NVFP4 linear as stored (codes, e4m3 scales, weight_scale_2 g; input_scale for a W4A4 one)"""

    def __init__(self, ck, prefix, isc=False):
        self.c = ck.get(prefix + ".weight")
        self.s = ck.get(prefix + ".weight_scale")
        assert self.c.dtype == torch.uint8 and self.s.dtype == torch.float8_e4m3fn, prefix
        self.g = ck.scalar(prefix + ".weight_scale_2")
        self.isc = ck.scalar(prefix + ".input_scale") if isc else None
        self.n, self.k = self.c.shape[0], 2 * self.c.shape[1]

    def mm(self, v, k0=0, k1=None):
        """fp32 v [M, k1 − k0] · (e2m1·e4m3)[:, k0:k1]ᵀ → fp32 [M, n] (no global scale)"""
        k1 = self.k if k1 is None else k1
        assert k0 % 32 == 0 and k1 % 32 == 0
        ys = [v @ deq(self.c[i:i + CH, k0 // 2:k1 // 2], self.s[i:i + CH, k0 // 16:k1 // 16]).t()
              for i in range(0, self.n, CH)]
        return torch.cat(ys, -1) if len(ys) > 1 else ys[0]


def f32t(x):
    return torch.tensor(x, dtype=F32, device=DEV)


def a16(L, x, g=None, k0=0, k1=None):
    """W4A16: bf16(g · Σ x·w) (k0 / k1: a row-parallel rank's input columns)"""
    xs = x.float() if k1 is None else x[:, k0:k1].float()
    return (L.mm(xs, k0, k1) * f32t(L.g if g is None else g)).to(BF)


def a16_rowpar(L, x, tp, g=None):
    """a row-parallel W4A16 linear: one sum (tp 1) or tp partials rounded to bf16, then the bf16 all-reduce"""
    if tp == 1:
        return a16(L, x, g)
    w = L.k // tp
    acc = None
    for r in range(tp):
        p = a16(L, x, g, r * w, (r + 1) * w).float()
        acc = p if acc is None else acc + p
    return acc.to(BF)


def fp8_kv(x):
    """an FP8 KV row as SGLang --kv-cache-dtype fp8_e4m3 stores it with the checkpoint's scales (none: k_scale = v_scale
    = 1.0): e4m3_rn(x) (clamped to ±448, never reached: k is qk-normed), as exact bf16 values"""
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(BF)


def lin_bf(x, w):
    """bf16 linear (fp32 sums, one rounding)"""
    return (x.float() @ w.float().t()).to(BF)


def rms_c(x, w1p, eps):
    """TF MuseGlimmerTextCenteredRMSNorm: x · rsqrt(mean x² + ε) · (1 + w) in fp32, one rounding (w1p = 1 + w, fp32)"""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w1p).to(BF)


def rms_p(x, eps, w=None):
    """TF MuseGlimmerRMSNorm: x · (mean x² + ε)^−½ (· w) in fp32, one rounding"""
    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        y = y * w.float()
    return y.to(BF)


def rms_v(x, w, eps):
    """vLLM RMSNorm (the drafter): bf16(bf16(x · rsqrt(mean x² + ε)) · w)"""
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(BF)
    return (y.float() * w.float()).to(BF)


def inv_freq(theta, d):
    return 1.0 / (theta ** (torch.arange(0, d, 2, dtype=F32, device=DEV) / d))


def rope(x, pos, inv):
    """neox RoPE: x [M, h, d] bf16, pos [M]; cos / sin = bf16(cos / sin(fp32 pos · inv)) (SG's bf16 cache); fp32 math,
    one rounding"""
    f = pos.float()[:, None] * inv[None, :]
    c, s = f.cos().to(BF).float()[:, None, :], f.sin().to(BF).float()[:, None, :]
    hd = x.shape[-1] // 2
    x1, x2 = x[..., :hd].float(), x[..., hd:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(BF)


def attend(q, K, V, qpos, kpos, scale, win=None, causal=True):
    """q [M, NQ, d] bf16 · K / V [L, NKV, d] bf16 (q head h → kv head h // (NQ / NKV)); scores fp32 · scale, softmax
    fp32, o = bf16(Σ p·v) → [M, NQ·d]. causal: j ≤ i (win: and j ≥ i − (win − 1)); non-causal: |i − j| ≤ win − 1"""
    M, NQ, d = q.shape
    NKV = K.shape[1]
    G = NQ // NKV
    sc = torch.tensor(scale, dtype=F32, device=q.device)
    out = []
    for i in range(0, M, QCH):
        qp = qpos[i:i + QCH]
        lo = int(qp.min()) - (win - 1) if win else 0
        hi = int(qp.max()) + (0 if causal else (win - 1))
        sel = (kpos >= lo) & (kpos <= hi)
        Kf, Vf, kp = K[sel].float(), V[sel].float(), kpos[sel]
        qq = q[i:i + QCH].float().view(-1, NKV, G, d)
        s = torch.einsum("mkgd,lkd->mkgl", qq, Kf) * sc
        if causal:
            ok = kp[None, :] <= qp[:, None]
            if win:
                ok = ok & (kp[None, :] >= qp[:, None] - (win - 1))
        else:
            ok = (kp[None, :] >= qp[:, None] - (win - 1)) & (kp[None, :] <= qp[:, None] + (win - 1))
        s = s.masked_fill(~ok[:, None, None, :], float("-inf"))
        p = torch.softmax(s, -1)
        out.append(torch.einsum("mkgl,lkd->mkgd", p, Vf).reshape(qq.shape[0], NQ * d).to(BF))
    return torch.cat(out) if len(out) > 1 else out[0]


# ---------------------------------------------------------------------------------------------------------- target
class Cfg:
    def __init__(self, ck, dk):
        t = ck.cfg.get("text_config", ck.cfg)
        self.H, self.NL, self.NQ, self.NKV = t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"], \
            t["num_key_value_heads"]
        self.HD, self.FF, self.V, self.WIN = t["head_dim"], t["intermediate_size"], t["vocab_size"], t["sliding_window"]
        self.kind = ["S" if x == "sliding_attention" else "G" for x in t["layer_types"]]
        rt = t.get("layer_rope_theta")
        if rt is not None:
            assert [bool(x) for x in rt] == [k == "S" for k in self.kind], "RoPE layers ≠ sliding layers"
        self.theta = float(t["rope_parameters"]["rope_theta"])
        self.eps, self.peps = float(t["rms_norm_eps"]), float(t["post_norm_eps"])
        self.scale = float(t["qk_scale_factor"]) * math.sqrt(self.HD) / self.HD    # SG: qk_scale_factor · √d / d
        self.mul, self.cap = float(t["output_multiplier"]), float(t["final_logit_softcapping"])
        self.image_id = ck.cfg.get("image_token_id", 200092)
        self.video_id = ck.cfg.get("video_token_id", 200091)
        self.eos = (200001, 200008)
        d = dk.cfg
        dc = d["dflash_config"]
        self.DL, self.DNQ, self.DNKV, self.DHD = d["num_hidden_layers"], d["num_attention_heads"], \
            d["num_key_value_heads"], d["head_dim"]
        self.DFF, self.deps, self.DWIN = d["intermediate_size"], float(d["rms_norm_eps"]), d["sliding_window"]
        self.dtheta = float(d["rope_parameters"]["rope_theta"])
        self.block, self.mask_id, self.taps = dc["block_size"], dc["mask_token_id"], list(dc["target_layer_ids"])
        self.ctaps, self.cgroup = dc["conv_kernel_size"], dc["conv_group_size"]
        self.rank, self.topk = dc["selector_rank"], dc["selector_top_k"]
        assert not d.get("is_causal", False) and d["hidden_size"] == self.H and d["vocab_size"] == self.V
        assert all(x == "sliding_attention" for x in d["layer_types"]) and dc.get("input_embedding_scale", 1.0) == 1.0
        assert dc.get("output_multiplier", 1.0) == 1.0 and not dc.get("final_logit_softcapping")


class Layer:
    pass


class Target:
    def __init__(self, ck, cfg, log):
        self.cfg, c = cfg, cfg
        t0 = time.time()
        self.L, self.notes = [], []
        for l in range(c.NL):
            p = f"{P}layers.{l}."
            L = Layer()
            for n, key in (("n_in", "input_layernorm"), ("n_pa", "post_attention_layernorm"),
                           ("n_pf", "pre_feedforward_layernorm"), ("n_pff", "post_feedforward_layernorm")):
                setattr(L, n, 1.0 + ck.get(p + key + ".weight").float())          # (1 + w) in fp32 (TF)
            L.q, L.k, L.v, L.g, L.o = (NV(ck, p + "self_attn." + x) for x in
                                       ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"))
            L.gate, L.up, L.down = NV(ck, p + "mlp.gate_proj", True), NV(ck, p + "mlp.up_proj", True), \
                NV(ck, p + "mlp.down_proj", True)
            gs = {L.q.g, L.k.g, L.v.g, L.g.g}
            if len(gs) != 1:
                self.notes.append(f"L{l}: q/k/v/gate weight_scale_2 differ {sorted(gs)}")
            if L.gate.g != L.up.g or L.gate.isc != L.up.isc:
                self.notes.append(f"L{l}: gate/up weight_scale_2 {L.gate.g}/{L.up.g}, input_scale {L.gate.isc}/{L.up.isc}")
            isc = max(L.gate.isc, L.up.isc)
            L.G_gu = f32t(1.0) / f32t(isc)                                   # fp32(1 / max input_scale)
            L.al_gu = f32t(isc) * f32t(max(L.gate.g, L.up.g))               # fp32 α (SG: input_scale_2 · weight_scale_2)
            L.G_d = f32t(1.0) / f32t(L.down.isc)
            L.al_d = f32t(L.down.isc) * f32t(L.down.g)
            self.L.append(L)
        self.emb_c = ck.get(P + "embed_tokens.weight")
        self.emb_s = ck.get(P + "embed_tokens.weight_scale")
        self.emb_g = ck.scalar(P + "embed_tokens.weight_scale_2")
        self.norm = ck.get(P + "norm.weight")
        self.head = NV(ck, "lm_head")
        self.inv = inv_freq(c.theta, c.HD)
        for n_ in self.notes:
            log("note: " + n_)
        log(f"target loaded · {c.NL} layers · {ck.bytes / 2**30:.2f} GiB read · {time.time() - t0:.0f} s")

    def embed_raw(self, ids):
        return nvfp4_embed_rows(self.emb_c[ids], self.emb_s[ids], self.emb_g)

    def embed(self, ids, media=None):
        """→ (raw rows, the first layer's input): text rows embed_norm(raw), media rows replaced (media: list of
        (positions tensor, rows bf16))"""
        raw = self.embed_raw(ids)
        x = rms_p(raw, self.cfg.eps)
        for pos_, rows in (media or []):
            x[pos_] = rows
            raw[pos_] = rows
        return raw, x

    def final(self, raw):
        c = self.cfg
        return torch.tanh(raw * f32t(c.mul) / f32t(c.cap)) * f32t(c.cap)

    def logits(self, hN, final=True):
        """fp32 logits of bf16 rows: raw = g · Σ hN·w; final = cap · tanh(raw · mul / cap) (TF:1157-1162)"""
        raw = self.head.mm(hN.float()) * f32t(self.head.g)
        return self.final(raw) if final else raw

    def head_stats(self, hN, nxt):
        """one pass over the head for many rows: → (−log p(nxt) [M] (nxt −1: 0), argmax [M] (the first maximum))"""
        M = hN.shape[0]
        hf = hN.float()
        m = torch.full((M,), float("-inf"), device=DEV)
        s = torch.zeros(M, device=DEV)
        best = torch.full((M,), float("-inf"), device=DEV)
        arg = torch.zeros(M, dtype=torch.long, device=DEV)
        tl = torch.zeros(M, device=DEV)
        for i in range(0, self.head.n, CH):
            lg = self.final((hf @ deq(self.head.c[i:i + CH], self.head.s[i:i + CH]).t()) * f32t(self.head.g))
            ca = lg.argmax(-1)
            cm = lg.gather(1, ca[:, None])[:, 0]
            up = cm > best
            best, arg = torch.where(up, cm, best), torch.where(up, ca + i, arg)
            nm = torch.maximum(m, cm)
            s = s * torch.exp(m - nm) + torch.exp(lg - nm[:, None]).sum(-1)
            m = nm
            inn = (nxt >= i) & (nxt < i + lg.shape[1])
            if inn.any():
                tl[inn] = lg[inn, nxt[inn] - i]
        nll = torch.where(nxt >= 0, m + torch.log(s) - tl, torch.zeros_like(tl))
        return nll, arg

    def forward(self, x, p0, kv, tp, ffn, cap=None, kvd="fp8"):
        """x [M, H] bf16 (the first layer's input rows) at positions p0 … p0+M−1; kv: per layer K / V buffers [Tmax,
        NKV, HD] whose rows < p0 are filled; → (hN [M, H], {tap layer: residual after it [M, H]}). cap: dict(rows=index
        tensor of the M rows to keep or None, detail=bool, D=dict, pre=str)"""
        c = self.cfg
        M = x.shape[0]
        pos = torch.arange(p0, p0 + M, device=DEV)
        kpos = torch.arange(0, p0 + M, device=DEV)
        h = x
        taps = {}

        def put(l, key, t, all_rows=False):
            if cap is None:
                return
            r = cap.get("rows")
            cap["D"][f"{cap.get('pre', '')}L{l}.{key}"] = t if (all_rows or r is None) else t[r]

        for l in range(c.NL):
            L, S = self.L[l], c.kind[l] == "S"
            det = cap is not None and cap.get("detail") and l in DETAIL
            a = rms_c(h, L.n_in, c.eps)
            q_lin, k_lin, v, gt = a16(L.q, a), a16(L.k, a), a16(L.v, a), a16(L.g, a)
            q = rms_p(q_lin.view(M, c.NQ, c.HD), c.eps)
            k = rms_p(k_lin.view(M, c.NKV, c.HD), c.eps)
            v = v.view(M, c.NKV, c.HD)
            if S:
                q, k = rope(q, pos, self.inv), rope(k, pos, self.inv)
            if kvd == "fp8":                   # the cache's FP8 rows (every key read back from the cache, own rows too)
                k, v = fp8_kv(k), fp8_kv(v)
            kv[l][0][p0:p0 + M] = k
            kv[l][1][p0:p0 + M] = v
            o = attend(q, kv[l][0][:p0 + M], kv[l][1][:p0 + M], pos, kpos, c.scale, c.WIN if S else None)
            og = (o.float() * torch.sigmoid(gt.float())).to(BF)
            y = a16_rowpar(L.o, og, tp)
            h1 = (h.float() + rms_c(y, L.n_pa, c.peps).float()).to(BF)
            m = rms_c(h1, L.n_pf, c.eps)
            if ffn == "a4":
                vm, mq, ms = nvfp4_act(m, L.G_gu)
                gu = (torch.cat([L.gate.mm(vm), L.up.mm(vm)], -1) * L.al_gu).to(BF)
            else:
                gu = torch.cat([a16(L.gate, m, max(L.gate.g, L.up.g)), a16(L.up, m, max(L.gate.g, L.up.g))], -1)
            u = (torch.nn.functional.silu(gu[:, :c.FF].float()) * gu[:, c.FF:].float()).to(BF)
            if ffn == "a4":
                vu, uq, us = nvfp4_act(u, L.G_d)
                if tp == 1:
                    z = (L.down.mm(vu) * L.al_d).to(BF)
                else:
                    w = c.FF // tp
                    acc = None
                    for r in range(tp):
                        p_ = (L.down.mm(vu[:, r * w:(r + 1) * w], r * w, (r + 1) * w) * L.al_d).to(BF).float()
                        acc = p_ if acc is None else acc + p_
                    z = acc.to(BF)
            else:
                z = a16_rowpar(L.down, u, tp)
            h = (h1.float() + rms_c(z, L.n_pff, c.peps).float()).to(BF)
            if l in c.taps:
                taps[l] = h
            for key, t in (("a", a), ("y", y), ("h1", h1), ("m", m), ("z", z), ("h", h)):
                put(l, key, t)
            if det:
                for key, t in (("q_lin", q_lin), ("k_lin", k_lin), ("q", q), ("g", gt), ("o", o), ("og", og),
                               ("gu", gu), ("u", u)):
                    put(l, key, t)
                put(l, "k", kv[l][0][:p0 + M].clone(), True)
                put(l, "v", kv[l][1][:p0 + M].clone(), True)
                if ffn == "a4":
                    for key, t in (("mq", mq), ("ms", ms), ("uq", uq), ("us", us)):
                        put(l, key, t)
        return rms_p(h, c.eps, self.norm), taps


# ---------------------------------------------------------------------------------------------------------- drafter
class Drafter:
    def __init__(self, dk, cfg, log):
        self.cfg, c = cfg, cfg
        t0 = time.time()
        self.fc = NV(dk, "fc")
        self.hidden_norm = dk.get("hidden_norm.weight")
        self.norm = dk.get("norm.weight")
        self.L, self.notes = [], []
        for l in range(c.DL):
            p = f"layers.{l}."
            L = Layer()
            L.n_in, L.n_pa = dk.get(p + "input_layernorm.weight"), dk.get(p + "post_attention_layernorm.weight")
            L.qn, L.kn = dk.get(p + "self_attn.q_norm.weight"), dk.get(p + "self_attn.k_norm.weight")
            L.q, L.k, L.v, L.o = (NV(dk, p + "self_attn." + x) for x in ("q_proj", "k_proj", "v_proj", "o_proj"))
            L.gate, L.up, L.down = (NV(dk, p + "mlp." + x) for x in ("gate_proj", "up_proj", "down_proj"))
            L.g_qkv, L.g_gu = max(L.q.g, L.k.g, L.v.g), max(L.gate.g, L.up.g)   # the fused modules' global scale
            if len({L.q.g, L.k.g, L.v.g}) != 1 or L.gate.g != L.up.g:
                self.notes.append(f"drafter L{l}: fused global scales differ (q/k/v {L.q.g}/{L.k.g}/{L.v.g}, gate/up "
                                  f"{L.gate.g}/{L.up.g}) — the official max is used")
            L.ca_w, L.ca_b = dk.get(p + "attention_conv.kernel_projection.weight"), dk.get(p + "attention_conv.base_kernel")
            L.cm_w, L.cm_b = dk.get(p + "mlp_conv.kernel_projection.weight"), dk.get(p + "mlp_conv.base_kernel")
            self.L.append(L)
        self.hproj = dk.get("candidate_selector.hidden_projection.weight")
        self.pred = dk.get("candidate_selector.predecessor_codebook")
        self.succ = dk.get("candidate_selector.successor_codebook")
        self.inv = inv_freq(c.dtheta, c.DHD)
        for n_ in self.notes:
            log("note: " + n_)
        log(f"drafter loaded · {c.DL} layers · {dk.bytes / 2**30:.2f} GiB read · {time.time() - t0:.0f} s")

    def conv(self, x, cf, side, base):
        """vLLM _dflash2_grouped_conv_kernel (taps 2, fp32): rows of one block; coefficient = base[side][tap] + delta
        (kernel_projection output [R, 2 sides, taps, groups], each group = cgroup channels); tap 1 reads the row before
        (none at the block's first row)"""
        c = self.cfg
        R, Hh = x.shape
        G = Hh // c.cgroup
        d = cf.view(R, 2, c.ctaps, G)[:, side].float()                       # [R][tap][group]
        b = base.view(2, c.ctaps, Hh)[side].float()                         # [tap][H]
        xf = x.float()
        acc = (b[0][None, :] + d[:, 0].repeat_interleave(c.cgroup, -1)) * xf
        for t in range(1, c.ctaps):
            prev = torch.zeros_like(xf)
            prev[t:] = xf[:-t]
            acc = acc + (b[t][None, :] + d[:, t].repeat_interleave(c.cgroup, -1)) * prev
        return acc.to(BF)

    def ctx(self, aux):
        """context rows [n, taps·H] bf16 → hidden_norm(fc(aux)) [n, H]"""
        return rms_v(a16(self.fc, aux), self.hidden_norm, self.cfg.deps)

    def block(self, emb, bpos, cn, cpos, tp, D=None):
        """emb [R, H] raw embeddings of [anchor, mask × (R−1)] at bpos; cn [n, H] context rows at cpos → out [R, H]"""
        c = self.cfg
        R, n = emb.shape[0], cn.shape[0]
        put = (lambda k, t: D.__setitem__(k, t)) if D is not None else (lambda k, t: None)
        h, res = emb, None
        kpos = torch.cat([cpos, bpos])
        for l, L in enumerate(self.L):
            kc = a16(L.k, cn, L.g_qkv).view(n, c.DNKV, c.DHD)
            vc = a16(L.v, cn, L.g_qkv).view(n, c.DNKV, c.DHD)
            kc = rope(rms_v(kc, L.kn, c.deps), cpos, self.inv)
            if res is None:
                res = h
            else:
                res = (h.float() + res.float()).to(BF)
            x = rms_v(res, L.n_in, c.deps)
            cfa = lin_bf(x, L.ca_w)
            xc = self.conv(x, cfa, 0, L.ca_b)
            q = rope(rms_v(a16(L.q, xc, L.g_qkv).view(R, c.DNQ, c.DHD), L.qn, c.deps), bpos, self.inv)
            kb = rope(rms_v(a16(L.k, xc, L.g_qkv).view(R, c.DNKV, c.DHD), L.kn, c.deps), bpos, self.inv)
            vb = a16(L.v, xc, L.g_qkv).view(R, c.DNKV, c.DHD)
            o = attend(q, torch.cat([kc, kb]), torch.cat([vc, vb]), bpos, kpos, c.DHD ** -0.5, c.DWIN, causal=False)
            a_ = a16_rowpar(L.o, o, tp)
            ac = self.conv(a_, cfa, 1, L.ca_b)
            res = (ac.float() + res.float()).to(BF)
            x2 = rms_v(res, L.n_pa, c.deps)
            cfm = lin_bf(x2, L.cm_w)
            xc2 = self.conv(x2, cfm, 0, L.cm_b)
            gt, up = a16(L.gate, xc2, L.g_gu), a16(L.up, xc2, L.g_gu)
            act = (torch.nn.functional.silu(gt.float()).to(BF).float() * up.float()).to(BF)
            dn = a16_rowpar(L.down, act, tp)
            h = self.conv(dn, cfm, 1, L.cm_b)
            for k_, t_ in (("kc", kc), ("vc", vc), ("x", x), ("cfa", cfa), ("xc", xc), ("q", q), ("kb", kb),
                           ("vb", vb), ("o", o), ("a", a_), ("ac", ac), ("x2", x2), ("cfm", cfm), ("xc2", xc2),
                           ("act", act), ("dn", dn), ("mc", h)):
                put(f"d{l}.{k_}", t_)
        return rms_v((h.float() + res.float()).to(BF), self.norm, c.deps)

    def select(self, T, out, anchor, D=None):
        """candidates (top-k of the target head's raw fp32 logits on rows 1 …), selector scores, greedy walk"""
        c = self.cfg
        lg = T.logits(out[1:], final=False)                                 # [R−1, V] fp32, no scale / softcap
        un, ids = torch.topk(lg, c.topk, -1)
        hp = lin_bf(out[1:], self.hproj)                                    # [R−1, rank]
        prev = torch.cat([torch.full((1, c.topk), anchor, device=DEV, dtype=ids.dtype), ids[:-1]])
        wgt = (self.pred[prev].float() * hp.float()[:, None, :]).to(BF).float()   # bf16(A[prev] · hp)
        S = un.float()[:, None, :] + torch.einsum("tpr,tcr->tpc", wgt, self.succ[ids].float())
        p, drafts = 0, []
        for t in range(S.shape[0]):
            cc = int(torch.argmax(S[t, p]))
            drafts.append(int(ids[t, cc]))
            p = cc
        if D is not None:
            D.update({"r0.cand": ids.int(), "r0.unary": un, "r0.hp": hp, "r0.scores": S,
                      "r0.drafts": torch.tensor(drafts, dtype=torch.int32)})
        return drafts


# ---------------------------------------------------------------------------------------------------------- driver
def sel_positions(T, extra=()):
    """the rows a dump keeps: every row up to 160; else the first 16, every 64th, the last 32 (+ extra)"""
    if T <= 160:
        return list(range(T))
    return sorted(set(range(16)) | set(range(0, T, 64)) | set(range(T - 32, T)) | {x for x in extra if 0 <= x < T})


def lg_positions(T):
    return sorted(set(range(max(0, T - 32), T)) | set(range(0, T, 256)))


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def save(path, d, hashes):
    d = {k: v.detach().contiguous().cpu() for k, v in d.items()}
    save_file(d, path)
    hashes[os.path.basename(path)] = {k: sha(v) for k, v in sorted(d.items())}


def new_kv(c, tmax):
    return [(torch.zeros(tmax, c.NKV, c.HD, dtype=BF, device=DEV), torch.zeros(tmax, c.NKV, c.HD, dtype=BF, device=DEV))
            for _ in range(c.NL)]


def build_prompt(name, a, tok, tmpl, vis, log):
    """→ (ids, media [(kind, item)]) — the template's <|patch|> / <|video|> replaced by the vision reference's text"""
    import prompts
    msgs = prompts.messages(name, a.model)
    s = prompts.render(tmpl, msgs)
    media = []
    if name in ("image", "video"):
        from mg15_vision_ref import synth_image, synth_video
        if name == "image":
            item = vis.image(synth_image())
            ph = "<|patch|>"
        else:
            fr, fps = synth_video()
            item = vis.video(fr, fps)
            ph = "<|video|>"
        assert s.count(ph) == 1, (name, s.count(ph))
        s = s.replace(ph, item["text"])
        media.append((name, item))
    ids = tok.encode(s, add_special_tokens=False).ids
    return ids, media


def run(T_, Dr, vis, tok, name, ids, media, a, out, hashes, log):
    c = T_.cfg
    T = len(ids)
    t0 = time.time()
    ti = torch.tensor(ids, device=DEV)
    rows = []
    vD = {}
    for kind, item in media:
        mid = c.image_id if kind == "image" else c.video_id
        mpos = (ti == mid).nonzero().flatten()
        assert mpos.numel() == item["n_tokens"], (kind, mpos.numel(), item["n_tokens"])
        e = vis.embed(item, vD, kind)
        assert e.shape[0] == mpos.numel()
        rows.append((mpos, e.to(BF)))
    if vD:
        save(os.path.join(out, f"{name}.vision.safetensors"), vD, hashes)
    mm_pos = torch.cat([r[0] for r in rows]) if rows else torch.zeros(0, dtype=torch.long, device=DEV)
    extra = [int(mm_pos.min()), int(mm_pos.max())] if rows else []
    sel = sel_positions(T, extra)
    psel = torch.tensor(sel, device=DEV)
    plg = torch.tensor(lg_positions(T), device=DEV)
    ids0 = ti.clone()
    ids0[mm_pos] = 0                                                         # (TF: media ids embedded as 0, replaced)
    raw, x = T_.embed(ids0, rows)
    tmax = T + a.decode + a.gen + 2 * c.block
    kv = new_kv(c, tmax)
    D = {"ids": ti.int(), "pos_sel": psel.int(), "pos_lg": plg.int(), "embed_raw": raw[psel], "embed": x[psel]}
    hN, taps = T_.forward(x, 0, kv, a.tp, a.ffn, {"rows": psel, "detail": True, "D": D}, a.kv)
    D["hN"] = hN[psel]
    # logits: the dump's rows; next-token NLL / top-1 over the rows whose next token is text (one pass over the head)
    D["logits"] = T_.logits(hN[plg])
    is_mm = torch.zeros(T, dtype=torch.bool, device=DEV)
    is_mm[mm_pos] = True
    nxt = torch.full((T,), -1, dtype=torch.long, device=DEV)
    nxt[:-1] = ti[1:]
    nxt[:-1][is_mm[1:]] = -1
    nl, am = T_.head_stats(hN, nxt)
    ok = nxt >= 0
    n_n = int(ok.sum())
    gen = [int(am[-1])]
    nll = float(nl[ok].sum()) / max(1, n_n)
    top1 = float((am[ok] == nxt[ok]).sum()) / max(1, n_n)
    log(f"{name}: prompt {T} tokens ({int(is_mm.sum())} media rows) · {time.time() - t0:.0f} s · next-token NLL "
        f"{nll:.3f} · top-1 {top1:.3f} · → {gen[0]} {tok.decode(gen, skip_special_tokens=False)!r}")
    save(os.path.join(out, f"{name}.safetensors"), D, hashes)
    del D
    aux = torch.zeros(tmax, len(c.taps) * c.H, dtype=BF, device=DEV)        # the drafter's context rows
    for i, l in enumerate(c.taps):
        aux[:T, i * c.H:(i + 1) * c.H] = taps[l]
    del taps, hN, x, raw
    # plain greedy decode passes (one row each)
    g = {}
    gl, gh = [], []
    for s in range(a.decode):
        p = T + s
        _, xe = T_.embed(torch.tensor([gen[-1]], device=DEV))
        Dg = {}
        h1, _ = T_.forward(xe, p, kv, a.tp, a.ffn, {"rows": None, "D": Dg}, a.kv)
        lg = T_.logits(h1)
        gen.append(int(lg[0].argmax()))
        gl.append(lg[0]), gh.append(h1[0])
        for k_, v_ in Dg.items():
            g.setdefault(k_, []).append(v_[0])
    if a.decode:
        Gd = {"gen_ids": torch.tensor(gen, dtype=torch.int32), "gen_pos": torch.arange(T, T + a.decode, dtype=torch.int32),
              "gen_logits": torch.stack(gl), "gen_hN": torch.stack(gh)}
        Gd.update({k_: torch.stack(v_) for k_, v_ in g.items()})
        save(os.path.join(out, f"{name}.gen.safetensors"), Gd, hashes)
        del Gd, g
    log(f"{name}: {a.decode} decode passes · {time.time() - t0:.0f} s · greedy "
        f"{tok.decode(gen, skip_special_tokens=False)!r}")
    # DFlash-2 greedy rounds from the prompt's end (the cache back to the prompt)
    R = c.block
    p, toks = T, [gen[0]]
    Dd = {}
    rnd = {"pos": [], "anchor": [], "accepted": [], "drafts": [], "verify": []}
    while len(toks) < a.gen + 1 and not any(x_ in c.eos for x_ in toks[1:]):
        anchor = toks[-1]
        lo = max(0, p - (c.DWIN - 1))
        cpos = torch.arange(lo, p, device=DEV)
        first = not rnd["pos"]
        Dx = Dd if first else None
        cn = Dr.ctx(aux[lo:p])
        emb = T_.embed_raw(torch.tensor([anchor] + [c.mask_id] * (R - 1), device=DEV))
        bpos = torch.arange(p, p + R, device=DEV)
        outb = Dr.block(emb, bpos, cn, cpos, a.tp, Dx)
        drafts = Dr.select(T_, outb, anchor, Dx)
        # verify: the block [anchor, drafts] through the target at p … p+R−1
        _, xb = T_.embed(torch.tensor([anchor] + drafts, device=DEV))
        hv, tv = T_.forward(xb, p, kv, a.tp, a.ffn, None, a.kv)
        av = T_.logits(hv).argmax(-1).tolist()
        n = 0
        while n < len(drafts) and drafts[n] == av[n]:
            n += 1
        if first:
            Dd.update({"r0.cpos": cpos.int(), "r0.aux": aux[lo:p].clone(), "r0.ctx": cn, "r0.out": outb,
                       "r0.verify": torch.tensor(av, dtype=torch.int32)})
        for i, l in enumerate(c.taps):                                       # the accepted rows' context: anchor … p+n
            aux[p:p + n + 1, i * c.H:(i + 1) * c.H] = tv[l][:n + 1]
        rnd["pos"].append(p), rnd["anchor"].append(anchor), rnd["accepted"].append(n)
        rnd["drafts"].append(drafts), rnd["verify"].append(av)
        toks += drafts[:n] + [av[n]]
        p += n + 1                                                           # (the cache rows ≥ p are overwritten next)
    Dd.update({f"rounds.{k_}": torch.tensor(v_, dtype=torch.int32) for k_, v_ in rnd.items()})
    save(os.path.join(out, f"{name}.draft.safetensors"), Dd, hashes)
    k = min(len(toks), len(gen))
    same = toks[:k] == gen[:k]
    acc = rnd["accepted"]
    log(f"{name}: DFlash-2 {len(acc)} rounds · accepted {acc} · mean {sum(acc) / max(1, len(acc)):.2f} of {R - 1} "
        f"({sum(acc) / max(1, len(acc)) + 1:.2f} tokens a round) · first {k} tokens == plain decoding: {same} · "
        f"{time.time() - t0:.0f} s")
    return {"tokens": T, "media_rows": int(is_mm.sum()), "gen": gen, "gen_text": tok.decode(gen, skip_special_tokens=False),
            "nll": nll, "top1": top1, "rounds_accepted": acc, "rounds_mean": sum(acc) / max(1, len(acc)),
            "rounds_eq_plain": same, "seconds": round(time.time() - t0)}


def compare(da, db, names=None):
    ha, hb = json.load(open(os.path.join(da, "hashes.json"))), json.load(open(os.path.join(db, "hashes.json")))
    files = sorted(set(ha) | set(hb))
    if names:
        files = [f for f in files if f.split(".")[0] in names]
    same = diff = 0
    first = []
    for f in files:
        for k_ in sorted(set(ha.get(f, {})) | set(hb.get(f, {}))):
            if ha.get(f, {}).get(k_) == hb.get(f, {}).get(k_):
                same += 1
            else:
                diff += 1
                first.append(f"{f}:{k_}")
    print(f"[ref] compare {da} {db}: {len(files)} files · {same} tensors identical, {diff} differ" +
          (f" — first {first[:8]}" if diff else ""), flush=True)
    return diff == 0 and same > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models")
    ap.add_argument("--draft", default="/draft")
    ap.add_argument("--out", default="/work/ref/s1")
    ap.add_argument("--names", default="short,ko_short,code,image,video,doc_long")
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--gen", type=int, default=48, help="tokens the DFlash-2 greedy rounds produce")
    ap.add_argument("--tp", type=int, default=1, choices=(1, 2))
    ap.add_argument("--ffn", choices=("a4", "a16"), default="a4",
                    help="FFN activations: a4 = NVFP4 (the label, decision D2), a16 = bf16 (SGLang's Marlin on SM12x)")
    ap.add_argument("--kv", choices=("fp8", "bf16"), default="fp8",
                    help="the target's KV cache rows: fp8 = e4m3 with scale 1 (the boss's 12-19 choice; SGLang "
                         "--kv-cache-dtype fp8_e4m3, no scales in the checkpoint), bf16 = the official default")
    ap.add_argument("--repeat", default="", help="prompts run once more into <out>/repeat, then compared bitwise")
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args()
    if a.compare:
        sys.exit(0 if compare(*a.compare) else 1)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[ref] {time.strftime('%H:%M:%S')} {msg}", flush=True)

    import prompts
    from tokenizers import Tokenizer
    ck, dk = Ckpt(a.model), Ckpt(a.draft)
    cfg = Cfg(ck, dk)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    tmpl = prompts.template(a.model)
    names = [x for x in a.names.split(",") if x]
    rep = [x for x in a.repeat.split(",") if x]
    with torch.no_grad():
        T_ = Target(ck, cfg, log)
        Dr = Drafter(dk, cfg, log)
        vis = None
        if any(n in ("image", "video") for n in names + rep):
            from mg15_vision_ref import VisionRef
            vis = VisionRef(ck, DEV, log)
        built = {n: build_prompt(n, a, tok, tmpl, vis, log) for n in dict.fromkeys(names + rep)}
        json.dump({n: v[0] for n, v in built.items()}, open(os.path.join(a.out, "prompts.json"), "w"))
        hashes, res = {}, {}
        for n in names:
            res[n] = run(T_, Dr, vis, tok, n, built[n][0], built[n][1], a, a.out, hashes, log)
        json.dump(hashes, open(os.path.join(a.out, "hashes.json"), "w"), indent=1)
        det = None
        if rep:
            ro = os.path.join(a.out, "repeat")
            os.makedirs(ro, exist_ok=True)
            h2 = {}
            for n in rep:
                run(T_, Dr, vis, tok, n, built[n][0], built[n][1], a, ro, h2, log)
            json.dump(h2, open(os.path.join(ro, "hashes.json"), "w"), indent=1)
            det = compare(a.out, ro, set(rep))
            log(f"determinism ({','.join(rep)} twice in one process): {'IDENTICAL' if det else 'DIFFERENT'}")
    meta = {"model": a.model, "draft": a.draft, "tp": a.tp, "ffn": a.ffn, "kv": a.kv, "decode": a.decode, "gen": a.gen,
            "detail_layers": list(DETAIL), "notes": T_.notes + Dr.notes, "results": res, "repeat": rep,
            "deterministic": det, "read_gib": round((ck.bytes + dk.bytes) / 2**30, 2),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if DEV == "cuda" else None,
            "seconds": round(time.time() - t0), "official": SG_COMMIT,
            "input_scales": {f"L{l}": [L.gate.isc, L.up.isc, L.down.isc] for l, L in enumerate(T_.L)},
            "weight_scale_2": {f"L{l}": [L.q.g, L.k.g, L.v.g, L.g.g, L.o.g, L.gate.g, L.up.g, L.down.g]
                               for l, L in enumerate(T_.L)}}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    log(f"done · {meta['read_gib']} GiB read · peak {meta['peak_gib']} GiB on the GPU · {time.time() - t0:.0f} s "
        f"→ {a.out}")
    if det is False:
        sys.exit(3)


if __name__ == "__main__":
    main()
