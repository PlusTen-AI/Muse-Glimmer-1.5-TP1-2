#!/usr/bin/env python3
"""mg15_fitq_ref.py — the FITQ form of the reference forward (tools/ref/mg15_ref.py --model <a FITQ 2.0 pack>): the answer
key of the engine's FITQ form in the gate (engine/tests/gate.py, the same dump keys). Everything but the linears is
mg15_ref.py's muse arithmetic as it stands — norms, q-norm / scale / RoPE, attention, the KV forms (--kv), the gate,
the boundaries, SwiGLU on the fp32 halves (muse's swiglu_fp32), the logit path; FitqTarget.forward is Target.forward
with the projections swapped and nothing else. The linears are the pack's, decoded by FITQ v2.0.2's own reader
(fitq.format.reader HxFile: code values q, centre, the record's stored unit, FP32 s_row, the ±1 sign records) and
computed as the engine's library computes them (common kernels/fitq/fitq_dense.h "Math"; only sum orders differ):
  xr  = fl(H128(fl(fp32(x) · σ_in)) · fl(2^-3.5)) per 128-block of k (fp32)
  A16 v = Σ_k fp16(xr)[k] · (q[n, k] − c)                    (fp32 sums of exact products)
  A8  per (row, 128-block b): amax = max(max |xr|, 1e-8), a = rne(fl(xr · fl(127 / amax))), s_b = fl(amax / 127)
      (FORMAT.md §4 on the fp32 x_rot); q8 = q (c ≤ 28.5) or q − 128 (fq5 / fq5p5 / fq6: c8 = c − 128);
      v = Σ_b fl(Σ a · q8) · s_b − c8 · Σ_b s_b · fl(Σ a)    (the int sums exact)
  z   = v · fl(s_row · unit);  rot_out 128: y = H128(z) · fl(2^-3.5) · σ_out;  rot_out 1 (the head): y = z
  out bf16(y) for the trunk's q / k / v / gate / o / down, fp32 y for gate / up (SwiGLU reads the fp32 halves, as
      muse's fused gate ‖ up epilogue) and for the head (the logit path rounds it to bf16 first, as for the NVFP4 head)
--fitq-act (the engine's server.fitq_act): a16 (every pass A16) | a8_prefill (the prompt pass A8, decode / verify /
draft passes A16) | a8 (every pass A8); the head is A16 in every pass (the engine's head op: kExl3Dec). --tp 2: o_proj /
down_proj per rank on its input columns (its 128-blocks), each partial rounded to bf16, then the bf16 sum (the engine's
all-reduce). Embedding: the int8row table, bf16(fp32(scale) · (u − 128)) (exact product, one rounding — the engine's
glue embed_gather8), then embed_norm as mg15_ref.py. Vision (image / video prompts): mg15_vision_ref.VisionRef on the
pack's tower — FITQ tower linears through FQ at the prompt kind (A8 under a8_prefill / a8), bf16 out, then the bias in
bf16 (the engine's tower.h bias_act); a BF16-exact tower's linears with the bias in the sum (one rounding).
Weights: q of every linear decoded once at its layer's first use and kept as uint8 on the device (~26 GB with the head),
the embedding table as stored (u8 + fp16), norms exact."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg15_quant import BF, DEV, F32  # noqa: E402
from mg15_ref import DETAIL, P, Layer, Target, attend, fp8_kv, nvfp4_kv, rms_c, rms_p, rope, silu_mul  # noqa: E402

MANIFEST = "fitq_manifest.json"
NCH = 8192  # output features a matmul chunk
_H = {}


def is_pack(d):
    return os.path.isfile(os.path.join(d, MANIFEST))


def h128(dev):
    """the Sylvester ±1 matrix H128 (unnormalized; symmetric): H[i, j] = (−1)^popcount(i & j)"""
    if dev not in _H:
        i = torch.arange(128)
        b = (i[:, None] & i[None, :])
        pc = torch.zeros_like(b)
        for k in range(7):
            pc += (b >> k) & 1
        _H[dev] = (1.0 - 2.0 * (pc & 1)).to(F32).to(dev)
    return _H[dev]


RS = torch.tensor(2.0 ** -3.5, dtype=F32).item()  # fl(2^-3.5): the library's rot128 / fwht128 factor


class FQ:
    """one FITQ 2.0 packed linear of the pack (rot_in 128; rot_out 128 or 1), in fitq_dense.h's arithmetic"""

    def __init__(self, hx, name):
        from fitq.format.reader import unpack_signs
        e = hx.entry(name)
        assert e["kind"] == "packed" and e["rot_in"] == 128 and e["rot_out"] in (128, 1), (name, e["kind"])
        self.hx, self.name = hx, name
        self.N, self.K = e["shape"]
        self.code, self.rot_out = e["code"], e["rot_out"]
        self.c = float(hx.code_params(e)[4])
        self.c8 = self.c - 128.0 if self.c > 64 else self.c  # (fq5 / fq5p5 / fq6: q ^ 0x80, FORMAT.md §2.2)
        self.zs = (hx._s_row(name).to(F32) * torch.tensor(float(e["unit"]), dtype=F32)).to(DEV)  # fl(s_row · unit)
        self.sin = (1.0 - 2.0 * hx.signs(e["sign_in"]).to(F32)).to(DEV)
        self.sout = ((1.0 - 2.0 * unpack_signs(hx._raw(name, "out_signs"), self.N, name).to(F32)).to(DEV)
                     if self.rot_out > 1 else None)
        self._q = None

    @property
    def q(self):
        """u8 code values [N, K] (decoded at first use by the reader, then kept on the device)"""
        if self._q is None:
            self._q = self.hx.qvalues(self.name, device=DEV).to(torch.uint8)  # (the reader's torch decode, on DEV)
        return self._q

    def rot(self, x, k0, k1):
        """xr fp32 [M, k1 − k0] of x's columns k0 … k1 (whole 128-blocks)"""
        M = x.shape[0]
        xs = x[:, k0:k1].float() * self.sin[k0:k1]
        return (xs.view(M, -1, 128) @ h128(xs.device)).view(M, -1) * RS

    def mm(self, x, a8=False, k0=0, k1=None):
        """fp32 y [M, N] of x [M, K] (bf16 values) — k0 / k1: a row-parallel rank's input columns"""
        k1 = self.K if k1 is None else k1
        assert k0 % 128 == 0 and k1 % 128 == 0
        xr = self.rot(x, k0, k1)
        q = self.q[:, k0:k1]
        M = x.shape[0]
        if not a8:
            xh = xr.half().float()
            v = torch.cat([xh @ (q[i:i + NCH].float() - self.c).t() for i in range(0, self.N, NCH)], -1)
        else:
            xb = xr.view(M, -1, 128)
            amax = xb.abs().amax(-1).clamp(min=1e-8)
            a = torch.round(xb * (127.0 / amax)[..., None]).clamp(-127, 127)
            s = amax / 127.0
            q8 = q.float() - (128.0 if self.c > 64 else 0.0)
            v = torch.zeros(M, self.N, dtype=F32, device=x.device)
            for b in range(xb.shape[1]):
                v = v + (a[:, b] @ q8[:, 128 * b:128 * (b + 1)].t()) * s[:, b:b + 1]
            S = (s * a.sum(-1)).sum(-1, keepdim=True)
            v = v - self.c8 * S
        z = v * self.zs
        if self.rot_out == 1:
            return z
        return (z.view(M, -1, 128) @ h128(z.device)).view(M, -1) * RS * self.sout

    def mm_rowpar(self, x, tp, a8):
        """a row-parallel linear: one sum (tp 1) or tp partials (their 128-blocks) rounded to bf16, then the bf16 sum"""
        if tp == 1:
            return self.mm(x, a8).to(BF)
        w = self.K // tp
        acc = None
        for r in range(tp):
            p = self.mm(x, a8, r * w, (r + 1) * w).to(BF).float()
            acc = p if acc is None else acc + p
        return acc.to(BF)


class FitqTarget(Target):
    """the target on a FITQ 2.0 pack (module doc): Target's interface and arithmetic, the pack's linears"""

    def __init__(self, pack, cfg, log, act="a16"):
        import time
        from fitq.format.reader import HxFile
        assert act in ("a16", "a8_prefill", "a8"), act
        t0 = time.time()
        self.cfg, c = cfg, cfg
        self.act, self.notes, self.ulps = act, [], {}
        self.hx = hx = HxFile(pack)
        self.L = []
        codes = {}
        for l in range(c.NL):
            p = f"{P}layers.{l}."
            L = Layer()
            for n, key in (("n_in", "input_layernorm"), ("n_pa", "post_attention_layernorm"),
                           ("n_pf", "pre_feedforward_layernorm"), ("n_pff", "post_feedforward_layernorm")):
                setattr(L, n, (hx.exact_tensor(p + key + ".weight").to(DEV) + 1.0).float())  # bf16(w + 1), as Target
            L.q, L.k, L.v, L.g, L.o = (FQ(hx, p + "self_attn." + x + ".weight") for x in
                                       ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"))
            L.gate, L.up, L.down = (FQ(hx, p + "mlp." + x + ".weight") for x in ("gate_proj", "up_proj", "down_proj"))
            for f in (L.q, L.k, L.v, L.g, L.o, L.gate, L.up, L.down):
                assert f.rot_out == 128, f.name
                codes[f.code] = codes.get(f.code, 0) + 1
            self.L.append(L)
        t = hx.table(P + "embed_tokens.weight")
        assert t["kind"] == "int8row", t["kind"]
        self.emb_u8, self.emb_sc = t["data"].to(DEV), t["scale"].to(F32).to(DEV)
        self.norm = hx.exact_tensor(P + "norm.weight").to(DEV)
        self.head = FQ(hx, "lm_head.weight")
        assert self.head.rot_out == 1
        from mg15_ref import inv_freq
        self.inv = inv_freq(c.theta, c.HD)
        log(f"target (FITQ pack {pack}) · {c.NL} layers · codes {dict(sorted(codes.items()))} · head {self.head.code} · "
            f"act {act} · {time.time() - t0:.0f} s (code values decoded at first use)")

    def a8(self, prefill):
        return self.act == "a8" or (self.act == "a8_prefill" and prefill)

    def embed_raw(self, ids):
        """the int8row rows: bf16(fp32(scale) · (u − 128)) — the product exact, one rounding"""
        return (self.emb_sc[ids][:, None] * (self.emb_u8[ids].float() - 128.0)).to(BF)

    def logits(self, hN, final=True):
        raw = self.head.mm(hN)  # (A16 in every pass: the engine's head op)
        return self.final(raw) if final else raw.to(BF).float()

    def head_stats(self, hN, nxt):
        """Target.head_stats over the pack's head: row chunks of the whole vocabulary"""
        nll, arg = [], []
        for i in range(0, hN.shape[0], 256):
            lg = self.final(self.head.mm(hN[i:i + 256]))
            n = nxt[i:i + 256]
            arg.append(lg.argmax(-1))
            ls = torch.logsumexp(lg, -1)
            tl = lg.gather(1, n.clamp(min=0)[:, None])[:, 0]
            nll.append(torch.where(n >= 0, ls - tl, torch.zeros_like(tl)))
        return torch.cat(nll), torch.cat(arg)

    def forward(self, x, p0, kv, tp, prefill, cap=None, kvd="nvfp4"):
        """Target.forward with the pack's linears (module doc) — every other line as Target.forward"""
        c = self.cfg
        M = x.shape[0]
        pos = torch.arange(p0, p0 + M, device=DEV)
        kpos = torch.arange(0, p0 + M, device=DEV)
        h = x
        taps = {}
        a8 = self.a8(prefill)

        def put(l, key, t, all_rows=False):
            if cap is None:
                return
            r = cap.get("rows")
            cap["D"][f"{cap.get('pre', '')}L{l}.{key}"] = t if (all_rows or r is None) else t[r]

        for l in range(c.NL):
            L, S = self.L[l], c.kind[l] == "S"
            det = cap is not None and cap.get("detail") and l in DETAIL
            a = rms_c(h, L.n_in, c.eps)
            q_lin, k_lin, v, gt = (f.mm(a, a8).to(BF) for f in (L.q, L.k, L.v, L.g))
            q = rms_p(q_lin.view(M, c.NQ, c.HD), c.eps)
            k = rms_p(k_lin.view(M, c.NKV, c.HD), c.eps)
            q = (q.float() * c.q_scale).to(BF)
            v = v.view(M, c.NKV, c.HD)
            if S:
                q, k = rope(q, pos, self.inv), rope(k, pos, self.inv)
            if kvd == "fp8" and not S:
                k, v = fp8_kv(k), fp8_kv(v)
            if kvd == "nvfp4" and not S:
                kn, kq, ks = nvfp4_kv(torch.stack([k[..., :c.HD // 2], k[..., c.HD // 2:]], -1).flatten(-2))
                k = torch.cat([kn[..., 0::2], kn[..., 1::2]], -1)
                v, vq, vs = nvfp4_kv(v)
                kv[l][2][p0:p0 + M], kv[l][3][p0:p0 + M], kv[l][4][p0:p0 + M], kv[l][5][p0:p0 + M] = kq, ks, vq, vs
            kv[l][0][p0:p0 + M] = k
            kv[l][1][p0:p0 + M] = v
            o = attend(q, kv[l][0][:p0 + M], kv[l][1][:p0 + M], pos, kpos, c.scale, c.WIN if S else None)
            og = (o.float() * torch.sigmoid(gt).float()).to(BF)
            y = L.o.mm_rowpar(og, tp, a8)
            h1 = (h.float() + rms_c(y, L.n_pa, c.peps).float()).to(BF)
            m = rms_c(h1, L.n_pf, c.eps)
            gf, uf = L.gate.mm(m, a8), L.up.mm(m, a8)  # fp32 halves (muse's swiglu_fp32 reads them unrounded)
            u = silu_mul(gf, uf)
            z = L.down.mm_rowpar(u, tp, a8)
            h = (h1.float() + rms_c(z, L.n_pff, c.peps).float()).to(BF)
            if l in c.taps:
                taps[l] = h
            for key, t in (("a", a), ("y", y), ("h1", h1), ("m", m), ("z", z), ("h", h)):
                put(l, key, t)
            if det:
                for key, t in (("q_lin", q_lin), ("k_lin", k_lin), ("q", q), ("g", gt), ("o", o), ("og", og),
                               ("gu", torch.cat([gf, uf], -1).to(BF)), ("u", u)):
                    put(l, key, t)
                put(l, "k", kv[l][0][:p0 + M].clone(), True)
                put(l, "v", kv[l][1][:p0 + M].clone(), True)
                if kvd == "nvfp4" and not S:
                    for key, i in (("kq", 2), ("ks", 3), ("vq", 4), ("vs", 5)):
                        put(l, key, kv[l][i][:p0 + M].clone(), True)
        return rms_p(h, c.eps, self.norm), taps
