#!/usr/bin/env python3
"""dfl2_ref.py — one DFlash-2 draft block of Muse Glimmer 1.5's drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
@29586efd) in plain PyTorch: the answer key of the engine's drafter (engine/tests/test_dfl2.py; model/dflash.h on the
common core/drafter.h Markov kind kSelector, kernels/dsk dsk + dfl2). From GLM-5.3's reference (git f122f28^
models/glm-5.3/tools/ref/dfl2_ref.py, the unit that passed 12-11 against the same kernels), the shape changed and the
weights read as stored. Written from the maker's forward, nothing imported from it: vLLM PR #75696 @9a768a06
model_executor/models/qwen3_dflash2.py — DFlashGroupedConv (prepare / finish, [side][tap][group] coefficients, base
[side][tap][H]), DFlash2Qwen3DecoderLayer.forward, CandidateSelector + _score_edges_reference, compute_candidates (the
target head's top 16, no output_multiplier / softcap in this config); v1/worker/gpu/spec_decode/dflash2/speculator.py
(the anchor + 15 mask rows, drafts from the mask rows); SGLang PR #59492 @871b8b40 models/dflash.py sample_path (the
walk). Meta muse-inference's forms (ET examples/models/muse-glimmer @3c0b0e2a — the engine's Config::muse_round, the
default here: muse=True): the conv and the selector's last sum at model/dflash2.py's rounding points
(DFlashGroupedConv._convolve, CandidateSelector.forward), the NVFP4 weights in its 16-bit decode (load(muse=True):
loaders/dflash_loader.py:476-535 per_tensor_scale = weight_scale_2, no global_scale; ET backends/cuda
nvfp4_small_m_gemm.py:20-45), the candidates the top 16 of the bf16 head values (model/dflash_model.py:553-568), the
cache bf16 (export/export_dflash.py:399, 1525); muse=False: z-lab's bf16 points and the exact weights (GLM's reference,
the dsk kernels' default); the rest at the common dsk kernels' (z-lab's bf16 forward).

  weights  as stored: NVFP4 W4A16 (q / k / v / o, gate / up / down, fc) — muse: w = bf16(fl(e2m1 · fl(e4m3 · g))) (g the
           stored _scale_2; dequant_muse), else exactly w = e2m1 · e4m3 · g (common tools/nvfp4_ref.py dequant); BF16 as
           stored (the convs' kernel_projection, hidden_projection, the codebooks, norms, base kernels)
  context  per committed target row r at position p_r: f = bf16(taps(r) @ fcᵀ) (taps: the target's residual after
           layers 1, 13, 25, 37, 49, bf16 [5 · 6656]), n = rms_{hidden_norm}(f); per layer l: k = rope(rms_{k_norm_l}(
           bf16(n @ k_projᵀ)), p_r), v = bf16(n @ v_projᵀ) → layer l's K / V at p_r (bf16 — muse-inference's draft
           cache, the engine's; k_fp8 / v_fp8: e4m3 unit scale, satfinite RNE, the engine before 12-21) — no input
           norm, no conv
  block    anchor P (the position of `last`), rows j = 0 … 15 at P + j: x_0 = embed[last], x_j = embed[201818] (the
           target's raw NVFP4 embedding rows, bf16); 5 layers: h = rms_{input_layernorm}(res); c = bf16(h @
           attention_conv.kernel_projectionᵀ) ([side 2][tap 2][416]); x' = conv(h; c side 0, base_kernel[0]); q, k, v =
           bf16(x' @ Wᵀ); q, k per-head rms (q_norm / k_norm) → rope (neox, θ 5e5) — q bf16, k the cache's; the block's K / V at
           P … P + 15 first; attention non-causal, row j sees kp with max(0, P + j − 2047) ≤ kp ≤ P + 15 (|q − k| <
           2048), scale 128^-0.5, GQA 32 / 8, o bf16; a = conv(bf16(o @ o_projᵀ); c side 1, base_kernel[1]), res =
           bf16(res + a); h = rms_{post_attention_layernorm}(res); the same around the MLP with mlp_conv: m = bf16(bf16(
           silu(g) · u) @ downᵀ) (g ‖ u = bf16(x'' @ [gate; up]ᵀ)), res = bf16(res + conv(m; side 1)); H = rms_{norm}(res)
  conv     group 16 (d = c[side][tap][channel // 16], b = base_kernel[side][tap][channel]), x_{−1} = 0 (F.pad): muse —
           fp32 c0 = b0 + d0, c1 = b1 + d1, o = c0·x_t, o = o + c1·x_{t−1} (separate fp32 ops), bf16(o) once; z-lab —
           o = bf16(b0·x_t); o = bf16(o + d0·x_t); o = bf16(o + bf16(b1·x_{t−1})); o = bf16(o + d1·x_{t−1})
  selector draft t = block row t + 1: u = bf16(H_t @ headᵀ) (fp32 sums: the target's NVFP4 head, raw logits);
           candidates = the 16 largest u — the bf16 values (ties: the lower id); hp_t = bf16(H_t @ hidden_projectionᵀ); A / B = the bf16
           predecessor / successor codebook rows; S[t][p][c] = u_c + bf16(Σ_r bf16(A[prev_p][r] · hp_t[r]) · B[c][r])
           in fp32 (muse; z-lab: bf16 of that), prev = last at t = 0 (every p), cand[t − 1][p] after; walk: p_0 = 0, greedy = the largest S[t][p_t]
           (ties: the lower token id), p_{t+1} = its index — or, teacher-forced, the index of teacher[t]
rms_w(x) = bf16(bf16(x · rsqrt(mean x² + eps)) · w), eps 1e-5. GEMMs: fp32 sums of the bf16 values and the weights' fp32
values (TF32 off), one bf16 rounding. RoPE fp32 (inverse frequencies from fp64). Attention: pv_bf16 — P = exp(s − max)
rounded to bf16 for P·V, the fp32 P's sum divides (FlashAttention's second GEMM); else an fp32 softmax (the spread between
two legitimate roundings). Dims: the module's D (Glimmer's); tests build smaller ones (Dims(...)).
Library: Draft(Weights(load(file)), embed, head).ctx(slot, taps, pos) / .block(slot, P, last) / .select(H, last, ids,
teacher)."""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "..", "..", "..", "common", "tools"), os.path.join(HERE, "..")):  # tree / export
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
from nvfp4_ref import dequant  # noqa: E402  (common tools/: w = e2m1 · e4m3 · g)


class Dims:
    def __init__(self, H=6656, NL=5, NQ=32, NKV=8, HD=128, INTER=19968, BLOCK=16, NT=5, TOPK=16, RANK=256, V=202048,
                 GROUP=16, WINDOW=2048, MASK=201818, EPS=1e-5, THETA=5e5, TAPS=(1, 13, 25, 37, 49), TARGET_LAYERS=52):
        self.H, self.NL, self.NQ, self.NKV, self.HD, self.INTER = H, NL, NQ, NKV, HD, INTER
        self.BLOCK, self.NT, self.TOPK, self.RANK, self.V, self.GROUP = BLOCK, NT, TOPK, RANK, V, GROUP
        self.WINDOW, self.MASK, self.EPS, self.THETA = WINDOW, MASK, EPS, THETA
        self.TAPS, self.TARGET_LAYERS = tuple(TAPS), TARGET_LAYERS
        self.ND, self.G = BLOCK - 1, H // GROUP


D = Dims()


def cfg_check(path, d=D):
    """config.json beside the weights vs the shape built here → mismatch lines (empty: it matches)"""
    p = os.path.join(path, "config.json")
    if not os.path.exists(p):
        return [f"{p}: missing (not checked)"]
    c = json.load(open(p))
    dc = c.get("dflash_config", {}) or {}

    def get(k, default=None):
        return dc.get(k, c.get(k, default))

    theta = get("rope_theta", (c.get("rope_parameters") or c.get("rope_scaling") or {}).get("rope_theta"))
    want = {"hidden_size": d.H, "num_hidden_layers": d.NL, "num_attention_heads": d.NQ, "num_key_value_heads": d.NKV,
            "head_dim": d.HD, "intermediate_size": d.INTER, "block_size": d.BLOCK, "mask_token_id": d.MASK,
            "sliding_window": d.WINDOW, "conv_group_size": d.GROUP, "conv_kernel_size": 2, "selector_top_k": d.TOPK,
            "selector_rank": d.RANK, "vocab_size": d.V, "num_target_layers": d.TARGET_LAYERS}
    out = [f"{k} {get(k)} (built for {v})" for k, v in want.items() if get(k) != v]
    if theta is None or float(theta) != d.THETA:
        out.append(f"rope_theta {theta} (built for {d.THETA})")
    if abs(float(get("rms_norm_eps", d.EPS)) - d.EPS) > 1e-12:
        out.append(f"rms_norm_eps {get('rms_norm_eps')} (built for {d.EPS})")
    if tuple(get("target_layer_ids", ())) != d.TAPS:
        out.append(f"target_layer_ids {get('target_layer_ids')} (built for {list(d.TAPS)})")
    lt = c.get("layer_types")
    if not lt or any(x != "sliding_attention" for x in lt):
        out.append(f"layer_types {lt} (built for all sliding_attention: the window applies)")
    if get("is_causal", None) is not False:
        out.append(f"is_causal {get('is_causal')} (built for false)")
    for k, ident in (("output_multiplier", 1.0), ("input_embedding_scale", 1.0)):
        if float(get(k, ident)) != ident:
            out.append(f"{k} {get(k)} (built for {ident})")
    if float(get("final_logit_softcapping", 0) or 0) > 0:
        out.append(f"final_logit_softcapping {get('final_logit_softcapping')} (built for none)")
    return out


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_muse(codes, scales, g):
    """(codes u8 [n, k/2] — element 2j the low nibble —, scales e4m3 [n, k/16], g fp32 scalar) → fp32 [n, k] holding
    bf16 values: muse-inference's 16-bit decode of a ModelOpt W4A16 weight (per_tensor_scale = g = weight_scale_2, no
    global_scale): c = fl(e4m3 · g) a 16-block, w = bf16(fl(e2m1 · c)), sign from bit 3 (code 8: −0)"""
    n = codes.shape[0]
    c = torch.stack([(codes & 15).long(), (codes >> 4).long()], -1).view(n, -1)
    e = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)[c & 7]
    e = torch.where(c >= 8, -e, e)
    cs = scales.float() * g.float()                                      # fl(e4m3 · g), fp32
    return rbf(e.view(n, -1, 16) * cs.unsqueeze(-1)).view(n, -1)       # bf16(fl(e2m1 · c))


def load(file, device="cuda", muse=True):
    """the drafter's tensors {name: fp32} as stored: NVFP4 (U8 codes + _scale + _scale_2) decoded — muse: muse-inference's
    16-bit decode (dequant_muse), else exact (nvfp4_ref.dequant) —, BF16 as is. Also returns {name: 'nvfp4' | 'bf16'}
    (the stored format)"""
    from safetensors import safe_open
    W, fmt = {}, {}
    with safe_open(file, "pt", device=device) as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if (k.endswith("_scale") and k[:-6] in keys) or (k.endswith("_scale_2") and k[:-8] in keys):
                continue
            t = f.get_tensor(k)
            if t.dtype == torch.uint8:
                g = f.get_tensor(k + "_scale_2").float().reshape(())
                W[k], fmt[k] = (dequant_muse if muse else dequant)(t, f.get_tensor(k + "_scale"), g), "nvfp4"
            else:
                W[k], fmt[k] = t.float(), str(t.dtype).replace("torch.", "")
    return W, fmt


def rbf(x):
    return x.bfloat16().float()


def e4m3(x):
    """the cache's e4m3 unit-scale value (satfinite: clamped to ±448, then round to nearest even)"""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def rms(x, w, eps):
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return rbf(rbf(x * r) * w.float())


def rope(x, pos, theta):
    """neox on [T, heads, 128] fp32 values, pos [T] → fp32 (rounded by the caller)"""
    inv = torch.tensor([1.0 / theta ** (2 * i / 128.0) for i in range(64)], dtype=torch.float64).float().to(x.device)
    ang = pos.float()[:, None] * inv[None, :]
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., :64], x[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def conv(x, c, side, base, d=D, muse=True):
    """one block's rows x [block, H] (bf16 values), c [block, 4 · G] the kernel projection's bf16 rows ([side][tap]
    [group]), base base_kernel [side 2][tap 2][H] → [block, H]. muse: Meta muse-inference's _convolve (coefficients =
    base.float() + delta.float(); output = c0 · x; output = output + c1 · shifted; .to(bf16) once — torch eager, one op
    at a time: no FMA); else z-lab's bf16 rounding points (the dsk conv2's default)"""
    dd = c.view(x.shape[0], 2, 2, d.G)[:, side].repeat_interleave(d.GROUP, -1)  # [block][tap][H]
    b = base.view(2, 2, d.H)[side]                                              # [tap][H]
    xp = torch.zeros_like(x)
    xp[1:] = x[:-1]  # the previous block row (row 0: zeros — F.pad)
    if muse:
        c0, c1 = b[0][None] + dd[:, 0], b[1][None] + dd[:, 1]
        return rbf(c0 * x + c1 * xp)  # (each a separate fp32 op: product, product, sum)
    o = rbf(b[0][None] * x)
    o = rbf(o + dd[:, 0] * x)  # (addcmul: one rounding — fp32 product, fp32 sum)
    o = rbf(o + rbf(b[1][None] * xp))
    return rbf(o + dd[:, 1] * xp)


def top16(u, k=16):
    """the k largest of each row (ties: the lower id) → ids [n, k] long, values [n, k]"""
    v, i = torch.sort(u, dim=-1, descending=True, stable=True)
    return i[:, :k], v[:, :k]


def pick(row, ids):
    """index of the largest score of a row [16], ties to the lower token id (ids [16])"""
    hit = (row == row.max()).nonzero().flatten()
    return int(hit[torch.argmin(ids[hit])])


def scores(A, B, ids, u, hp, last, muse=True):
    """S [N][16 p][16 c] = u_c + bf16(Σ_r bf16(A[prev_p][r] · hp_t[r]) · B[ids_c][r]) (fp32 sums; muse: kept fp32 —
    unary.float() + pair.float(); else bf16 of it); ids [N, 16] long, u [N, 16] (bf16 values), hp [N, rank]; prev =
    last at t = 0, ids[t − 1] after"""
    k = ids.shape[1]
    prev = torch.cat([torch.full((1, k), int(last), dtype=torch.long, device=ids.device), ids[:-1]])
    w = rbf(A[prev] * hp[:, None, :])
    S = u[:, None, :] + rbf(torch.einsum("tpr,tcr->tpc", w, B[ids]))
    return S if muse else rbf(S)


class Weights:
    """load()'s tensors arranged for the forward (taken out of W)"""

    def __init__(self, W, d=D):
        def take(n):
            return W.pop(n) if n in W else W.pop(n + ".weight")
        self.d = d
        self.fc, self.hnorm, self.norm = take("fc.weight"), take("hidden_norm.weight"), take("norm.weight")
        self.hp = take("candidate_selector.hidden_projection.weight")
        self.A = rbf(take("candidate_selector.predecessor_codebook"))
        self.B = rbf(take("candidate_selector.successor_codebook"))
        self.L = []
        for l in range(d.NL):
            p = f"layers.{l}."
            g = lambda n: take(p + n)  # noqa: E731
            self.L.append(dict(
                q=g("self_attn.q_proj.weight"), k=g("self_attn.k_proj.weight"), v=g("self_attn.v_proj.weight"),
                o=g("self_attn.o_proj.weight"), gu=torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]),
                down=g("mlp.down_proj.weight"), in_ln=g("input_layernorm.weight"),
                post_ln=g("post_attention_layernorm.weight"), qn=g("self_attn.q_norm.weight"),
                kn=g("self_attn.k_norm.weight"), ac=g("attention_conv.kernel_projection.weight"),
                ab=g("attention_conv.base_kernel"), mc=g("mlp_conv.kernel_projection.weight"),
                mb=g("mlp_conv.base_kernel")))
        self.unused = sorted(W)


class Draft:
    def __init__(self, Wt, embed, head, pv_bf16=True, head_chunk=32768, k_fp8=False, v_fp8=False, muse=True):
        """Wt: Weights (load(muse=…) as this muse); embed: bf16 [V, H] (the target's raw input embedding rows); head:
        fp32 [V, H] (its head's weights) or a callable h [n, H] fp32 → logits [n, V] fp32 (fp32 sums; the candidates
        rank their bf16 values); muse: the conv and S at Meta muse-inference's rounding points (False: z-lab's);
        k_fp8 / v_fp8: an e4m3 cache (the engine before 12-21; default bf16, muse-inference's)"""
        torch.backends.cuda.matmul.allow_tf32 = False
        self.W, self.d, self.embed, self.pv16, self.kf8, self.vf8 = Wt, Wt.d, embed, pv_bf16, k_fp8, v_fp8
        self.muse = muse
        self.head = head if callable(head) else (lambda h: torch.cat(
            [h @ head[i:i + head_chunk].T for i in range(0, head.shape[0], head_chunk)], 1))
        self.dev = embed.device
        self.mx = {"ctx k": 0.0, "ctx v": 0.0, "block k": 0.0, "block v": 0.0}  # largest |k|, |v| before rounding
        self.K, self.V = {}, {}  # (slot, layer) → [positions, kv heads, 128] fp32 (the cache's values)

    def _put(self, slot, l, p0, k, v):
        d, key, n = self.d, (slot, l), p0 + k.shape[0]
        if key not in self.K:
            self.K[key] = torch.zeros(0, d.NKV, d.HD, device=k.device)
            self.V[key] = torch.zeros(0, d.NKV, d.HD, device=k.device)
        if self.K[key].shape[0] < n:
            pad = n - self.K[key].shape[0]
            self.K[key] = torch.cat([self.K[key], torch.zeros(pad, d.NKV, d.HD, device=k.device)])
            self.V[key] = torch.cat([self.V[key], torch.zeros(pad, d.NKV, d.HD, device=k.device)])
        self.K[key][p0:n] = e4m3(k) if self.kf8 else rbf(k)
        self.V[key][p0:n] = e4m3(v) if self.vf8 else rbf(v)

    def _max(self, what, k, v):
        self.mx[what + " k"] = max(self.mx[what + " k"], float(k.abs().max()))
        self.mx[what + " v"] = max(self.mx[what + " v"], float(v.abs().max()))

    @torch.no_grad()
    def ctx(self, slot, taps, pos):
        """committed rows of one slot at consecutive positions pos[0] …: taps bf16 [M, 5 · H]"""
        d = self.d
        pos = torch.as_tensor(pos, device=taps.device)
        n = rms(rbf(taps.float() @ self.W.fc.T), self.W.hnorm, d.EPS)
        for l in range(d.NL):
            L = self.W.L[l]
            k = rope(rms(rbf(n @ L["k"].T).view(-1, d.NKV, d.HD), L["kn"], d.EPS), pos, d.THETA)
            v = rbf(n @ L["v"].T).view(-1, d.NKV, d.HD)
            self._max("ctx", k, v)
            self._put(slot, l, int(pos[0]), k, v)

    def _attn(self, slot, l, q, pos, P):
        d = self.d
        lo = max(0, P - d.WINDOW + 1)
        K, Vv = self.K[(slot, l)][lo:P + d.BLOCK], self.V[(slot, l)][lo:P + d.BLOCK]
        kp = torch.arange(lo, P + d.BLOCK, device=q.device)
        ok = kp[None, :] >= pos[:, None] - d.WINDOW + 1  # [block, n]: row j's own window; every block key seen
        Kq, Vq = K.repeat_interleave(d.NQ // d.NKV, 1), Vv.repeat_interleave(d.NQ // d.NKV, 1)
        s = torch.einsum("qhd,khd->hqk", q, Kq) * (d.HD ** -0.5)
        s = s.masked_fill(~ok[None], float("-inf"))
        if self.pv16:
            pr = torch.exp(s - s.amax(-1, keepdim=True))
            o = torch.einsum("hqk,khd->qhd", rbf(pr), Vq) / pr.sum(-1).transpose(0, 1)[..., None]
        else:
            o = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), Vq)
        return rbf(o.reshape(d.BLOCK, d.NQ * d.HD))

    @torch.no_grad()
    def block(self, slot, P, last):
        """the layers on the block at anchor P after `last` → H [block, H] (bf16 values)"""
        d = self.d
        res = torch.cat([self.embed[last][None].float(), self.embed[d.MASK][None].float().expand(d.BLOCK - 1, d.H)])
        pos = torch.arange(P, P + d.BLOCK, device=self.dev)
        for l in range(d.NL):
            L = self.W.L[l]
            h = rms(res, L["in_ln"], d.EPS)
            c = rbf(h @ L["ac"].T)
            x = conv(h, c, 0, L["ab"], d, self.muse)
            q = rbf(rope(rms(rbf(x @ L["q"].T).view(d.BLOCK, d.NQ, d.HD), L["qn"], d.EPS), pos, d.THETA))
            k = rope(rms(rbf(x @ L["k"].T).view(d.BLOCK, d.NKV, d.HD), L["kn"], d.EPS), pos, d.THETA)
            v = rbf(x @ L["v"].T).view(d.BLOCK, d.NKV, d.HD)
            self._max("block", k, v)
            self._put(slot, l, P, k, v)
            o = self._attn(slot, l, q, pos, P)
            res = rbf(res + conv(rbf(o @ L["o"].T), c, 1, L["ab"], d, self.muse))
            h = rms(res, L["post_ln"], d.EPS)
            c = rbf(h @ L["mc"].T)
            x = conv(h, c, 0, L["mb"], d, self.muse)
            gu = rbf(x @ L["gu"].T)
            g, u = gu[:, :d.INTER], gu[:, d.INTER:]
            m = rbf(rbf(g / (1 + torch.exp(-g)) * u) @ L["down"].T)
            res = rbf(res + conv(m, c, 1, L["mb"], d, self.muse))
        return rms(res, self.W.norm, d.EPS)

    @torch.no_grad()
    def select(self, Hh, last, ids=None, teacher=None):
        """the selector on a block's final rows Hh [block, H] after `last` → dict: ids [N, 16] long, u [N, 16], uall
        [N, V] (bf16 values of every logit), hp [N, rank], S [N, 16, 16], drafts [N] (greedy walk), picks [N] (their
        indices). ids None: the reference's own 16 largest; else these (the reference's u at them). teacher: the walk's
        next predecessor is teacher[t] where it is among ids[t] (teacher-forced)"""
        d = self.d
        Ht = Hh[1:]
        uall = rbf(self.head(Ht))
        if ids is None:
            ids, u = top16(uall, d.TOPK)
        else:
            ids = ids.long()
            u = uall.gather(1, ids)
        hp = rbf(Ht @ self.W.hp.T)
        S = scores(self.W.A, self.W.B, ids, u, hp, last, self.muse)
        p, drafts, picks = 0, [], []
        for t in range(d.ND):
            c = pick(S[t, p], ids[t])
            picks.append(c)
            drafts.append(int(ids[t, c]))
            p = c
            if teacher is not None:
                hit = (ids[t] == int(teacher[t])).nonzero().flatten()
                if hit.numel():
                    p = int(hit[0])
        return dict(ids=ids, u=u, uall=uall, hp=hp, S=S, drafts=drafts, picks=picks)


def smoke():
    """CPU run of the whole forward on a tiny random drafter (shapes and flow only; no answer key)"""
    torch.manual_seed(0)
    d = Dims(H=64, NL=2, NQ=4, NKV=2, INTER=96, BLOCK=4, V=300, RANK=32, WINDOW=8, MASK=299, TOPK=16)
    W = {"fc.weight": torch.randn(d.H, d.NT * d.H) * 0.05, "hidden_norm.weight": torch.ones(d.H),
         "norm.weight": torch.ones(d.H), "candidate_selector.hidden_projection.weight": torch.randn(d.RANK, d.H) * 0.1,
         "candidate_selector.predecessor_codebook": torch.randn(d.V, d.RANK),
         "candidate_selector.successor_codebook": torch.randn(d.V, d.RANK)}
    for l in range(d.NL):
        p = f"layers.{l}."
        for n, s in (("self_attn.q_proj", (d.NQ * d.HD, d.H)), ("self_attn.k_proj", (d.NKV * d.HD, d.H)),
                     ("self_attn.v_proj", (d.NKV * d.HD, d.H)), ("self_attn.o_proj", (d.H, d.NQ * d.HD)),
                     ("mlp.gate_proj", (d.INTER, d.H)), ("mlp.up_proj", (d.INTER, d.H)),
                     ("mlp.down_proj", (d.H, d.INTER)), ("attention_conv.kernel_projection", (4 * d.G, d.H)),
                     ("mlp_conv.kernel_projection", (4 * d.G, d.H))):
            W[p + n + ".weight"] = torch.randn(*s) * 0.05
        for n, s in (("input_layernorm", d.H), ("post_attention_layernorm", d.H), ("self_attn.q_norm", d.HD),
                     ("self_attn.k_norm", d.HD)):
            W[p + n + ".weight"] = torch.ones(s)
        for n in ("attention_conv", "mlp_conv"):
            b = torch.zeros(2, 2, d.H)
            b[:, 0] = 1.0
            W[p + n + ".base_kernel"] = b
    Wt = Weights(W, d)
    assert not Wt.unused, Wt.unused
    embed = torch.randn(d.V, d.H).bfloat16()
    head = torch.randn(d.V, d.H) * 0.1
    r = Draft(Wt, embed, head)
    r.dev = torch.device("cpu")
    for slot, n in ((0, 5), (1, 12)):
        r.ctx(slot, torch.randn(n, d.NT * d.H).bfloat16(), list(range(n)))
        Hh = r.block(slot, n, 7)
        sel = r.select(Hh, 7)
        assert Hh.shape == (d.BLOCK, d.H) and sel["S"].shape == (d.ND, d.TOPK, d.TOPK) and len(sel["drafts"]) == d.ND
        assert torch.isfinite(sel["S"]).all() and torch.isfinite(Hh).all()
        own = r.select(Hh, 7, ids=sel["ids"], teacher=sel["drafts"])
        assert own["drafts"] == sel["drafts"], (own["drafts"], sel["drafts"])
    return "smoke: ok (tiny random drafter: ctx, block, select, teacher-forced walk == own walk)"


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        print(smoke())
        sys.exit(0)
    print(__doc__)
    print(json.dumps({"H": D.H, "layers": D.NL, "block": D.BLOCK, "drafts": D.ND, "topk": D.TOPK, "rank": D.RANK}))
