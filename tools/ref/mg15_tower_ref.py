#!/usr/bin/env python3
"""mg15_tower_ref.py — Muse Glimmer 1.5's vision path (images and video) as the model maker's serving code computes it,
in torch, op by op: the gate reference of the engine's vision tower (engine/src/model/vision.{h,cc}, kernels/vision/tower.h;
engine/tests/test_vision.py — every stage on the engine's own taps, two forms). (glim-s1's tools/ref/mg15_vision_ref.py is
the prompt-level vision reference of the dumps: processor, token span, the rows the language model takes.)

Source (read, not imported: the PR needs the whole SGLang): Meta's SGLang PR #59492 @871b8b40
python/sglang/srt/models/muse_glimmer.py — muse_glimmer_bilinear_pos_embed_lookup :437, MuseGlimmerVisionPatchEmbedder
:510, MuseGlimmerVisionRotaryEmbedding :552, MuseGlimmerVisionMLP :569 (fc1 → gelu → fc2), MuseGlimmerVisionEncoderLayer
:600 (LayerNorm 1e-5, VisionAttention with qkv / proj biases), MuseGlimmerVisionModel :632 (window index, (w, h) + 1
positions, pixel_shuffle :688, _pool_video_features :724, _forward_chunk :763, forward's 16,384-patch chunks :827),
MuseGlimmerVisionAdapter :856 (gelu(fc2(gelu(fc1)))), get_image_feature / get_video_feature (vision_projection,
perception_emb_norm: RMSNorm without a weight, rms_norm_eps 1e-5); the window index is transformers.vision_utils
get_vision_window_index (spatial_merge_size 1, window 448 px / patch 14 = 32), the rotary application
transformers modeling_muse_glimmer.py:513 apply_rotary_pos_emb_vision (fp32 math) — its cos / sin as Meta muse-inference
builds them (12-21: ET examples/models/muse-glimmer vision/preprocess.h make_2d_rope, the CUDA runtime's host tables —
double angles, cos / sin rounded to fp32 once; model/model.py rotate_interleaved rotates in fp32), in place of SGLang's
bf16 cast. The formats as the
checkpoint labels them (modelopt MIXED_PRECISION): q / k / v / proj / fc2 MXFP8 W8A8 (activation MXFP8 1 × 32 by
FlashInfer mxfp8_quantize's rule: the library's ActMxBc), fc1 W4A16 NVFP4 (Marlin), the rest bf16.

Two forms of the same forward (Tower):
  bf16  as served: every module output rounded to bf16 where the module code rounds; the GEMMs accumulate in fp32 on
        the stored weights (dequantized exactly; TF32 off), MXFP8 activations quantized from the bf16 activation;
        attention on PyTorch's fused SDPA (flash for bf16: FlashAttention-2's bf16 P); LayerNorm / GELU torch's bf16 ops
  fp32  the truth the engine's and the served form's errors are set against: the same weights, every op in fp32 (MXFP8
        activations quantized from the fp32 activation — the W8A8 format), pixels as given (bf16: the processor's)
run(items) → taps {patch, embed, block<i>, post (window order: the engine's), shuffled, adapter, proj, out};
local(items, taps) runs every stage on the given taps of the stage before it (kernel correctness with nothing carried).
Items: dicts {pix: bf16 [t·h·w, 1176] (the processor's rows), t, h, w, video}.

  python3 tools/ref/mg15_tower_ref.py cpu      the CPU check (no weights: random small ones, 2 layers): the window
      index = transformers.vision_utils' (when importable), the position lookup's corners / weights, local = run on its own
      taps, a bf16 and an fp32 forward of an image and a video."""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F

BF = torch.bfloat16
DIM, HEADS, HD, DEPTH, INTER = 1536, 16, 96, 50, 8960
SHUF, PROJ, OUT = 6144, 4096, 6656
PATCH, TP, SIDE, WIN, THETA, EPS = 14, 2, 32, 32, 10000.0, 1e-5
FEAT = TP * 3 * PATCH * PATCH  # 1176
KEYS = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
# config vision_config.layer_types: window ×3 then full, ×12, then window, full
LAYER_FULL = [(i % 4 == 3) or i == DEPTH - 1 for i in range(DEPTH)]
# pass: the engine's rms error against the fp32 truth ≤ this × the served bf16 form's (Inkling / Nano: the official
# form's distance × a margin) — per stage on the same input (stage_gate), and at the end output (end_gate)
BF16_MARGIN = 1.25
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


# ------------------------------------------------------------------------------------------------------------ weights
def shard_files(model):
    if os.path.isfile(model):
        return [model]
    return sorted(os.path.join(model, f) for f in os.listdir(model) if f.endswith(".safetensors"))


def header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return n, json.loads(fh.read(n))


def load_vision_state(model):
    """the vision tensors (KEYS) of the checkpoint folder, as stored (cpu)"""
    from safetensors import safe_open
    sd = {}
    for f in shard_files(model):
        _, h = header(f)
        ks = [k for k in h if k != "__metadata__" and k.startswith(KEYS)]
        if ks:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in ks:
                    sd[k] = fh.get_tensor(k)
    if "model.vision_tower.patch_embedder.patch_embedding.weight" not in sd:
        raise SystemExit(f"{model}: no model.vision_tower.* tensors")
    return sd


def mxfp8_weight(w, s):
    """e4m3 [n, k] · ue8m0 [n, k/32] → fp32 (exact)"""
    sc = torch.pow(2.0, s.to(torch.int32).float() - 127.0)
    return w.float() * sc.repeat_interleave(32, dim=1)


def nvfp4_weight(codes, scale):
    """U8 [n, k/2] (low nibble the even k) · e4m3 [n, k/16] → e2m1 · s fp32 [n, k] (exact; weight_scale_2 apart)"""
    lo, hi = (codes & 0xF).long(), (codes >> 4).long()
    t = E2M1.to(codes.device)
    v = torch.stack([t[lo], t[hi]], dim=-1).reshape(codes.shape[0], -1)
    return v * scale.float().repeat_interleave(16, dim=1)


# -------------------------------------------------------------------------------------------------------------- pixels
def synthetic(w, h, seed=0):
    """a picture-like uint8 [h, w, 3] (gradients, discs, stripes, noise) — the processor's resized size given directly"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([xx / max(w - 1, 1), yy / max(h - 1, 1), 0.5 + 0.5 * np.sin((xx + yy) / 37.0)], -1) * 200
    for _ in range(12):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, max(16, min(w, h) / 4))
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = rng.uniform(0, 255, 3)
    img[(xx.astype(int) // 9) % 5 == 0] *= 0.6
    img += rng.normal(0, 6, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def normalize(frames):
    """uint8 [T, H, W, 3] → (x / 255 − 0.5) / 0.5 fp32 [T, 3, H, W] (the processor's rescale + IMAGENET_STANDARD), bf16"""
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    return ((t / 255.0 - 0.5) / 0.5).to(BF)


def _image_rows(x):
    x = torch.cat([x, x], dim=0)[None]             # [1, 2, 3, H, W] (the last frame repeated)
    gh, gw = x.shape[-2] // PATCH, x.shape[-1] // PATCH
    return x.view(1, 1, TP, 3, gh, PATCH, gw, PATCH).permute(0, 1, 4, 6, 2, 3, 5, 7).reshape(gh * gw, FEAT).contiguous()


def _video_rows(x):
    gt, gh, gw = x.shape[0] // TP, x.shape[-2] // PATCH, x.shape[-1] // PATCH
    return x.view(gt, TP, 3, gh, PATCH, gw, PATCH).permute(0, 3, 5, 1, 2, 4, 6).reshape(gt * gh * gw, FEAT).contiguous()


def _u8(frames):
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)


def image_item(rgb):
    """one image (uint8 [H, W, 3], H and W multiples of 28) → item: the frame repeated to the temporal patch 2, rows (gh,
    gw), features (tp, c, py, px) — MuseGlimmerImageProcessor._preprocess's view / permute; pix the normalized bf16 rows,
    bytes the same rows as uint8 (server/media.py's form: the tower normalizes them)"""
    p = _image_rows(normalize(rgb[None]))
    return {"pix": p, "bytes": _image_rows(_u8(rgb[None])), "t": 1, "h": rgb.shape[0] // PATCH,
            "w": rgb.shape[1] // PATCH, "video": False}


def video_item(frames):
    """frames uint8 [T, H, W, 3] (T even, H and W multiples of 56) → item: MuseGlimmerVideoProcessor.preprocess_video's
    view / permute (pix bf16, bytes uint8 as image_item)"""
    gt, gh, gw = frames.shape[0] // TP, frames.shape[1] // PATCH, frames.shape[2] // PATCH
    return {"pix": _video_rows(normalize(frames)), "bytes": _video_rows(_u8(frames)), "t": gt, "h": gh, "w": gw,
            "video": True}


# ---------------------------------------------------------------------------------------------------------- the forward
def window_index(grids):
    """transformers.vision_utils get_vision_window_index (spatial_merge_size 1, vit_merger_window_size 32) as written,
    grids [(t, h, w)] → (index [P] long, cu_window_seqlens)"""
    window_index, cu = [], [0]
    wid = 0
    for gt, gh, gw in grids:
        index = torch.arange(gt * gh * gw).reshape(gt, gh, gw)
        pad_h, pad_w = WIN - gh % WIN, WIN - gw % WIN
        nh, nw = (gh + pad_h) // WIN, (gw + pad_w) // WIN
        ip = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        ip = ip.reshape(gt, nh, WIN, nw, WIN).permute(0, 1, 3, 2, 4).reshape(gt, nh * nw, WIN, WIN)
        seqlens = (ip != -100).sum([2, 3]).reshape(-1)
        ip = ip.reshape(-1)
        window_index.append(ip[ip != -100] + wid)
        cu.extend((seqlens.cumsum(0) + cu[-1]).tolist())
        wid += gt * gh * gw
    cu = torch.unique_consecutive(torch.tensor(cu, dtype=torch.int32))
    return torch.cat(window_index), cu


def pos_lookup(grids):
    """SGLang muse_glimmer_bilinear_pos_embed_lookup(use_ij_pos_encoding=True) as written (cpu, fp32) → (indices [4, P],
    weights [4, P])"""
    side = SIDE
    ip, wp = [[] for _ in range(4)], [[] for _ in range(4)]
    for t, h, w in grids:
        h_grid = (torch.arange(h).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w).float() + 0.5) * (side / w) - 0.5
        h_floor, w_floor = torch.floor(h_grid).long(), torch.floor(w_grid).long()
        h_ceil, w_ceil = h_floor + 1, w_floor + 1
        h_frac, w_frac = h_grid - h_floor.float(), w_grid - w_floor.float()
        hfv, hcv = (h_floor >= 0) & (h_floor <= side - 1), (h_ceil >= 0) & (h_ceil <= side - 1)
        wfv, wcv = (w_floor >= 0) & (w_floor <= side - 1), (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor, h_ceil = h_floor.clamp(0, side - 1), h_ceil.clamp(0, side - 1)
        w_floor, w_ceil = w_floor.clamp(0, side - 1), w_ceil.clamp(0, side - 1)
        hfo, hco = h_floor * side, h_ceil * side
        ci = [(hfo[:, None] + w_floor[None, :]).flatten(), (hfo[:, None] + w_ceil[None, :]).flatten(),
              (hco[:, None] + w_floor[None, :]).flatten(), (hco[:, None] + w_ceil[None, :]).flatten()]
        cw = [((1 - h_frac)[:, None] * (1 - w_frac)[None, :] * (hfv[:, None] & wfv[None, :])).flatten(),
              ((1 - h_frac)[:, None] * w_frac[None, :] * (hfv[:, None] & wcv[None, :])).flatten(),
              (h_frac[:, None] * (1 - w_frac)[None, :] * (hcv[:, None] & wfv[None, :])).flatten(),
              (h_frac[:, None] * w_frac[None, :] * (hcv[:, None] & wcv[None, :])).flatten()]
        for c in range(4):
            ip[c].append(ci[c].repeat(t))
            wp[c].append(cw[c].repeat(t))
    return torch.stack([torch.cat(p) for p in ip]), torch.stack([torch.cat(p) for p in wp])


def positions(grids):
    """(w + 1, h + 1) a patch, processor order (get_vision_position_ids(merge 1).flip(-1) + 1)"""
    out = []
    for t, h, w in grids:
        hh, ww = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        out.append(torch.stack([ww.flatten(), hh.flatten()], -1).repeat(t, 1) + 1)
    return torch.cat(out)


def inv_freq():
    """1 / theta^(2j / 48), j < 24, in double (Meta muse-inference vision/preprocess.h make_2d_rope)"""
    sd = HD // 2
    return 1.0 / (THETA ** (torch.arange(0, sd, 2, dtype=torch.float64) / sd))


def rope_cos_sin(pos, device, dtype=None):
    """cos / sin [P, 48] fp32: (w + 1) freqs then (h + 1) freqs — angles, cos and sin in double, rounded to fp32 once
    (Meta muse-inference make_2d_rope: the CUDA runtime's tables); the same for both forms (dtype unused)"""
    f = pos.cpu().double()[:, :, None] * inv_freq()[None, None, :]
    f = torch.cat([f[:, 0], f[:, 1]], dim=-1)
    return f.cos().float().to(device), f.sin().float().to(device)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """apply_rotary_pos_emb_vision: x [P, H, 96]; cos / sin [P, 48] → cat twice (recomposition_frequencies), fp32 math"""
    c = torch.cat([cos, cos], -1)[:, None].float()
    s = torch.cat([sin, sin], -1)[:, None].float()
    xf = x.float()
    return (xf * c + rotate_half(xf) * s).to(x.dtype)


def mx_act(x):
    """MXFP8 activation as SGLang computes it (FlashInfer mxfp8_quantize; the library's ActMxBc, glim-s1's mx8): per 32
    values p = amax · fl(1/448), e8 = the bit-ceil exponent of p as UE8M0 (≤ 254), q = e4m3(clamp(x · 2^(127 − e8),
    ±448)) (e8 0: q 0) → q · 2^(e8 − 127) fp32 (the exact dequantized activation)"""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    p = y.abs().amax(-1, keepdim=True) * torch.tensor(1.0 / 448.0, dtype=torch.float32).item()
    bits = p.view(torch.int32)
    ex, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((ex != 0) | (man > 0x400000))
    e8 = torch.clamp(ex + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(e8), (254 - e8) << 23).view(torch.float32)
    q = (y * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * (e8 << 23).view(torch.float32)).reshape(shp)


class Tower:
    """the PR's vision path on `device` in `dtype` (bf16 served / fp32 truth); weights dequantized once (fp32, shared
    by both forms through `weights`)"""

    def __init__(self, sd_or_w, device="cuda", dtype=BF, layers=DEPTH, layer_full=None):
        self.dev, self.dt, self.layers = device, dtype, layers
        self.full = layer_full if layer_full is not None else LAYER_FULL
        self.w = sd_or_w if isinstance(sd_or_w, dict) and "blk" in sd_or_w else self.weights(sd_or_w, device, layers)
        self.sdpa_used = None

    @staticmethod
    def weights(sd, device, layers=DEPTH):
        g = lambda k: sd[k].to(device)  # noqa: E731
        V = "model.vision_tower."
        w = {"patch": g(V + "patch_embedder.patch_embedding.weight").float(),
             "pos": g(V + "patch_embedder.position_embedding_table.weight"),
             "pre": (g(V + "ln_pre.weight"), g(V + "ln_pre.bias")), "post": (g(V + "ln_post.weight"), g(V + "ln_post.bias")),
             "a1": g("model.vision_adapter.fc1.weight").float(), "a2": g("model.vision_adapter.fc2.weight").float(),
             "prj": g("model.vision_projection.weight").float(), "blk": []}
        for i in range(layers):
            p = f"{V}layers.{i}."
            mx = lambda n: mxfp8_weight(g(p + n + ".weight"), g(p + n + ".weight_scale_inv"))  # noqa: E731
            w["blk"].append(dict(
                qkv=torch.cat([mx("attn.q_proj"), mx("attn.k_proj"), mx("attn.v_proj")]),
                qkv_b=torch.cat([g(p + f"attn.{n}.bias") for n in ("q_proj", "k_proj", "v_proj")]),
                proj=mx("attn.proj"), proj_b=g(p + "attn.proj.bias"),
                fc1=nvfp4_weight(g(p + "mlp.fc1.weight"), g(p + "mlp.fc1.weight_scale")),
                fc1_g=float(sd[p + "mlp.fc1.weight_scale_2"].float().reshape(-1)[0]), fc1_b=g(p + "mlp.fc1.bias"),
                fc2=mx("mlp.fc2"), fc2_b=g(p + "mlp.fc2.bias"),
                n1=(g(p + "norm1.weight"), g(p + "norm1.bias")), n2=(g(p + "norm2.weight"), g(p + "norm2.bias"))))
        return w

    # ---- ops in this form
    def _cast(self, x):
        return x.to(BF) if self.dt == BF else x.float()

    def lin_mx(self, x, w, b):  # MXFP8 W8A8 + bias (bf16: the GEMM's bf16 output, then the bf16 bias add)
        y = mx_act(x) @ w.t()
        return (y.to(BF) + b) if self.dt == BF else y + b.float()

    def lin_fp4(self, x, w, g, b):
        """W4A16 NVFP4 + bias. bf16 (served): SGLang's Marlin path (glim-s1 read marlin_utils_fp4.py:135-138, 205,
        marlin_template.h:1373-1385) — bf16(Σ), times bf16(weight_scale_2) as a bf16 product, then + bias in bf16; fp32:
        acc · g + b. (The engine rounds once, bf16(fma(Σ, g, b)) with g in fp32: more precise at no cost.)"""
        acc = x.float() @ w.t()
        if self.dt != BF:
            return acc * g + b.float()
        gb = torch.tensor(g, dtype=torch.float32).to(BF).float()
        return (acc.to(BF).float() * gb).to(BF) + b

    def lin_bf(self, x, w):  # a bf16 weight, no bias
        return self._cast(x.float() @ w.t())

    def ln(self, x, wb):
        return F.layer_norm(x, (DIM,), wb[0].to(x.dtype), wb[1].to(x.dtype), EPS)

    def gelu(self, x):
        return F.gelu(x)

    def _sdpa(self, q, k, v):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        order = ([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if self.dt == BF else
                 [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        for b in order if self.dev != "cpu" else [SDPBackend.MATH]:
            try:
                with sdpa_kernel(b):
                    o = F.scaled_dot_product_attention(q[None], k[None], v[None], scale=HD ** -0.5)[0]
                self.sdpa_used = str(b).split(".")[-1]
                return o
            except RuntimeError:
                continue
        raise RuntimeError(f"no SDPA kernel for {self.dt} on {self.dev}")

    def block(self, x, b, cs, seqs):
        """MuseGlimmerVisionEncoderLayer on x [P, 1536] (window order), seqs the attention's sequences (rows)"""
        n = self.ln(x, b["n1"])
        qkv = self.lin_mx(n, b["qkv"], b["qkv_b"])
        q, k, v = (t.reshape(-1, HEADS, HD) for t in qkv.split(DIM, dim=-1))
        q, k = apply_rope(q, *cs), apply_rope(k, *cs)
        outs, s0 = [], 0
        for s in seqs:
            sl = slice(s0, s0 + s)
            o = self._sdpa(q[sl].transpose(0, 1), k[sl].transpose(0, 1), v[sl].transpose(0, 1))
            outs.append(o.transpose(0, 1).reshape(s, DIM))
            s0 += s
        h = x + self.lin_mx(torch.cat(outs), b["proj"], b["proj_b"])
        m = self.lin_fp4(self.ln(h, b["n2"]), b["fc1"], b["fc1_g"], b["fc1_b"])
        return h + self.lin_mx(self.gelu(m), b["fc2"], b["fc2_b"])

    def _meta(self, items):
        grids = [(it["t"], it["h"], it["w"]) for it in items]
        win, cu = window_index(grids)
        seq_win = (cu[1:] - cu[:-1]).tolist()
        seq_full = [h * w for t, h, w in grids for _ in range(t)]
        idx, wt = pos_lookup(grids)
        cs = rope_cos_sin(positions(grids)[win], self.dev, self.dt)
        return grids, win, seq_win, seq_full, idx, wt, cs

    def pos_add(self, e, idx, wt, win):
        """embeddings + pos_embeds.to(dtype), rows in the window order (e already permuted)"""
        p = (self.w["pos"][idx.to(self.dev)].float() * wt.to(self.dev)[:, :, None]).sum(0)
        p = p[win.to(self.dev)]
        return (e + p.to(BF)) if self.dt == BF else e + p

    def tail(self, post_win, items, win):
        """window-order ln_post rows → (shuffled, adapter, proj, out): pool (video), pixel_shuffle, adapter, projection,
        perception_emb_norm"""
        n = torch.empty_like(post_win)
        n[win.to(self.dev)] = post_win  # back to the processor order
        outs, o = [], 0
        for it in items:
            t, h, w = it["t"], it["h"], it["w"]
            c = n[o:o + t * h * w]
            o += t * h * w
            if it["video"]:
                c = c.view(t, h // 2, 2, w // 2, 2, DIM).float().mean(dim=(2, 4))
                c = self._cast(c).reshape(-1, DIM)
                h, w = h // 2, w // 2
            perm = torch.arange(h * w, device=self.dev).view(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).reshape(-1)
            perm = (perm[None] + (torch.arange(t, device=self.dev) * h * w)[:, None]).reshape(-1)
            outs.append(c[perm].view(-1, 4, DIM).permute(0, 2, 1).reshape(-1, SHUF))
        u = torch.cat(outs)
        return u

    def adapter(self, u):
        return self.gelu(self.lin_bf(self.gelu(self.lin_bf(u, self.w["a1"])), self.w["a2"]))

    def rms(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
        return self._cast(y)

    @torch.inference_mode()
    def run(self, items):
        grids, win, seq_win, seq_full, idx, wt, cs = self._meta(items)
        pix = torch.cat([it["pix"] for it in items]).to(self.dev)
        if self.dt != BF:
            pix = pix.float()
        t = {}
        wd = win.to(self.dev)
        t["patch"] = self.lin_bf(pix, self.w["patch"])[wd]
        x = t["embed"] = self.ln(self.pos_add(t["patch"], idx, wt, win), self.w["pre"])
        for i, b in enumerate(self.w["blk"][: self.layers]):
            x = t[f"block{i}"] = self.block(x, b, cs, seq_full if self.full[i] else seq_win)
        t["post"] = self.ln(x, self.w["post"])
        t["shuffled"] = self.tail(t["post"], items, win)
        t["adapter"] = self.adapter(t["shuffled"])
        t["proj"] = self.lin_bf(t["adapter"], self.w["prj"])
        t["out"] = self.rms(t["proj"])
        t["_win"] = win
        return t

    @torch.inference_mode()
    def local(self, items, taps):
        """every stage on the engine's previous tap (upcast exactly for fp32) → {stage: this form's output}"""
        grids, win, seq_win, seq_full, idx, wt, cs = self._meta(items)
        y = lambda k: self._cast(taps[k].to(self.dev))  # noqa: E731
        pix = torch.cat([it["pix"] for it in items]).to(self.dev)
        o = {"patch": self.lin_bf(pix if self.dt == BF else pix.float(), self.w["patch"])[win.to(self.dev)]}
        o["embed"] = self.ln(self.pos_add(y("patch"), idx, wt, win), self.w["pre"])
        for i, b in enumerate(self.w["blk"][: self.layers]):
            o[f"block{i}"] = self.block(y(f"block{i - 1}" if i else "embed"), b, cs, seq_full if self.full[i] else seq_win)
        o["post"] = self.ln(y(f"block{self.layers - 1}"), self.w["post"])
        o["shuffled"] = self.tail(y("post"), items, win)
        o["adapter"] = self.adapter(y("shuffled"))
        o["proj"] = self.lin_bf(y("adapter"), self.w["prj"])
        o["out"] = self.rms(y("proj"))
        return o


def stage_names(layers=DEPTH):
    return ["patch", "embed"] + [f"block{i}" for i in range(layers)] + ["post", "shuffled", "adapter", "proj", "out"]


def out_rows(it):
    return it["t"] * it["h"] * it["w"] // (16 if it["video"] else 4)


# --------------------------------------------------------------------------------------------------------------- gates
def rel(a, b):
    """max |a − b| / max |b| and the relative RMS (fp32)"""
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    return float(d.max() / b.abs().max().clamp_min(1e-30)), float(d.pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def stage_gate(eng, loc16, loc32, names):
    """kernel correctness stage by stage on the engine's own previous tap → [(stage, engine err, served err, bitwise share
    vs served, ok)]"""
    rows = []
    for k in names:
        e16 = eng[k].to(BF).cpu()
        same = (e16.view(torch.int16) == loc16[k].to(BF).cpu().view(torch.int16))
        er, sr = rel(eng[k], loc32[k])[1], rel(loc16[k], loc32[k])[1]
        rows.append((k, er, sr, float(same.float().mean()), er <= BF16_MARGIN * sr))
    return rows


def end_gate(eng, truth, served):
    er, sr = rel(eng, truth)[1], rel(served, truth)[1]
    return er, sr, BF16_MARGIN * sr, er <= BF16_MARGIN * sr


# ---------------------------------------------------------------------------------------------------------------- cpu
def random_state(layers=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(BF)  # noqa: E731

    def mx(n, k):
        w = (torch.randn(n, k, generator=g) * 0.5).to(torch.float8_e4m3fn)
        return w, torch.full((n, k // 32), 121, dtype=torch.uint8)  # 2^-6

    V = "model.vision_tower."
    sd = {V + "patch_embedder.patch_embedding.weight": r(DIM, FEAT),
          V + "patch_embedder.position_embedding_table.weight": r(SIDE * SIDE, DIM, sc=0.1),
          V + "ln_pre.weight": 1 + r(DIM), V + "ln_pre.bias": r(DIM), V + "ln_post.weight": 1 + r(DIM),
          V + "ln_post.bias": r(DIM), "model.vision_adapter.fc1.weight": r(PROJ, SHUF),
          "model.vision_adapter.fc2.weight": r(PROJ, PROJ), "model.vision_projection.weight": r(OUT, PROJ)}
    for i in range(layers):
        p = f"{V}layers.{i}."
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            sd[p + f"attn.{n}.weight"], sd[p + f"attn.{n}.weight_scale_inv"] = mx(DIM, DIM)
            sd[p + f"attn.{n}.bias"] = r(DIM)
        sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.weight_scale_inv"] = mx(DIM, INTER)
        sd[p + "mlp.fc2.bias"] = r(DIM)
        sd[p + "mlp.fc1.weight"] = torch.randint(0, 256, (INTER, DIM // 2), generator=g, dtype=torch.uint8)
        sd[p + "mlp.fc1.weight_scale"] = torch.full((INTER, DIM // 16), 0.25).to(torch.float8_e4m3fn)
        sd[p + "mlp.fc1.weight_scale_2"] = torch.tensor([0.01])
        sd[p + "mlp.fc1.bias"] = r(INTER)
        for n in ("norm1", "norm2"):
            sd[p + f"{n}.weight"], sd[p + f"{n}.bias"] = 1 + r(DIM), r(DIM)
    return sd


def cpu_check():
    ok = True
    grids = [(1, 36, 70), (3, 8, 12), (1, 64, 32)]
    win, cu = window_index(grids)
    try:
        from transformers.vision_utils import get_vision_window_index
        wt, ct = get_vision_window_index(torch.tensor(grids), spatial_merge_size=1, window_size=WIN * PATCH,
                                         patch_size=PATCH)
        w_ok = torch.equal(win, wt) and torch.equal(cu, ct)
        print(f"[vref] window index = transformers.vision_utils' (grids {grids}) · {'ok' if w_ok else 'FAIL'}")
        ok &= w_ok
    except ImportError:
        print("[vref] window index: transformers.vision_utils not importable, not compared")
    idx, wts = pos_lookup(grids)
    p_ok = idx.shape == (4, sum(t * h * w for t, h, w in grids)) and bool((wts.sum(0) <= 1 + 1e-6).all())
    print(f"[vref] position lookup: {idx.shape[1]} rows · weight sums {float(wts.sum(0).min()):.4f} … "
          f"{float(wts.sum(0).max()):.4f} (edges < 1 by the zero padding) · {'ok' if p_ok else 'FAIL'}")
    sd = random_state()
    w = Tower.weights(sd, "cpu", 2)
    full = [False, True]
    t16, t32 = Tower(w, "cpu", BF, 2, full), Tower(w, "cpu", torch.float32, 2, full)
    items = [image_item(synthetic(70 * 14, 36 * 14, 1)), video_item(np.stack([synthetic(12 * 14, 8 * 14, s) for s in range(6)]))]
    r16, r32 = t16.run(items), t32.run(items)
    l16 = t16.local(items, r16)
    L = sum(out_rows(it) for it in items)
    shp = r16["out"].shape == (L, OUT) and all(torch.equal(l16[k], r16[k]) for k in stage_names(2))
    er = rel(r16["out"], r32["out"])[1]
    good = shp and er < 0.05
    ok &= good
    print(f"[vref] forward: image 36×70 + video 3×8×12 → out {tuple(r16['out'].shape)} (expected {L} rows), local = run "
          f"bitwise on its own taps {shp} · bf16 vs fp32 rms rel {er:.2e} · {'ok' if good else 'FAIL'}")
    print(f"[vref] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["cpu"])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    raise SystemExit(0 if cpu_check() else 1)
