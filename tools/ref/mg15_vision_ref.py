#!/usr/bin/env python3
"""mg15_vision_ref.py — torch reference of the Muse Glimmer 1.5 vision path (image / video → the rows that replace the
<|patch|> (200092) / <|video|> (200091) token embeddings) for the engine's correctness dumps. Torch + numpy + PIL +
safetensors-free (mg15_quant.Ckpt reads the shards); no transformers, no torchvision, no cv2.

Behaviour = SGLang PR #59492 @871b8b40 (SG = python/sglang/srt/), the serving code of record:
  · processor (SG/configs/muse_glimmer_processing.py, SG/multimodal/processors/muse_glimmer.py):
      image: aspect-kept grid of 28-px units ≤ max_image_tokens (:38-73), resized by PIL's LANCZOS on the uint8 RGB
        picture, uint8 out — Meta muse-inference's form (vision/preprocess.h:227-383 resize_rgb_lanczos, Pillow's
        LANCZOS bit for bit; the processor's resample 1; SG's stand-in BICUBIC :118-120 not taken; the
        engine's server/media.py _resize_lanczos); fused rescale + normalize (x − 127.5) / 127.5 in fp32
        (transformers TorchvisionBackend _fuse_mean_std_and_rescale_factor + tvF.normalize sub_/div_); the frame
        repeated to temporal 2; rows laid out (temporal, channel, py, px) (:150-178); pixel_values fp32 (the tower casts to bf16, SG/models :781).
        Prompt text = <|image_start|> + <|patch|> × n + <|image_end|> — the server's expansion (glim-s0
        server/media.py, as vLLM / transformers); SG puts the patches alone (MuseGlimmerProcessor.replace_image_token
        :485-490) — see IMAGE_START_END.
      video (decoder path, SG :300-341 + sample_frame_indices :268-284): n = int(N·2/fps), clamp [2, 600, N], even;
        linspace indices; timestamps = index / fps; LANCZOS (PIL) to a grid of 56-px units (14·2·√vcr) ≤ 256 a group;
        pad to even by the last frame; t/255 → (t − .5)/.5 in fp32 → bf16 (:394-406); rows (temporal, channel, py, px).
        Prompt: <|vid_start|> + per group "Time: {ts:.1f}s" + <|video|> × (h·w / (4·vcr)) + <|vid_frame_separator|>
        (last group: <|vid_end|>) (multimodal processor :98-112).
  · tower (SG/models/muse_glimmer.py:437-960): bf16 patch linear 1176 → 1536 + bilinear position grid (ij in 1.5,
    fp32 weights, fp32 sum → bf16, bf16 add) → ln_pre → window reorder (transformers vision_utils
    get_vision_window_index with merge 1, window = 32·14 px → 32×32 patches) → 50 blocks → inverse → ln_post →
    (video: 2×2 mean in fp32 → bf16) → pixel shuffle 2×2 (channel-major: c·4 + j) → adapter gelu(gelu(x W1) W2) →
    vision_projection → weightless RMSNorm (1e-5).
    Block: LN (fp32 inside, bf16 out) → q/k/v MXFP8 W8A8 (one activation quant of the LN output; bf16 GEMM out, then
    + bias in bf16: SG fp8_utils.py flashinfer_mxfp8_blockscaled_linear `output += bias`) → 2D RoPE (cos/sin fp32 as
    Meta muse-inference builds them — vision/preprocess.h make_2d_rope: double angles, rounded to fp32 once (12-21; SG
    casts them to bf16, :779-784), cat(cos, cos) to 96, NeoX rotate_half in fp32, one bf16 rounding: SG
    attention/vision.py _rotate_in_float) → softmax(q kᵀ / √96) v per segment in fp32 → bf16 → proj MXFP8 (+ bias) →
    residual bf16 → LN → fc1 W4A16 NVFP4 (Marlin: bf16(Σ) · bf16(weight_scale_2) rounded to bf16, then + bias in bf16; see lin_w4a16)
    → GELU erf (bf16 in/out) → fc2 MXFP8 (+ bias) → residual.
  · MXFP8 activation (mx8): SG on Blackwell runs FlashInfer's mxfp8_quantize (SG fp8_utils.py:1069-1072 backend
    choice, :2601-2665 flashinfer_mxfp8_blockscaled_linear); its rule as Mistral 5 Nano's verified m5n_ref.py mx8:
    per 1×32, e8 = biased exponent of fl(amax · fl(1/448)) + 1 when any mantissa bit is set, ≤ 254;
    q = e4m3_rne(clamp(x · 2^(127 − e8), ±448)). (mg15_quant.mxfp8_act, the vLLM torch form ceil(log2(amax / 448)),
    differs only where fl(amax/448) and amax·fl(1/448) round apart or log2 rounds onto a power of two.)
Code taken over (Apache-2.0): SG muse_glimmer_bilinear_pos_embed_lookup, aspect-size and frame-sampling helpers;
transformers vision_utils.py get_vision_window_index / get_vision_cu_seqlens / get_vision_position_ids.

Dump order: `patch`, `pos`, `ln_pre`, `ln_post`, `pool`, `shuffle` … are in patch order (row-major per frame group);
the block taps b{b}.* are in the window order the blocks run in (`win_idx` maps window position → patch index).
MG15_REF_DEV=cpu runs on the CPU (Mac smoke). CLI (node): python tools/ref/mg15_vision_ref.py --model DIR."""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg15_quant import BF, DEV, F32, mxfp8_w, nvfp4_w  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

VT, VA, VPROJ = "model.vision_tower.", "model.vision_adapter.", "model.vision_projection.weight"
IMAGE_START_END = True       # the server's form (glim-s0 server/media.py, vLLM _get_prompt_updates / transformers
                             # replace_image_token): <|image_start|> <|patch|> × n <|image_end|> (SG: the patches alone)
MAX_PATCHES = 16384          # SG MuseGlimmerVisionModel.forward: a ViT call at most, video split on group boundaries
C448 = torch.tensor(1.0 / 448.0, dtype=F32).item()
CHUNK = 8192
ATT_FLOATS = 1 << 27         # attention scores a step (fp32 elements, 512 MB)


# ---------------------------------------------------------------------------------------------------------- arithmetic
def bf(x):
    return x.to(BF)


def mx8(x):
    """MXFP8 activation (FlashInfer mxfp8_quantize as SG calls it; m5n_ref.py's verified rule) → q · 2^(e8 − 127), fp32"""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    p = y.abs().amax(-1, keepdim=True) * C448
    bits = p.view(torch.int32)
    ex, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((ex != 0) | (man > 0x400000))
    e8 = torch.clamp(ex + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(e8), (254 - e8) << 23).view(F32)
    q = (y * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * (e8 << 23).view(F32)).reshape(shp)


def mm32(x, w):
    """fp32 sums of exact products: x fp32/bf16 [T, K] · w bf16 [N, K]ᵀ → fp32 [T, N] (N in chunks)"""
    xf = x.float()
    ys = [xf @ w[i:i + CHUNK].float().t() for i in range(0, w.shape[0], CHUNK)]
    return torch.cat(ys, -1) if len(ys) > 1 else ys[0]


def lin_bf16(x, w):
    """unquantized bf16 linear (patch embed, adapter, projection): one bf16 rounding of the fp32 sums"""
    return bf(mm32(x, w))


def ln(x, w, b, eps):
    return bf(F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps))


def gelu(x):
    """ACT2FN['gelu'] (erf) on a bf16 tensor: fp32 inside, one rounding"""
    return bf(F.gelu(x.float()))


def rms(x, eps):
    xf = x.float()
    return bf(xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))


# ---------------------------------------------------------------------------------------------------------- geometry
def aspect_size(height, width, patch_size, max_tokens):
    """SG get_aspect_ratio_preserving_size (muse_glimmer_processing.py:38-73): (height, width) in pixels"""
    ih, iw = height / patch_size, width / patch_size
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    cands = list({(a, b) for a in (math.floor(ih), math.ceil(ih)) for b in (math.floor(iw), math.ceil(iw))})
    cands = [(a, b) for a, b in cands if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not cands:
        cands = [(max(1, round(ih)), max(1, round(iw)))]
    a, b = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return a * patch_size, b * patch_size


def pos_lookup(grids, side, ij):
    """SG muse_glimmer_bilinear_pos_embed_lookup (models/muse_glimmer.py:437-509) → (indices [4, P], weights [4, P])"""
    idx_parts, w_parts = [[] for _ in range(4)], [[] for _ in range(4)]
    for t, h, w in grids:
        if not ij:
            h, w = w, h
        hg = (torch.arange(h).float() + 0.5) * (side / h) - 0.5
        wg = (torch.arange(w).float() + 0.5) * (side / w) - 0.5
        hf, wf = torch.floor(hg).long(), torch.floor(wg).long()
        hc, wc = hf + 1, wf + 1
        hr, wr = hg - hf.float(), wg - wf.float()
        hfv, hcv = (hf >= 0) & (hf <= side - 1), (hc >= 0) & (hc <= side - 1)
        wfv, wcv = (wf >= 0) & (wf <= side - 1), (wc >= 0) & (wc <= side - 1)
        hf, hc, wf, wc = hf.clamp(0, side - 1), hc.clamp(0, side - 1), wf.clamp(0, side - 1), wc.clamp(0, side - 1)
        ci = [(hf[:, None] * side + wf[None, :]).flatten(), (hf[:, None] * side + wc[None, :]).flatten(),
              (hc[:, None] * side + wf[None, :]).flatten(), (hc[:, None] * side + wc[None, :]).flatten()]
        cw = [((1 - hr)[:, None] * (1 - wr)[None, :] * (hfv[:, None] & wfv[None, :])).flatten(),
              ((1 - hr)[:, None] * wr[None, :] * (hfv[:, None] & wcv[None, :])).flatten(),
              (hr[:, None] * (1 - wr)[None, :] * (hcv[:, None] & wfv[None, :])).flatten(),
              (hr[:, None] * wr[None, :] * (hcv[:, None] & wcv[None, :])).flatten()]
        for c in range(4):
            idx_parts[c].append(ci[c].repeat(t))
            w_parts[c].append(cw[c].repeat(t))
    return torch.stack([torch.cat(p) for p in idx_parts]), torch.stack([torch.cat(p) for p in w_parts])


def cu_frames(grids):
    """transformers get_vision_cu_seqlens: one segment of h·w per frame group → int32 [S + 1]"""
    s = [h * w for t, h, w in grids for _ in range(t)]
    return torch.tensor([0] + list(np.cumsum(s)), dtype=torch.int32)


def window_index(grids, win):
    """transformers get_vision_window_index (merge 1): win × win patch windows per frame group, row-major windows,
    row-major inside → (window_index long [P], cu_window_seqlens int32 [W + 1])"""
    out, cu, base = [], [0], 0
    for t, h, w in grids:
        index = torch.arange(t * h * w).reshape(t, h, w)
        ph, pw = win - h % win, win - w % win
        nh, nw = (h + ph) // win, (w + pw) // win
        ip = F.pad(index, (0, pw, 0, ph), "constant", -100)
        ip = ip.reshape(t, nh, win, nw, win).permute(0, 1, 3, 2, 4).reshape(t, nh * nw, win, win)
        seqlens = (ip != -100).sum([2, 3]).reshape(-1)
        ip = ip.reshape(-1)
        out.append(ip[ip != -100] + base)
        cu.extend((seqlens.cumsum(0) + cu[-1]).tolist())
        base += t * h * w
    cu = torch.unique_consecutive(torch.tensor(cu, dtype=torch.int32))
    return torch.cat(out), cu


def position_ids(grids):
    """transformers get_vision_position_ids (merge 1) → (h, w) per patch, row-major, repeated per group; SG flips to
    (w, h) and adds 1 (models/muse_glimmer.py:778-779)"""
    ids = []
    for t, h, w in grids:
        hp, wp = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        ids.append(torch.stack([hp.flatten(), wp.flatten()], -1).repeat(t, 1))
    return torch.cat(ids).flip(-1) + 1


def shuffle_perm(t, h, w, m):
    """SG pixel_shuffle's block_perm: each m×m block's patches made consecutive, per frame group"""
    p = torch.arange(h * w).view(h // m, m, w // m, m).permute(0, 2, 1, 3).reshape(-1)
    return (p.unsqueeze(0) + (torch.arange(t) * h * w).view(t, 1)).reshape(-1)


# ---------------------------------------------------------------------------------------------------------- reference
class VisionRef:
    def __init__(self, ck, dev=DEV, log=print, bias_once=False, fitq=None):
        t0 = time.time()
        self.ck, self.dev, self.log = ck, dev, log
        self.bias_once = bias_once  # (the FITQ form: the pack's BF16 tower, the engine's one-rounding bias)
        # fitq = (HxFile, FQ, a8): a pack whose tower linears are FITQ records — each through mg15_fitq_ref.FQ (the
        # engine's library arithmetic, A8 when a8: the prompt kind under fitq_act a8_prefill / a8), bf16 out, then the
        # bias in bf16 (the engine's tower.h bias_act)
        self.fitq = fitq
        cfg = ck.cfg
        vc = cfg["vision_config"]
        self.vc = vc
        self.H = vc["hidden_size"]
        self.nh = vc["num_attention_heads"]
        self.hd = vc.get("head_dim") or self.H // self.nh
        self.ps, self.pt, self.m = vc["patch_size"], vc["patch_temporal"], vc["merge_size"]
        self.side = vc["pos_emb_height"]
        assert vc["pos_emb_width"] == self.side, "square position grid assumed (SG: num_grid_per_side)"
        self.win = self.side                        # window = pos_emb_height · patch_size px = side patches
        self.ij = bool(vc.get("use_ij_pos_encoding", False))
        self.vcr = int(vc.get("video_compression_ratio", 1))
        self.pool = math.isqrt(self.vcr)
        assert self.pool * self.pool == self.vcr
        self.eps = vc.get("layer_norm_eps", 1e-5)
        self.types = vc.get("layer_types") or vc["attention_types"]
        rp = vc.get("rope_parameters") or {}
        self.theta = rp.get("rope_theta", vc.get("rope_theta", 10000.0))
        tc = cfg.get("text_config", cfg)
        self.rms_eps = tc.get("rms_norm_eps", 1e-5)
        self.image_id, self.video_id = cfg.get("image_token_id", 200092), cfg.get("video_token_id", 200091)
        L = vc["num_hidden_layers"]
        self.detail = {0, self.types.index("full_attention"), L - 1}
        ql = (cfg.get("quantization_config") or {}).get("quantized_layers") or {}
        pp = os.path.join(ck.d, "processor_config.json")
        pc = __import__("json").load(open(pp)) if os.path.exists(pp) else {}
        self.ipc, self.vpc = pc.get("image_processor", {}), pc.get("video_processor", {})

        g = lambda n: ck.get(n, dev=dev)  # noqa: E731

        def lin(p, bias=True):
            """a linear in stored form, its format from the tensors present (checked against quantized_layers)"""
            d = dict(b=g(p + ".bias") if bias else None)
            if fitq and fitq[0].tensors.get(p + ".weight", {}).get("kind") == "packed":
                d.update(kind="fq", f=fitq[1](fitq[0], p + ".weight"))
                return d
            if ck.has(p + ".weight_scale_inv"):
                d.update(kind="mx", w=g(p + ".weight"), s=g(p + ".weight_scale_inv"))
                algo = "MXFP8"
            elif ck.has(p + ".weight_scale_2"):
                g2 = torch.tensor(ck.scalar(p + ".weight_scale_2"), dtype=F32)
                d.update(kind="nv", w=g(p + ".weight"), s=g(p + ".weight_scale"), g=float(g2.to(BF).float()))
                algo = "W4A16_NVFP4"
            else:
                d.update(kind="bf", w=g(p + ".weight"))
                algo = None
            if ql and algo != (ql.get(p) or {}).get("quant_algo"):
                raise ValueError(f"{p}: tensors say {algo}, config says {ql.get(p)}")
            return d

        pe = VT + "patch_embedder."
        self.patch_w = g(pe + "patch_embedding.weight")
        if fitq and fitq[0].tensors.get(pe + "position_embedding_table.weight", {}).get("kind") == "packed":
            # (the table a FITQ record: its values as FITQ's reader gives them, then the tower's bf16)
            self.pos_tab = fitq[0].weight(pe + "position_embedding_table.weight").to(BF).to(dev)
        else:
            self.pos_tab = g(pe + "position_embedding_table.weight")
        self.ln_pre = (g(VT + "ln_pre.weight"), g(VT + "ln_pre.bias"))
        self.ln_post = (g(VT + "ln_post.weight"), g(VT + "ln_post.bias"))
        self.layers = []
        for i in range(L):
            p = f"{VT}layers.{i}."
            self.layers.append(dict(
                n1=(g(p + "norm1.weight"), g(p + "norm1.bias")), n2=(g(p + "norm2.weight"), g(p + "norm2.bias")),
                q=lin(p + "attn.q_proj"), k=lin(p + "attn.k_proj"), v=lin(p + "attn.v_proj"),
                proj=lin(p + "attn.proj"), fc1=lin(p + "mlp.fc1"), fc2=lin(p + "mlp.fc2")))
        if fitq and fitq[0].tensors.get(VA + "fc1.weight", {}).get("kind") == "packed":
            self.a1, self.a2, self.vp = (fitq[1](fitq[0], n + ".weight") for n in (VA + "fc1", VA + "fc2",
                                                                                   VPROJ[:-len(".weight")]))
        else:
            self.a1, self.a2 = g(VA + "fc1.weight"), g(VA + "fc2.weight")
            self.vp = g(VPROJ)
        # double (Meta muse-inference make_2d_rope: inverse frequencies, angles, cos / sin in double → fp32)
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.hd // 2, 2, dtype=torch.float64) / (self.hd // 2)))
        log(f"[vision] {L} blocks, hidden {self.H}, heads {self.nh}×{self.hd}, ij {self.ij}, vcr {self.vcr}; "
            f"{ck.bytes / 2**20:.0f} MiB read in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------------------------------------ processor
    def image(self, img):
        """img uint8 [H, W, 3] RGB → SG image processor output"""
        assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3, (img.dtype, img.shape)
        ps = self.ipc.get("patch_size", self.ps)
        ms = self.ipc.get("merge_size", self.m)
        tp = self.ipc.get("temporal_patch_size", self.pt)
        maxt = self.ipc.get("max_image_tokens", 4096)
        H, W = img.shape[:2]
        rh, rw = aspect_size(H, W, ps * ms, maxt)
        if (rh, rw) != (H, W):   # PIL LANCZOS, uint8 → uint8 (muse-inference resize_rgb_lanczos; media.py's)
            img = np.array(Image.fromarray(img).resize((rw, rh), Image.Resampling.LANCZOS))
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous().unsqueeze(0)  # uint8 [1,3,h,w]
        mean = torch.tensor(self.ipc.get("image_mean", [0.5] * 3)) * (1.0 / self.ipc.get("rescale_factor", 1 / 255))
        std = torch.tensor(self.ipc.get("image_std", [0.5] * 3)) * (1.0 / self.ipc.get("rescale_factor", 1 / 255))
        x = x.to(F32).sub_(mean.view(-1, 1, 1)).div_(std.view(-1, 1, 1))          # [1, 3, rh, rw] fp32
        x = x.unsqueeze(1)
        x = torch.cat([x, x[:, -1:].repeat(1, tp - 1, 1, 1, 1)], 1)               # [1, tp, 3, rh, rw]
        gh, gw = rh // ps, rw // ps
        x = x.view(1, 1, tp, 3, gh, ps, gw, ps).permute(0, 1, 4, 6, 2, 3, 5, 7)
        pix = x.reshape(gh * gw, tp * 3 * ps * ps)
        n = gh * gw // (ms * ms)
        tok = "<|patch|>" * n
        text = f"<|image_start|>{tok}<|image_end|>" if IMAGE_START_END else tok
        return {"kind": "image", "pixel_values": pix, "grid_thw": [1, gh, gw], "n_tokens": n, "text": text}

    def video(self, frames, fps):
        """frames uint8 [N, H, W, 3] decoded at the source rate fps → SG video processor output (decoder path)"""
        assert frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[3] == 3, (frames.dtype, frames.shape)
        vp = self.vpc
        ps, ms, pt = vp.get("patch_size", self.ps), vp.get("merge_size", self.m), vp.get("temporal_patch_size", self.pt)
        vcr = int(vp.get("video_compression_ratio", self.vcr))
        pool = math.isqrt(vcr)
        maxt = int(vp.get("max_video_frame_tokens", 144))
        sfps, maxf = float(vp.get("fps", 2.0)), int(vp.get("num_frames", 96))
        total = frames.shape[0]
        src = float(fps) if fps and fps > 0 else 24.0
        n = int(total * sfps / src)
        n = min(max(pt, n), maxf, total)
        n = max(pt, (n // pt) * pt)
        idx = torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()
        ts = [float(i) / src for i in idx]
        H, W = frames.shape[1:3]
        rh, rw = aspect_size(H, W, ps * ms * pool, maxt)
        pil = [Image.fromarray(frames[i]).convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS) for i in idx]
        if len(pil) % pt:
            pad = pt - len(pil) % pt
            pil += [pil[-1]] * pad
            ts += [ts[-1]] * pad
        t = torch.from_numpy(np.stack([np.asarray(f, dtype=np.uint8) for f in pil])).permute(0, 3, 1, 2).to(F32)
        rf = float(vp.get("rescale_factor", 1 / 255))
        t = t / 255.0 if math.isclose(rf, 1.0 / 255.0, rel_tol=1e-7) else t * rf
        mean = torch.tensor(vp.get("image_mean", [0.5] * 3), dtype=F32).view(1, 3, 1, 1)
        std = torch.tensor(vp.get("image_std", [0.5] * 3), dtype=F32).view(1, 3, 1, 1)
        t = ((t - mean) / std).to(BF)
        gt, gh, gw = t.shape[0] // pt, rh // ps, rw // ps
        pix = t.view(gt, pt, 3, gh, ps, gw, ps).permute(0, 3, 5, 1, 2, 4, 6).contiguous().reshape(gt * gh * gw, -1)
        tpg = gh * gw // (ms * ms * vcr)
        gts = [ts[g * pt] for g in range(gt)]
        text = "<|vid_start|>"
        for g in range(gt):
            text += f"Time: {gts[g]:.1f}s" + "<|video|>" * tpg
            text += "<|vid_frame_separator|>" if g < gt - 1 else "<|vid_end|>"
        return {"kind": "video", "pixel_values": pix, "grid_thw": [gt, gh, gw], "n_tokens": gt * tpg, "text": text,
                "timestamps": gts, "n_groups": gt, "tokens_per_group": tpg}

    # ------------------------------------------------------------------------------------------------ linears
    def lin(self, x, L):
        """→ (bf16 out, the MXFP8 activation values when the layer is MXFP8)"""
        if L["kind"] == "mx":
            xq = mx8(x)
            y = bf(mm32(xq, mxfp8_w(L["w"], L["s"])))      # FlashInfer mm_mxfp8 → bf16
            return bf(y.float() + L["b"].float()), xq        # SG fp8_utils.py: `output += bias`
        if L["kind"] == "nv":
            return self.lin_w4a16(x, L), None
        if L["kind"] == "fq":  # (a FITQ tower linear: the library's arithmetic, bf16 out, then the bias in bf16)
            y = bf(L["f"].mm(x, self.fitq[2]))
            return (bf(y.float() + L["b"].float()) if L["b"] is not None else y), None
        if self.bias_once and L["b"] is not None:  # (the FITQ form's BF16 tower: the bias in the sum, one rounding)
            return bf(mm32(x, L["w"]) + L["b"].float()), None
        y = lin_bf16(x, L["w"])
        return (bf(y.float() + L["b"].float()) if L["b"] is not None else y), None

    def dense(self, x, w):
        """the adapter's / the projection's linear (no bias): bf16 as stored, or a FITQ record (bf16 out)"""
        return lin_bf16(x, w) if torch.is_tensor(w) else bf(w.mm(x, self.fitq[2]))

    @staticmethod
    def lin_w4a16(x, L):
        """SG W4A16_NVFP4 = Marlin (modelopt_quant.py:2504-2517 → marlin_utils_fp4.py apply_fp4_marlin_linear):
        weight_scale_2 cast to bf16 (marlin_utils_fp4.py:205), the epilogue res = bf16(Σ) then __hmul2(res, global)
        (marlin_template.h:1373-1385: a bf16 product), then output.add_(bias) in bf16 (marlin_utils_fp4.py:135-138).
        The power-of-two shifts of Marlin's fp4 / scale dequant cancel (not modelled: subnormal edges)."""
        y = bf(mm32(x, nvfp4_w(L["w"], L["s"])))
        y = bf(y.float() * L["g"])
        return bf(y.float() + L["b"].float())

    # ------------------------------------------------------------------------------------------------ tower
    def rope(self, x, cos, sin):
        """NeoX rotate_half over the 96-wide head in fp32, one bf16 rounding (SG attention/vision.py _rotate_in_float)"""
        n = x.shape[0]
        xf = x.float().view(n, self.nh, self.hd)
        a, b = xf.chunk(2, dim=-1)
        r = xf * cos.unsqueeze(1) + torch.cat((-b, a), -1) * sin.unsqueeze(1)
        return bf(r.reshape(n, -1))

    def attention(self, q, k, v, cu):
        """per segment of cu: softmax(q kᵀ · hd^-½) v, fp32 throughout, one bf16 rounding → [P, H]"""
        out = torch.empty_like(q)
        sc = self.hd ** -0.5
        for s0, s1 in zip(cu[:-1].tolist(), cu[1:].tolist()):
            n = s1 - s0
            qs, ks, vs = (z[s0:s1].float().view(n, self.nh, self.hd).transpose(0, 1) for z in (q, k, v))
            step = max(1, ATT_FLOATS // (self.nh * n))
            for a in range(0, n, step):
                S = (qs[:, a:a + step] @ ks.transpose(1, 2)) * sc
                o = torch.softmax(S, -1) @ vs
                out[s0 + a:s0 + a + o.shape[1]] = bf(o.transpose(0, 1).reshape(o.shape[1], -1))
        return out

    def block(self, i, h, cu, cos, sin, T, pre):
        Ly = self.layers[i]
        det = i in self.detail
        n1 = ln(h, *Ly["n1"], self.eps)
        q, xq = self.lin(n1, Ly["q"])
        k, _ = self.lin(n1, Ly["k"])
        v, _ = self.lin(n1, Ly["v"])
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        a = self.attention(q, k, v, cu)
        p, _ = self.lin(a, Ly["proj"])
        mid = bf(h.float() + p.float())
        n2 = ln(mid, *Ly["n2"], self.eps)
        f1, _ = self.lin(n2, Ly["fc1"])
        ac = gelu(f1)
        f2, _ = self.lin(ac, Ly["fc2"])
        out = bf(mid.float() + f2.float())
        if det:
            for key, val in (("ln1", n1), ("qkv_in_q", xq), ("q", q), ("k", k), ("v", v), ("attn", a), ("proj", p),
                             ("mid", mid), ("ln2", n2), ("fc1", f1), ("act", ac), ("fc2", f2)):
                if val is not None:  # (qkv_in_q: an MXFP8 tower's activation only)
                    T(f"{pre}b{i}.{key}", val)
        T(f"{pre}b{i}.out", out)
        return out

    def tower_chunk(self, pix, grid, pool, T, ci):
        """one ViT call (SG _forward_chunk) of the groups in `grid` → pixel-shuffled rows bf16 [n, 4·H]"""
        t, gh, gw = grid
        grids = [grid]
        sfx = "" if ci is None else f".c{ci}"
        x = pix.to(self.dev, BF)
        T("pix", x)
        T("grid", torch.tensor([grid], dtype=torch.int32))
        e = lin_bf16(x, self.patch_w)
        T("patch", e)
        ind, wt = pos_lookup(grids, self.side, self.ij)
        pe = (self.pos_tab[ind.to(self.dev)].float() * wt.to(self.dev, F32)[:, :, None]).sum(0)
        h = bf(e.float() + bf(pe).float())
        T("pos", h)
        h = ln(h, *self.ln_pre, self.eps)
        T("ln_pre", h)
        cu_full = cu_frames(grids)
        widx, cu_win = window_index(grids, self.win)
        T("win_idx" + sfx, widx.to(torch.int32))
        T("cu_seqlens" + sfx, cu_full)
        T("cu_win" + sfx, cu_win)
        pid = position_ids(grids)[widx].to(self.dev)
        fr = pid.cpu().double()[:, :, None] * self.inv_freq[None, None, :]
        fr = torch.cat([fr[:, 0], fr[:, 1]], -1)                  # (w + 1) ‖ (h + 1) frequencies, [P, hd/2]
        cos, sin = fr.cos().float().to(self.dev), fr.sin().float().to(self.dev)  # MI: fp32 tables (SG: bf16)
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        widx_d = widx.to(self.dev)
        h = h[widx_d]
        cus = {"full_attention": cu_full, "window_attention": cu_win}
        for i in range(len(self.layers)):
            h = self.block(i, h, cus[self.types[i]], cos, sin, T, "")
        h = h[torch.argsort(widx_d)]
        h = ln(h, *self.ln_post, self.eps)
        T("ln_post", h)
        if pool > 1:
            assert gh % (pool * self.m) == 0 and gw % (pool * self.m) == 0, (gh, gw)
            h = bf(h.view(t, gh // pool, pool, gw // pool, pool, -1).float().mean(dim=(2, 4))).reshape(-1, self.H)
            gh, gw = gh // pool, gw // pool
            T("pool", h)
        m = self.m
        h = h[shuffle_perm(t, gh, gw, m).to(self.dev)].view(-1, m * m, self.H).permute(0, 2, 1).reshape(-1, self.H * m * m)
        return h

    def embed(self, item, D, tag):
        """→ [n_tokens, hidden] bf16 rows for the <|patch|> / <|video|> positions, in order; taps into D"""
        t0 = time.time()
        acc = {}

        def T(key, val):
            v = val.detach().cpu()
            acc.setdefault(key, []).append(v)

        pool = self.pool if item["kind"] == "video" else 1
        t, gh, gw = item["grid_thw"]
        pix = item["pixel_values"]
        assert pix.shape[0] == t * gh * gw, (pix.shape, item["grid_thw"])
        per = gh * gw
        gpc = t if t * per <= MAX_PATCHES else max(1, MAX_PATCHES // per)
        parts, off, ci = [], 0, 0
        multi = gpc < t
        while off < t:
            g = min(gpc, t - off)
            parts.append(self.tower_chunk(pix[off * per:(off + g) * per], (g, gh, gw), pool, T, ci if multi else None))
            off += g
            ci += 1
        x = torch.cat(parts) if len(parts) > 1 else parts[0]
        T("shuffle", x)
        a1 = gelu(self.dense(x, self.a1))
        T("adapter1", a1)
        a2 = gelu(self.dense(a1, self.a2))
        T("adapter2", a2)
        pr = self.dense(a2, self.vp)
        T("proj", pr)
        out = rms(pr, self.rms_eps)
        T("out", out)
        assert out.shape[0] == item["n_tokens"], (out.shape, item["n_tokens"])
        for key, vals in acc.items():
            if key == "grid":
                D[f"{tag}.grid"] = torch.tensor([item["grid_thw"]], dtype=torch.int32)
            else:
                D[f"{tag}.{key}"] = torch.cat(vals) if len(vals) > 1 else vals[0]
        self.log(f"[vision] {tag}: {item['kind']} grid {item['grid_thw']} → {out.shape[0]} rows in "
                 f"{time.time() - t0:.1f}s")
        return out


# ---------------------------------------------------------------------------------------------------------- test media
def synth_image():
    """deterministic 640×480 RGB: gradient background, a red disc, a blue bar, a green triangle, the word GLIMMER"""
    W, H = 640, 480
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.stack([40 + xx * 150 // W, 60 + yy * 120 // H, np.full_like(xx, 170)], -1).astype(np.uint8)
    disc = (xx - 180) ** 2 + (yy - 170) ** 2 <= 90 ** 2
    a[disc] = (220, 40, 40)
    a[300:360, 60:560] = (30, 70, 200)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    d.polygon([(420, 60), (560, 250), (300, 250)], fill=(40, 190, 60))
    word = Image.new("L", (60, 12), 0)
    ImageDraw.Draw(word).text((2, 0), "GLIMMER", fill=255, font=ImageFont.load_default_imagefont())
    word = word.resize((360, 72), Image.Resampling.NEAREST)
    img.paste((255, 255, 255), (150, 390), word)
    return np.asarray(img, dtype=np.uint8).copy()


def synth_video():
    """deterministic clip: 3 s at 24 fps, 320×240, an orange square crossing a gradient with a static blue disc"""
    N, W, H, fps = 72, 320, 240, 24.0
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.stack([20 + yy * 100 // H, 80 + xx * 100 // W, np.full_like(xx, 120)], -1).astype(np.uint8)
    bg[(xx - 250) ** 2 + (yy - 60) ** 2 <= 30 ** 2] = (40, 60, 220)
    out = np.empty((N, H, W, 3), np.uint8)
    for i in range(N):
        f = bg.copy()
        x0 = 10 + i * (W - 80) // (N - 1)
        f[140:200, x0:x0 + 60] = (240, 140, 20)
        out[i] = f
    return out, fps


# ---------------------------------------------------------------------------------------------------------- CLI
def main():
    import argparse

    from mg15_quant import Ckpt
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    vr = VisionRef(Ckpt(a.model), DEV)
    D = {}
    for tag, item in (("img", vr.image(synth_image())), ("vid", vr.video(*synth_video()))):
        vr.embed(item, D, tag)
    for k, v in D.items():
        print(k, tuple(v.shape), str(v.dtype).replace("torch.", ""))


if __name__ == "__main__":
    main()
