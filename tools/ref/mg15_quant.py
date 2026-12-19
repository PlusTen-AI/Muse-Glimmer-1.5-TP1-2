"""mg15_quant.py — checkpoint access and the official quantized arithmetic shared by the Muse Glimmer 1.5 references
(tools/ref/mg15_ref.py: the text model and the DFlash-2 drafter; tools/ref/mg15_vision_ref.py: the vision tower). Torch
only (the image has no transformers). docs/model.md "Precision" is the table these follow.

Forms (each the official serving package's arithmetic — modelopt MIXED_PRECISION as SGLang PR #59492 @871b8b40 loads it,
SG = python/sglang/srt/; the verified Python forms of GLM-5.3-Flash's tools/ref/glm53f_load.py, which the common
library's NVFP4 W4A4 quantizer matches, kernels/expert/fmt_nvfp4_a4.cuh):
  · NVFP4 weights: codes U8 [N, K/2] (element 2j the low nibble of byte j; e2m1 = sign bit 3, magnitude 0 … 7 of
    {0, .5, 1, 1.5, 2, 3, 4, 6}), e4m3 block scales [N, K/16], F32 global weight_scale_2 g: w = e2m1 · e4m3 · g.
    nvfp4_w() returns e2m1 · e4m3 exactly in bf16 (≤ 5 significant bits); g goes into the linear's epilogue.
  · W4A16 (label W4A16_NVFP4: attention q/k/v/gate/o, lm_head, the drafter, vision fc1): y = bf16(g · Σ x·(e2m1·e4m3)),
    bf16 activations, fp32 sums of exact products (lin_a16)
  · W4A4 (label NVFP4: the FFN gate/up/down, static input_scale): x → NVFP4 with G = fp32(1 / input_scale) (SG
    modelopt_quant.py:2147-2152: input_scale_inv; gate‖up share max(input_scale) and max(weight_scale_2)),
    per row and 16-k block s = e4m3_rn(min(G · (amax · fp32(1/6)), 448)), os = s ≠ 0 ? 1 / (s · (1 / G)) : 0,
    q = e2m1_rn(clamp(x · os, ±6)) (nvfp4_act); y = bf16(α · Σ (q·s)·(e2m1·e4m3)), α = input_scale · weight_scale_2
    (SG :2147-2149 alpha; lin_a4)
  · NVFP4 embedding (W4A16_NVFP4 gather, SG modelopt_quant.py:831-855): row = bf16(e2m1 · fp32(e4m3 · g))
  · MXFP8 weights (vision): e4m3 [N, K] · 2^(e8m0 − 127) per 32 along K (exact in bf16); activations: mxfp8_act
Ckpt reads with pread into fresh memory and drops the file pages after (Mistral 5 Nano's m5n_ref.py form: on GB10 the
GPU takes system memory and cached shard pages starve it). MG15_REF_DEV=cpu runs everything on the CPU (Mac smoke)."""
import json
import os
import threading

import torch

F32, BF = torch.float32, torch.bfloat16
DEV = os.environ.get("MG15_REF_DEV", "cuda")
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
INV6 = torch.tensor(1.0 / 6.0, dtype=F32).item()   # fp32(1/6), FLOAT4_E2M1_MAX_RECIPROCAL as the kernels hold it


# ---------------------------------------------------------------------------------------------------------- checkpoint
class Ckpt:
    """One checkpoint folder: tensors by name (model.safetensors.index.json, else every *.safetensors of the folder),
    read with pread into fresh memory, the file pages dropped right after. Thread-safe."""
    DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn,
          "I32": torch.int32, "I64": torch.int64}

    def __init__(self, d):
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        self.hdr, self.lock, self.bytes = {}, threading.Lock(), 0
        if os.path.exists(idx):
            self.map = json.load(open(idx))["weight_map"]
        else:
            self.map = {}
            for f in sorted(x for x in os.listdir(d) if x.endswith(".safetensors")):
                for k in self._h(f)[1]:
                    if k != "__metadata__":
                        self.map[k] = f
        self.cfg = json.load(open(os.path.join(d, "config.json")))

    def _h(self, f):
        with self.lock:
            if f not in self.hdr:
                fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
                n = int.from_bytes(os.pread(fd, 8, 0), "little")
                self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n)
            return self.hdr[f]

    def has(self, name):
        return name in self.map

    def names(self):
        return list(self.map)

    def shape(self, name):
        return self._h(self.map[name])[1][name]["shape"]

    def raw(self, name):
        """→ CPU tensor of the stored dtype and shape"""
        fd, h, base = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        buf = bytearray(max(b - a, 1))
        mv, done = memoryview(buf), 0
        while done < b - a:
            k = os.preadv(fd, [mv[done:b - a]], base + a + done)
            if k <= 0:
                raise IOError(name)
            done += k
        if hasattr(os, "posix_fadvise") and b > a:  # (Linux; not on a Mac)
            os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        with self.lock:
            self.bytes += b - a
        return torch.frombuffer(buf, dtype=self.DT[m["dtype"]], count=(b - a) // self.DT[m["dtype"]].itemsize
                                ).reshape(m["shape"])

    def get(self, name, dtype=None, dev=None):
        t = self.raw(name).to(dev or DEV)
        return t if dtype is None else t.to(dtype)

    def scalar(self, name):
        """an F32 scalar (shape [] or [1]) as a Python float (exact)"""
        t = self.raw(name)
        assert t.numel() == 1 and t.dtype == F32, (name, t.shape, t.dtype)
        return float(t.reshape(()).item())


# ---------------------------------------------------------------------------------------------------------- NVFP4
def e2m1_rn(v):
    """round to the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even (cvt.rn.satfinite thresholds)"""
    a = v.abs()
    r = torch.where(a <= 0.25, 0.0, torch.where(a < 0.75, 0.5, torch.where(a <= 1.25, 1.0, torch.where(
        a < 1.75, 1.5, torch.where(a <= 2.5, 2.0, torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)))))))
    return torch.copysign(r, v)                       # (the sign kept on a zero: cvt keeps it)


def e2m1_codes(q):
    """e2m1 values (exact grid points) [T, K] → packed codes u8 [T, K/2] (element 2j the low nibble)"""
    a = q.abs()
    m = torch.zeros(q.shape, dtype=torch.uint8, device=q.device)
    for i, v in enumerate((0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)):
        m = torch.where(a == v, i + 1, m).to(torch.uint8)
    m = m | (torch.signbit(q).to(torch.uint8) << 3)   # sign bit as cvt.rn.satfinite.e2m1 keeps it: a negative x
    #                                                    that rounds to 0 is −0 (code 8), the official kernels' bytes
    return (m[:, 0::2] | (m[:, 1::2] << 4)).contiguous()


def nvfp4_act(x, G):
    """NVFP4 activation with global scale G (fp32 0-d tensor or float, = fp32(1 / input_scale)):
    s = e4m3_rn(min(G · (amax · fp32(1/6)), 448)), os = s ≠ 0 ? 1 / (s · (1 / G)) : 0, q = e2m1_rn(clamp(x · os, ±6)).
    → (v [T, K] fp32 = q · s (exact; the true value is q · s / G — 1/G goes into α), codes u8 [T, K/2], scale bytes u8
    [T, K/16] (e4m3 bit patterns))"""
    t, k = x.shape
    G = torch.as_tensor(G, dtype=F32, device=x.device)
    xb = x.float().view(t, k // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    s8 = (G * (amax * INV6)).clamp(max=448.0).to(torch.float8_e4m3fn)
    s = s8.float()
    os_ = torch.where(s != 0, 1.0 / (s * (1.0 / G)), torch.zeros_like(s))
    q = e2m1_rn((xb * os_).clamp(-6.0, 6.0))
    return (q * s).view(t, k), e2m1_codes(q.view(t, k)), s8.view(torch.uint8).view(t, k // 16)


def fp4_values(codes, n, k):
    lut = torch.tensor(E2M1, dtype=F32, device=codes.device)
    return torch.stack((lut[(codes & 0x0F).long()], lut[(codes >> 4).long()]), dim=-1).reshape(n, k)


def nvfp4_w(codes, scales):
    """codes u8 [N, K/2] × e4m3 [N, K/16] (float8_e4m3fn or its u8 bytes) → bf16 [N, K] = e2m1 · e4m3, exact"""
    n, k2 = codes.shape
    k = 2 * k2
    s = (scales.view(torch.float8_e4m3fn) if scales.dtype == torch.uint8 else scales).float()
    w = (fp4_values(codes, n, k).view(n, k // 16, 16) * s.view(n, k // 16, 1)).view(n, k)
    out = w.to(BF)
    assert torch.equal(out.float(), w), "NVFP4 block value not exact in bf16"
    return out


def nvfp4_embed_rows(codes_rows, scale_rows, g):
    """the official NVFP4 embedding gather (SG modelopt_quant.py:831-855) of the given rows: bf16(e2m1 · fp32(e4m3 · g))"""
    n, k2 = codes_rows.shape
    k = 2 * k2
    s = (scale_rows.view(torch.float8_e4m3fn) if scale_rows.dtype == torch.uint8 else scale_rows).float()
    eff = s * torch.tensor(g, dtype=F32, device=s.device)
    return (fp4_values(codes_rows, n, k).view(n, k // 16, 16) * eff.unsqueeze(-1)).view(n, k).to(BF)


CHUNK = 8192  # output rows a matmul at a time (fp32 copies of the weights stay ≤ 8192 × K × 4 B)


def lin_a16(x, wcs, g, out=BF):
    """W4A16 NVFP4 (and plain bf16 with g = 1): y = g · Σ x·w in fp32 (exact products), rounded once to `out`"""
    xf = x.float()
    g = torch.tensor(g, dtype=F32, device=x.device)
    ys = [(xf @ wcs[i:i + CHUNK].float().t()) * g for i in range(0, wcs.shape[0], CHUNK)]
    y = torch.cat(ys, -1) if len(ys) > 1 else ys[0]
    return y if out == F32 else y.to(out)


def lin_a4(v, wcs, alpha):
    """W4A4 NVFP4: v = nvfp4_act(x, G)[0] (q · s), wcs = nvfp4_w(...); y = bf16(α · Σ v·w), fp32 sums"""
    al = torch.tensor(alpha, dtype=F32, device=v.device)
    ys = [(v @ wcs[i:i + CHUNK].float().t()) * al for i in range(0, wcs.shape[0], CHUNK)]
    return (torch.cat(ys, -1) if len(ys) > 1 else ys[0]).to(BF)


# ---------------------------------------------------------------------------------------------------------- MXFP8
def mxfp8_w(w8, s_u8):
    """e4m3 [N, K] · 2^(e8m0 − 127) per 32 along K → bf16 (exact)"""
    n, k = w8.shape
    w = w8.view(torch.float8_e4m3fn).float().view(n, k // 32, 32) * torch.exp2(s_u8.float() - 127.0).view(n, k // 32, 1)
    out = w.view(n, k).to(BF)
    assert torch.equal(out.float(), w.view(n, k)), "MXFP8 value not exact in bf16"
    return out


def mxfp8_act(x):
    """MXFP8 activation per 1×32 along K (upstream vLLM mxfp8_utils.py:61-72, GLM-5.3-Flash's verified form):
    e = clamp(ceil(log2(max(amax, tiny) / 448)) + 127, 0, 254), q = e4m3_rn(x / 2^(e − 127)) → q · 2^(e − 127) (exact
    fp32). (The vision reference confirms or replaces this rule from the official SGLang path.)"""
    t, k = x.shape
    xb = x.float().view(t, k // 32, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=torch.finfo(F32).tiny)
    e = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    sc = torch.exp2(e - 127.0)
    q = (xb / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * sc).view(t, k)
