"""mg15_quant.py — checkpoint access and the quantized arithmetic shared by the Muse Glimmer 1.5 references
(tools/ref/mg15_ref.py: the text model and the DFlash-2 drafter; tools/ref/mg15_vision_ref.py: the vision tower). Torch
only (the image has no transformers). docs/model.md "Precision" is the table these follow.

The text model's forms are Meta muse-inference's SM120 NVFP4 path (boss 12-21 night; muse-inference @57869f06 — MU = its
ExecuTorch example examples/models/muse-glimmer @3c0b0e2a, CB = executorch backends/cuda @3c0b0e2a), written from its
kernels and torch references (CB nvfp4_tensor.py, triton/kernels/nvfp4_quantized_gemm.py, nvfp4_gated_gemm.py,
nvfp4_mxfp8.py, nvfp4_kv.py):
  · global scales (muse_scale; MU loaders/convert_hf_checkpoint.py:433-485): a group = the linears sharing one
    weight_scale_2 ws2; amax = bf16(fl(ws2 · 2688)) (ws2 within 8 fp32 ulps of fl(amax / 2688), else an error), gs =
    fl(fl(1 / amax) · 2688), pts = fl(amax / 2688). The DFlash-2 drafter keeps pts = ws2 and no gs.
  · W4A16 16-bit decode (nvfp4_w16; CB nvfp4_quantized_gemm.py:334-385, CudaNVFP4Tensor.dequantize): c = fl(e4m3 / gs)
    (the target) | fl(e4m3 · ws2) (the drafter), w = bf16(fl(e2m1 · c)); bf16 activations, fp32 sums, NOT scaled after
  · MXFP8 (mx8_act / mx8_w; CB triton/kernels/nvfp4_mxfp8.py, nvfp4_tensor.py:181-224): activations per row and 32-k
    group e = ceil_log2(fl(amax / 448)) in [−126, 127] (0 / subnormal → −126), q = e4m3_rn(fl(fl(x · 2^(1−e)) · 0.5));
    weights per 32-k group (two 16-blocks) c_b = fl(e4m3_b / gs), e = ceil_log2(fl(fl(max|c| · 6) / 448)), v =
    bf16(fl(e2m1 · c_b)), w8 = e4m3_rn(fl(fl(v · 2^(1−e)) · 0.5)); y = bf16(Σ q·2^e_x · w8·2^e_w) (fp32), no scaling
  · W4A4 activation (nvfp4_act; CB nvfp4_quantized_gemm.py:197-232, 411-466): gs_a = fl(1 / input_scale); per 16-block
    bs = e4m3_rn(min(fl(fl(amax · fp32(1/6)) · gs_a), 448)), os = bs ≠ 0 ? fl(gs_a / bs) : 0, code = e2m1_rn(fl(x · os))
    (+0 where bs = 0); the GEMM out = fl(Σ (code·bs)·(e2m1·e4m3) · α), α = fl(fl(1 / gs_a) · pts) (:765-777)
  · NVFP4 KV (nvfp4_kv; CB triton/kernels/nvfp4_kv.py:1-60, 320-345): per head row and 16-block s = e4m3_rn(min(max(
    fl(bmax · fp32(1/6)), 0), 448)) (unit global scale), r = s > 0 ? fl(1 / s) : 0, code = e2m1_rn(fl(x · r)) (+0 where
    s = 0); read back e2m1 · s exactly in bf16
  · NVFP4 embedding (nvfp4_embed_rows; CB nvfp4_quantized_gemm.py:1509-1538 with DIV_PTS): bf16(fl(e2m1 · fl(e4m3 / gs)))
The vision tower keeps the checkpoint's forms (an exception: muse's CUDA build reads its own mmproj GGUF there):
  · NVFP4 weights for vision fc1: nvfp4_w() returns e2m1 · e4m3 exactly in bf16 (≤ 5 significant bits); g in the epilogue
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


def nvfp4_act(x, isc):
    """muse's NVFP4 activation with the static input_scale isc (CB nvfp4_quantized_gemm.py:438-441 gs = div_rn(1, isc),
    :222-232 _block_scale_values, nvfp4_tensor.py:153-178 the torch twin): per row and 16-k block
    bs = e4m3_rn(min(fl(fl(amax · fp32(1/6)) · gs), 448)), os = bs ≠ 0 ? fl(gs / bs) : 0, code = e2m1_rn(fl(x · os)),
    +0 codes where bs = 0. → (v [T, K] fp32 = code · bs (exact; the true value is v / gs — 1 / gs goes into α), codes u8
    [T, K/2], scale bytes u8 [T, K/16] (e4m3 bit patterns), gs (0-d fp32))"""
    t, k = x.shape
    gs = torch.ones((), dtype=F32, device=x.device) / torch.as_tensor(isc, dtype=F32, device=x.device)
    xb = x.float().view(t, k // 16, 16)
    amax = torch.where(xb.isnan(), 0.0, xb).abs().amax(-1, keepdim=True)
    s8 = ((amax * INV6) * gs).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    s = s8.float()
    nz = s != 0
    os_ = torch.where(nz, gs / torch.where(nz, s, torch.ones_like(s)), torch.zeros_like(s))
    q = e2m1_rn((xb * os_).clamp(-6.0, 6.0))
    q = torch.where(nz, q, torch.zeros_like(q))       # (+0, not −0: the kernels' masked zero)
    return (q * s).view(t, k), e2m1_codes(q.view(t, k)), s8.view(torch.uint8).view(t, k // 16), gs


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


def nvfp4_embed_rows(codes_rows, scale_rows, gs):
    """muse's NVFP4 embedding gather (CB nvfp4_quantized_gemm.py:1509-1538 _embedding with DIV_PTS) of the given rows:
    bf16(fl(e2m1 · fl(e4m3 / gs))) — gs the embedding's global scale (muse_scale)"""
    n, k2 = codes_rows.shape
    k = 2 * k2
    s = (scale_rows.view(torch.float8_e4m3fn) if scale_rows.dtype == torch.uint8 else scale_rows).float()
    c = s / torch.tensor(gs, dtype=F32, device=s.device)
    return (fp4_values(codes_rows, n, k).view(n, k // 16, 16) * c.unsqueeze(-1)).view(n, k).to(BF)


NUM = 2688.0  # NVFP4_GLOBAL_SCALE_NUMERATOR (6 · 448)


def muse_scale(ws2):
    """muse's global scales of an NVFP4 group from its weight_scale_2 (MU loaders/convert_hf_checkpoint.py:433-452
    _nvfp4_amax, :323-327 nvfp4_global_scale, :474-483 — the same torch ops on the CPU) → (gs, pts, ulps): gs / pts as
    Python floats (exact fp32 values), ulps = fl(amax / 2688) − ws2 in fp32 ulps (|ulps| > 8: ValueError)"""
    w = torch.tensor(ws2, dtype=F32)
    amax = (w.reshape(()) * NUM).bfloat16()
    if amax.float() < 1e-12:
        raise ValueError(f"weight_scale_2 {ws2!r} is below 1e-12 / 2688")
    restored = amax.float() / NUM
    ulps = int(restored.view(torch.int32).long() - w.reshape(()).view(torch.int32).long())
    if abs(ulps) > 8:
        raise ValueError(f"weight_scale_2 {ws2!r} is not a BF16 amax / 2688 ({ulps} ulps)")
    gs = torch.reciprocal(amax.float().clamp(min=1e-12)) * NUM
    pts = amax.float() / NUM
    return float(gs.item()), float(pts.item()), ulps


def nvfp4_w16(codes, scales, scale, div):
    """muse's 16-bit NVFP4 weight decode (CB nvfp4_quantized_gemm.py:334-385 _block_factor / _decode_pair,
    nvfp4_tensor.py:431-445 dequantize): c = fl(e4m3 / scale) (div: the target's global scale gs) or fl(e4m3 · scale)
    (the drafter's weight_scale_2), w = bf16(fl(e2m1 · c)) → bf16 [N, K]"""
    n, k2 = codes.shape
    k = 2 * k2
    s = (scales.view(torch.float8_e4m3fn) if scales.dtype == torch.uint8 else scales).float()
    sc = torch.tensor(scale, dtype=F32, device=s.device)
    c = s / sc if div else s * sc
    return (fp4_values(codes, n, k).view(n, k // 16, 16) * c.view(n, k // 16, 1)).view(n, k).to(BF)


def ceil_log2(r):
    """CB nvfp4_mxfp8.py:79-87 _ceil_log2: ceil(log2(r)) of fp32 r ≥ 0 from its bits, clamped to [−126, 127] (r zero or
    subnormal → −126) → int32"""
    b = r.contiguous().view(torch.int32)
    ex = (b >> 23) & 255
    e = ex - 127 + ((b & 0x7FFFFF) != 0).to(torch.int32)
    e = torch.where(ex == 0, torch.full_like(e, -126), e)
    return e.clamp(-126, 127)


def pow2(e):
    """2^e for int32 e in [−126, 127], exact fp32 (CB nvfp4_mxfp8.py:90-95 _pow2)"""
    return ((e.clamp(-126, 127) + 127) << 23).to(torch.int32).view(F32)


def e4m3_rn(v):
    """RNE onto the e4m3 grid, satfinite (±448), as fp32 (CB nvfp4_mxfp8.py:98-106 _e4m3_round)"""
    return v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def mx8_act(x):
    """muse's MXFP8 activation quantize-dequantize (CB nvfp4_mxfp8.py:109-116 _mxfp8_quantize): x [T, K] (K % 32 == 0)
    → fp32 [T, K] = e4m3_rn(fl(fl(x · 2^(1−e)) · 0.5)) · 2^e per 32-k group, e = ceil_log2(fl(amax / 448)) (NaN counts 0)"""
    t, k = x.shape
    xb = x.float().reshape(t, k // 32, 32)
    amax = torch.where(xb.isnan(), 0.0, xb.abs()).amax(-1)
    e = ceil_log2(amax / torch.full_like(amax, 448.0))
    q = e4m3_rn(xb * pow2(1 - e)[..., None] * 0.5)
    return (q * pow2(e)[..., None]).reshape(t, k)


def mx8_w(codes, scales, gs):
    """muse's NVFP4 → MXFP8 weight conversion (CB nvfp4_mxfp8.py:17-30, nvfp4_tensor.py:195-224 with global_scale):
    per 32-k group c_b = fl(e4m3_b / gs), e = ceil_log2(fl(fl(max|c| · 6) / 448)), v = bf16(fl(e2m1 · c_b)), w8 =
    e4m3_rn(fl(fl(v · 2^(1−e)) · 0.5)) → fp32 [N, K] = w8 · 2^e"""
    n, k2 = codes.shape
    k = 2 * k2
    s = (scales.view(torch.float8_e4m3fn) if scales.dtype == torch.uint8 else scales).float()
    c = s / torch.tensor(gs, dtype=F32, device=s.device)                       # [n, k/16]
    cmax = c.abs().reshape(n, k // 32, 2).amax(-1)
    e = ceil_log2((cmax * 6.0) / torch.full_like(cmax, 448.0))
    v = (fp4_values(codes, n, k).view(n, k // 16, 16) * c.view(n, k // 16, 1)).to(BF).float().reshape(n, k // 32, 32)
    w8 = e4m3_rn(v * pow2(1 - e)[..., None] * 0.5)
    return (w8 * pow2(e)[..., None]).reshape(n, k)


def nvfp4_kv(x):
    """muse's NVFP4 KV row (CB triton/kernels/nvfp4_kv.py:15-31, 320-345 _quantize_row_store, gs = 1): x bf16 [..., D]
    (D % 16 == 0), per 16-block s = e4m3_rn(min(max(fl(bmax · fp32(1/6)), 0), 448)), r = s > 0 ? fl(1 / s) : 0, code =
    e2m1_rn(fl(x · r)) (+0 where s = 0) → (the read-back values bf16 [..., D] = code · s (exact), codes u8 [..., D/2]
    (element 2m in the low nibble of byte m), scale bytes u8 [..., D/16])"""
    sh = x.shape
    d = sh[-1]
    xb = x.float().reshape(-1, d // 16, 16)
    bmax = xb.abs().amax(-1, keepdim=True)
    s8 = (bmax * INV6).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    s = s8.float()
    nz = s > 0
    r = torch.where(nz, torch.ones_like(s) / torch.where(nz, s, torch.ones_like(s)), torch.zeros_like(s))
    q = e2m1_rn((xb * r).clamp(-6.0, 6.0))
    q = torch.where(nz, q, torch.zeros_like(q))
    vals = (q * s).to(BF)
    assert torch.equal(vals.float(), q * s), "NVFP4 KV value not exact in bf16"
    m = xb.shape[0]
    return (vals.reshape(sh), e2m1_codes(q.reshape(m, d)).reshape(*sh[:-1], d // 2),
            s8.view(torch.uint8).reshape(*sh[:-1], d // 16))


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
