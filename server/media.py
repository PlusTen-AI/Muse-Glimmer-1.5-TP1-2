# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright contributors to the vLLM project, the SGLang team and the Hugging Face team (Apache-2.0) — the
# geometry, frame sampling, patch layout and placeholder expansion below follow Meta's vLLM PR #75696 @ 9a768a06
# (vllm/model_executor/models/muse_glimmer.py), Meta's SGLang PR #59492 @ 871b8b40
# (python/sglang/srt/configs/muse_glimmer_processing.py, multimodal/processors/muse_glimmer.py) and transformers
# muse_glimmer @ 6829bfa6 (image_processing / video_processing / processing_muse_glimmer.py); see NOTICE.
"""Image and video input (OpenAI `image_url` / `video_url` parts) → the vision tower's patch bytes, and the expansion
of the template's placeholders (<|patch|> an image part, <|video|> a video part). The checkpoint's processor_config.json
gives the numbers (image: patch 14, merge 2, temporal 2, max_image_tokens 4096, mean / std 0.5; video: fps 2,
num_frames 600, max_video_frame_tokens 256, video_compression_ratio 4).

- image: decoded by PIL (first frame, EXIF orientation applied as transformers' load_image, transparency composited
  over white as its convert_to_rgb), resized to the patch grid nearest its aspect ratio under max_image_tokens 28-px
  cells (smart_resize / get_aspect_ratio_preserving_size, the same in all three) by PIL's LANCZOS on the uint8 RGB
  picture, uint8 out (the processor's resample 1; muse-inference vision/preprocess.h resize_rgb_lanczos reproduces
  Pillow's LANCZOS bit for bit on its uint8 RGB, then normalises; SGLang's stand-in BICUBIC not taken),
  the frame repeated over the temporal patch. Grid (1, h, w) in 14-px patches; tokens h·w / 4.
- video: decoded by OpenCV (vLLM's default loader; the frame count from the container, corrected by an end seek) in a
  child process (a native decoder crash is that clip's 400, not the server's end; uncompressed bottom-up 24-bit AVI, on
  which OpenCV 5.0.0 dies, read top-down and turned over: the same pixels), frames
  at linspace(0, n − 1, k) with k = int(n · 2 / source fps) clamped to [2, min(600, n)] and cut to an even count (vLLM
  _sample_video_indices = SGLang sample_frame_indices; an unknown rate counts as 24, SGLang's), padded to an even
  count with the last, each resized by PIL's LANCZOS (both) to the grid nearest the aspect ratio under 256 cells of
  56 px (patch · merge · √4). Grid (groups, h, w); tokens a group h·w / 16 (merge 2 × the tower's 2×2 pooling).
- patch rows (both): uint8 [t·h·w, 1176], per temporal group, row-major over the patch grid (not merge-block order:
  the tower merges), per patch: frame (2), channel (3), 14 rows × 14 — transformers' / SGLang's (temporal, channel)
  layout. The engine normalises on device with norm_table(): f32 (v − 127.5) / 127.5 (transformers' fused
  rescale-normalize), whose bf16 rounding (the tower's dtype) equals SGLang's video form (v / 255 − 0.5) / 0.5 for every
  byte.
- prompt: <|patch|> → <|image_start|> + <|patch|> × tokens + <|image_end|> (vLLM, transformers; SGLang writes the
  patches alone); <|video|> → <|vid_start|>, then per group "Time: {s:.1f}s" (the group's first frame index / source
  fps), <|video|> × tokens, <|vid_frame_separator|> (the last group: <|vid_end|>) — all three.

Limits: none by count (vLLM: none); the request's image / video tokens by server.max_media_tokens (checked from the
headers / the clip's metadata before any pixel is decoded). Media: data: URLs and http(s) URLs of public addresses
(server/mediaurl.py). The server calls Media.items in its media threads (app.py); feed runs on the scheduler thread
before each prefill chunk. `python server/media.py --selftest` checks the pure parts (geometry, sampling, layout,
expansion, the PIL resizes) against the reference formulas; with OpenCV present also the video decode."""
from __future__ import annotations

import hashlib
import io
import itertools
import math
import os
import struct
import sys
import threading
from dataclasses import dataclass

import numpy as np

# the tokenizer's added tokens (chat_check.py checks them against tokenizer.json)
IMAGE_START, IMAGE_END, VID_START, VID_END, VID_SEP = 200080, 200081, 200082, 200083, 200087
IMAGE_ID, VIDEO_ID = 200092, 200091              # <|patch|>, <|video|> (config.json image_token_id / video_token_id)
PATCH, MERGE, TEMPORAL = 14, 2, 2
ROW = TEMPORAL * 3 * PATCH * PATCH               # 1176 bytes a patch row
MEAN = STD = 0.5
RESCALE = 1.0 / 255.0
MAX_IMAGE_TOKENS = 4096
VIDEO_FPS, VIDEO_FRAMES, VIDEO_FRAME_TOKENS, VIDEO_VCR = 2.0, 600, 256, 4
UNKNOWN_FPS = 24.0                               # SGLang sample_frame_indices' rate for a clip without one
IMAGE_BYTES = VIDEO_BYTES = 256 << 20            # encoded input caps
MAX_INPUT_PIXELS = 178_956_970                   # vLLM VLLM_MAX_IMAGE_PIXELS: a decoded picture / frame at most
FETCH_TIMEOUT, VIDEO_FETCH_TIMEOUT = 10.0, 30.0  # seconds, connect to last byte
MAX_VIDEOS_AT_ONCE = 2                           # clips decoded at once, all requests (bounded host memory)
_VIDEO_SLOTS = threading.BoundedSemaphore(MAX_VIDEOS_AT_ONCE)


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


# ------------------------------------------------------------------------------------------------------ geometry
def smart_resize(height: int, width: int, patch: int, max_tokens: int):
    """transformers smart_resize = SGLang get_aspect_ratio_preserving_size = vLLM _smart_resize: the integer grid of
    `patch`-px cells nearest the aspect ratio with at most max_tokens cells → (height, width) in pixels."""
    ih, iw = height / patch, width / patch
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    cand = [(a, b) for a, b in set(itertools.product((math.floor(ih), math.ceil(ih)), (math.floor(iw), math.ceil(iw))))
            if a >= 1 and b >= 1 and a * b <= max_tokens]
    if not cand:
        cand = [(max(1, round(ih)), max(1, round(iw)))]
    a, b = min(cand, key=lambda g: abs(g[0] / g[1] - height / width))
    return a * patch, b * patch


def image_size(height: int, width: int):
    return smart_resize(height, width, PATCH * MERGE, MAX_IMAGE_TOKENS)


def video_size(height: int, width: int):
    return smart_resize(height, width, PATCH * MERGE * math.isqrt(VIDEO_VCR), VIDEO_FRAME_TOKENS)


def image_tokens(height: int, width: int) -> int:
    h, w = image_size(height, width)
    return (h // PATCH) * (w // PATCH) // (MERGE * MERGE)


def sample_indices(total: int, src_fps: float, fps: float = VIDEO_FPS, max_frames: int = VIDEO_FRAMES):
    """vLLM _sample_video_indices (= SGLang sample_frame_indices): k = int(total · fps / src_fps) clamped to
    [TEMPORAL, min(max_frames, total)], cut to a multiple of TEMPORAL, at linspace(0, total − 1, k) (float64,
    truncated). A clip of ≤ TEMPORAL frames is taken whole (vLLM samples only above it)."""
    import torch  # (the reference's linspace: float64, truncation)
    if total <= TEMPORAL:
        return list(range(total))
    n = int(total * fps / src_fps)
    n = min(max(TEMPORAL, n), max_frames, total)
    n = max(TEMPORAL, (n // TEMPORAL) * TEMPORAL)
    return torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()


def norm_table() -> np.ndarray:
    """float32 [3, 256]: channel c, byte v → transformers' fused rescale-normalize (v − mean / rescale) / (std /
    rescale) in f32 (the tower rounds it to bf16: SGLang's video arithmetic gives the same bf16 for every byte)."""
    f = np.float32
    into = f(1.0 / RESCALE)
    off, div = np.full(3, MEAN, f) * into, np.full(3, STD, f) * into
    return (np.arange(256, dtype=f)[None, :] - off[:, None]) / div[:, None]


# ------------------------------------------------------------------------------------------------ pixels → patches
def _resize_lanczos(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """H×W×3 uint8 → h×w×3 uint8: PIL's LANCZOS — a picture (the processor's resample 1, muse-inference's
    resize_rgb_lanczos) and a video frame (vLLM _resize_video_frames, SGLang preprocess_video)"""
    from PIL import Image
    if img.shape[0] == h and img.shape[1] == w:
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.LANCZOS))


def patchify(frames: np.ndarray) -> np.ndarray:
    """[T·g, H, W, 3] uint8 (H, W multiples of 14, frames a multiple of TEMPORAL) → [g·(H/14)·(W/14), 1176]: per
    temporal group, row-major over the patch grid, per patch (frame, channel, 14 rows, 14 cols)."""
    n, H, W, _ = frames.shape
    g, gh, gw, p = n // TEMPORAL, H // PATCH, W // PATCH, PATCH
    x = frames.reshape(g, TEMPORAL, gh, p, gw, p, 3)
    return np.ascontiguousarray(x.transpose(0, 2, 4, 1, 6, 3, 5)).reshape(g * gh * gw, ROW)


def image_patches(rgb: np.ndarray, resize=_resize_lanczos):
    """an H×W×3 uint8 picture → (patches [h·w, 1176], (1, h, w))"""
    H, W = rgb.shape[:2]
    h, w = image_size(H, W)
    px = rgb if (h, w) == (H, W) else resize(rgb, h, w)
    return patchify(np.repeat(px[None], TEMPORAL, axis=0)), (1, h // PATCH, w // PATCH)


def video_patches(frames: list):
    """resized video frames (h×w×3 uint8, one size, any count ≥ 1) → (patches, (groups, h, w)): padded to an even
    count with the last frame"""
    if len(frames) % TEMPORAL:
        frames = list(frames) + [frames[-1]] * (TEMPORAL - len(frames) % TEMPORAL)
    a = np.stack(frames)
    return patchify(a), (len(frames) // TEMPORAL, a.shape[1] // PATCH, a.shape[2] // PATCH)


# ------------------------------------------------------------------------------------------------------ decoding
def _open_image(data: bytes):
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
    except Exception as e:
        raise MediaError(f"image decoding: {e}") from None
    if im.width * im.height > MAX_INPUT_PIXELS:
        raise MediaError(f"image {im.width}x{im.height} is over the limit of {MAX_INPUT_PIXELS} pixels")
    return im


def _oriented_size(im):
    """(height, width) after the EXIF orientation (5–8 swap the sides)"""
    o = im.getexif().get(0x0112, 1)
    return (im.width, im.height) if o in (5, 6, 7, 8) else (im.height, im.width)


def decode_image(data: bytes) -> np.ndarray:
    """encoded picture → H×W×3 uint8 RGB: the first frame, EXIF orientation applied (transformers load_image's
    exif_transpose), transparency composited over white (transformers convert_to_rgb)."""
    from PIL import Image, ImageOps
    im = _open_image(data)
    try:
        im.load()
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or im.info.get("transparency") is not None:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        return np.asarray(rgb)
    except MediaError:
        raise
    except Exception as e:
        raise MediaError(f"image decoding: {e}") from None


def _cv2_stream_api(vr):
    """the first stream-buffered OpenCV backend with a usable plugin API (vLLM OpenCVVideoBackendMixin)"""
    for b in vr.getStreamBufferedBackends():
        if not vr.hasBackend(b):
            continue
        if not vr.isBackendBuiltIn(b):
            _, abi, api = vr.getStreamBufferedBackendPluginVersion(b)
            if abi < 1 or (abi == 1 and api < 2):
                continue
        return b
    return None


def _avi_bottom_up_dib(data: bytes):
    """the byte offset of biHeight when data is an AVI whose one video stream is uncompressed bottom-up 24-bit RGB
    (BI_RGB, biHeight > 0); else None. OpenCV 5.0.0's FFmpeg path dies (SIGSEGV in retrieve) on those frames — BGR24 in,
    BGR24 out, rows bottom-up (a negative row stride); 32-bit and top-down ones decode — so _Clip reads them as
    top-down (biHeight negated, the same rows) and turns each frame back over: the same pixels."""
    def chunks(lo, hi):
        while lo + 8 <= hi:
            cid, n = data[lo:lo + 4], struct.unpack_from("<I", data, lo + 4)[0]
            if lo + 8 + n > hi:
                return
            yield cid, lo + 8, n
            lo += 8 + n + (n & 1)
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        return None
    hits, vids = [], 0
    for cid, lo, n in chunks(12, len(data)):
        if cid != b"LIST" or data[lo:lo + 4] != b"hdrl":
            continue
        for sid, slo, sn in chunks(lo + 4, lo + n):
            if sid != b"LIST" or data[slo:slo + 4] != b"strl":
                continue
            kind = None
            for k, klo, kn in chunks(slo + 4, slo + sn):
                if k == b"strh" and kn >= 4:
                    kind = data[klo:klo + 4]
                elif k == b"strf" and kind == b"vids":
                    vids += 1
                    if kn >= 20:
                        h, bits, comp = struct.unpack_from("<i", data, klo + 8)[0], \
                            struct.unpack_from("<H", data, klo + 14)[0], struct.unpack_from("<I", data, klo + 16)[0]
                        if comp == 0 and bits == 24 and h > 0:
                            hits.append(klo + 8)
        break
    return hits[0] if vids == 1 and len(hits) == 1 else None


class _Clip:
    """an encoded clip opened by OpenCV: (w, h, frame count, source fps); read(picks) → the picked frames resized.
    In the server it runs in a child process (_ClipProc): a decoder that dies takes only that child with it."""

    def __init__(self, data: bytes):
        import cv2
        import cv2.videoio_registry as vr
        at = _avi_bottom_up_dib(data)
        self.flip = at is not None
        if self.flip:
            data = bytearray(data)
            struct.pack_into("<i", data, at, -struct.unpack_from("<i", data, at)[0])
            data = bytes(data)
        self.cv2, self.stream = cv2, io.BytesIO(data)  # (OpenCV reads the stream through the capture's lifetime)
        try:
            self.cap = cv2.VideoCapture(self.stream, _cv2_stream_api(vr), [])
        except cv2.error:
            raise MediaError("video decoding: cannot open the video") from None
        cap = self.cap
        if not cap.isOpened():
            raise MediaError("video decoding: cannot open the video")
        self.w, self.h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.w * self.h > MAX_INPUT_PIXELS:
            raise MediaError(f"video frame {self.w}x{self.h} is over the limit of {MAX_INPUT_PIXELS} pixels")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        # edit lists: the presentable frame count. Only above 2 frames (below it cannot change the count, and on a
        # 1-frame clip OpenCV's rewind to frame 0 leaves nothing to grab: every 1-frame clip was a 400)
        if total > 2 and cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0):
            visible = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            at_end = not cap.grab()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if at_end and 0 < visible < total - 1:
                total = visible
        if total <= 0 or self.w <= 0 or self.h <= 0:
            raise MediaError("video decoding: the video has no frames")
        self.total = total
        self.fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else UNKNOWN_FPS

    def read(self, picks, size):
        """the frames at picks (ascending, repeats allowed), each resized to size (h, w) as decoded"""
        cv2, cap = self.cv2, self.cap
        want, out, last = {}, [], None
        for i in picks:
            want[i] = want.get(i, 0) + 1
        try:
            for idx in range(max(picks) + 1):
                if not cap.grab():
                    break
                if idx in want:
                    ok, fr = cap.retrieve()
                    if ok and fr is not None and fr.size > 0:
                        if self.flip:
                            fr = np.ascontiguousarray(fr[::-1])
                        last = _resize_lanczos(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), *size)
                        out += [(idx, last)] * want[idx]
        except cv2.error:
            raise MediaError("video decoding: cannot decode the video") from None
        if not out:
            raise MediaError("video decoding: no decodable frames")
        return out

    def close(self):
        self.cap.release()


# a clip's decode in a child process (python media.py --clip-worker): OpenCV / FFmpeg are native code, and one crash on
# a malformed or unusual clip would take the whole server down (rank 0's process). Messages both ways: 8-byte length +
# bytes. Parent → clip bytes; child → {"w", "h", "total", "fps", "flip"} or {"error"}; parent → {"picks", "size"} (or
# its pipe closed: metadata only); child → {"idx", "frame"} (the frame each pick uses) or {"error"}, then the distinct
# frames, h·w·3 bytes each.
DECODE_TIMEOUT = 300.0  # seconds a clip's decode at most; the child is killed past it
_WORKER = None          # the child's command (None = this file --clip-worker; the selftest swaps in a crashing one)


def _send(f, b: bytes):
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def _recv(f):
    """the next message, or None at the end of the pipe"""
    head = f.read(8)
    if len(head) < 8:
        return None
    n = struct.unpack("<Q", head)[0]
    b = f.read(n)
    return b if len(b) == n else None


def _clip_worker():
    import json
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # anything a library prints goes to stderr, never into the replies
    inp = sys.stdin.buffer
    data = _recv(inp)
    if data is None:
        return
    try:
        clip = _Clip(data)
    except MediaError as e:
        _send(out, json.dumps({"error": str(e)}).encode())
        return
    _send(out, json.dumps({"w": clip.w, "h": clip.h, "total": clip.total, "fps": clip.fps, "flip": clip.flip}).encode())
    req = _recv(inp)
    if req is None:
        return
    req = json.loads(req)
    try:
        got = clip.read(req["picks"], tuple(req["size"]))
    except MediaError as e:
        _send(out, json.dumps({"error": str(e)}).encode())
        return
    frames, which = [], []
    for _, f in got:
        if not frames or frames[-1] is not f:
            frames.append(f)
        which.append(len(frames) - 1)
    _send(out, json.dumps({"idx": [i for i, _ in got], "frame": which}).encode())
    for f in frames:
        _send(out, np.ascontiguousarray(f).tobytes())
    clip.close()


class _ClipProc:
    """_Clip's face (w, h, total, fps; read; close) over a child process"""

    def __init__(self, data: bytes):
        import json
        import subprocess
        self.json = json
        self.p = subprocess.Popen(_WORKER or [sys.executable, os.path.abspath(__file__), "--clip-worker"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.late = False
        self.timer = threading.Timer(DECODE_TIMEOUT, self._kill)
        self.timer.daemon = True
        self.timer.start()
        try:
            _send(self.p.stdin, data)
        except OSError:
            pass  # (the child is gone: _reply says how)
        m = self._reply()
        self.w, self.h, self.total, self.fps, self.flip = m["w"], m["h"], m["total"], m["fps"], m["flip"]

    def _kill(self):
        self.late = True
        self.p.kill()

    def _gone(self):
        self.close()
        rc = self.p.returncode
        how = f"over {DECODE_TIMEOUT:.0f} s" if self.late else f"signal {-rc}" if rc is not None and rc < 0 else f"exit {rc}"
        return MediaError(f"video decoding: the decoder stopped on this video ({how})")

    def _reply(self):
        b = _recv(self.p.stdout)
        if b is None:
            raise self._gone()
        m = self.json.loads(b)
        if "error" in m:
            self.close()
            raise MediaError(m["error"])
        return m

    def read(self, picks, size):
        try:
            _send(self.p.stdin, self.json.dumps({"picks": list(map(int, picks)), "size": list(size)}).encode())
        except OSError:
            pass
        m = self._reply()
        h, w = size
        frames = []
        for _ in range(max(m["frame"], default=-1) + 1):
            b = _recv(self.p.stdout)
            if b is None or len(b) != h * w * 3:
                raise self._gone()
            frames.append(np.frombuffer(b, np.uint8).reshape(h, w, 3))
        return [(i, frames[k]) for i, k in zip(m["idx"], m["frame"])]

    def close(self):
        self.timer.cancel()
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass
        try:
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
            self.p.wait()


# --------------------------------------------------------------------------------------------------------- fetch
def fetch(url: str, cap: int, timeout: float) -> bytes:
    import mediaurl  # (the common server's: server.fetch_urls and its guards)
    return mediaurl.get(url, cap, timeout, "media", "mg15-plus", MediaError)


# ----------------------------------------------------------------------------------------------------------- API
@dataclass
class Item:
    """One image or video part, preprocessed. The patch bytes are let go (the common scheduler's rule) once the
    prefill has fed all the item's rows; kind, grid, seconds and digest stay (prefix reuse)."""
    kind: str               # "image" | "video"
    patches: np.ndarray     # uint8 [P, 1176], P = t·h·w; None once fed
    grid: tuple             # (t, h, w) in patches; a video's t = its temporal groups
    seconds: list           # video: one stamp a group (its first frame's time); image: []
    digest: str             # sha256 over kind, grid and the patch bytes

    @property
    def per_token(self) -> int:
        return MERGE * MERGE * (VIDEO_VCR if self.kind == "video" else 1)

    @property
    def group_tokens(self) -> int:
        return self.grid[1] * self.grid[2] // self.per_token

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.group_tokens


@dataclass
class Span:
    """A contiguous run of feature tokens in the expanded prompt."""
    item: int               # item index
    group: int              # temporal group (image: 0)
    row: int                # first prompt position of the run
    n: int                  # tokens


def _digest(kind: str, grid, patches: np.ndarray) -> str:
    h = hashlib.sha256(kind.encode())
    h.update(struct.pack("<3q", *grid))
    h.update(memoryview(np.ascontiguousarray(patches)).cast("B"))
    return h.hexdigest()


def stamp(seconds: float) -> str:
    return f"Time: {float(seconds):.1f}s"


def expand_prompt(ids, items, encode):
    """Rendered prompt ids (one IMAGE_ID per image part, one VIDEO_ID per video part, in order) → (expanded ids,
    spans). encode: plain text → ids (the timestamps)."""
    out, spans, k, enc = [], [], 0, {}
    for tok in ids:
        if tok != IMAGE_ID and tok != VIDEO_ID:
            out.append(tok)
            continue
        if k >= len(items):
            raise MediaError("the prompt has more media placeholders than media parts")
        it = items[k]
        if (tok == IMAGE_ID) != (it.kind == "image"):
            raise MediaError(f"media placeholder {k} does not match its part ({it.kind})")
        if it.kind == "image":
            out.append(IMAGE_START)
            spans.append(Span(k, 0, len(out), it.tokens))
            out.extend([IMAGE_ID] * it.tokens)
            out.append(IMAGE_END)
        else:
            n, t = it.group_tokens, it.grid[0]
            out.append(VID_START)
            for g in range(t):
                s = stamp(it.seconds[g])
                if s not in enc:
                    enc[s] = list(encode(s))
                out.extend(enc[s])
                spans.append(Span(k, g, len(out), n))
                out.extend([VIDEO_ID] * n)
                out.append(VID_SEP if g < t - 1 else VID_END)
        k += 1
    if k != len(items):
        raise MediaError(f"{len(items) - k} media parts have no placeholder in the prompt")
    return out, spans


def _part(part):
    """(kind, url) of an image / video content part; None for any other part"""
    if not isinstance(part, dict):
        return None
    t = part.get("type")
    kind = {"image_url": "image", "image": "image", "video_url": "video", "video": "video"}.get(t)
    if kind is None:
        return None
    src = part.get(t) or part.get(kind + "_url") or part.get("url")
    url = src.get("url") if isinstance(src, dict) else src
    if not isinstance(url, str) or not url:
        raise MediaError(f"a {t} part needs a url")
    return kind, url


class Media:
    def __init__(self, model_dir: str, workers: int = 8):
        import json
        with open(os.path.join(model_dir, "processor_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        im, vi = cfg.get("image_processor", {}), cfg.get("video_processor", {})
        want = {"patch_size": PATCH, "merge_size": MERGE, "temporal_patch_size": TEMPORAL,
                "max_image_tokens": MAX_IMAGE_TOKENS}
        wantv = {"patch_size": PATCH, "merge_size": MERGE, "temporal_patch_size": TEMPORAL, "fps": VIDEO_FPS,
                 "num_frames": VIDEO_FRAMES, "max_video_frame_tokens": VIDEO_FRAME_TOKENS,
                 "video_compression_ratio": VIDEO_VCR}
        bad = [f"image {k}" for k, v in want.items() if im.get(k, v) != v] + \
              [f"video {k}" for k, v in wantv.items() if vi.get(k, v) != v] + \
              [f"{n} mean/std" for n, c in (("image", im), ("video", vi))
               if list(c.get("image_mean", [MEAN] * 3)) != [MEAN] * 3 or list(c.get("image_std", [STD] * 3)) != [STD] * 3]
        if bad:
            raise MediaError(f"processor_config.json differs from this server's numbers: {', '.join(bad)}")
        self.workers = workers

    def norm_table(self) -> np.ndarray:
        return norm_table()

    def items(self, parts, max_tokens=0) -> list:
        """OpenAI content parts in authored order → one Item per image / video part (other parts skipped); with
        max_tokens, a request whose media take more tokens is refused from the headers / the clips' metadata, before
        any pixel is decoded."""
        jobs = [j for j in map(_part, parts) if j]
        datas = [fetch(u, IMAGE_BYTES if k == "image" else VIDEO_BYTES,
                       FETCH_TIMEOUT if k == "image" else VIDEO_FETCH_TIMEOUT) for k, u in jobs]
        if max_tokens:
            n = 0
            for (k, _), d in zip(jobs, datas):
                n += image_tokens(*_oriented_size(_open_image(d))) if k == "image" else self._video_plan(d)[2]
            if n > max_tokens:
                raise MediaError(f"the request's images / video take {n} prompt rows; this server takes at most "
                                 f"{max_tokens} a request (server.max_media_tokens)")
        if len(jobs) <= 1:
            return [self._item(k, d) for (k, _), d in zip(jobs, datas)]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(jobs))) as ex:
            return list(ex.map(lambda j: self._item(j[0][0], j[1]), zip(jobs, datas)))

    @staticmethod
    def _video_plan(data, clip=None):
        """(picks, (h, w), tokens) of a clip"""
        own = clip is None
        clip = clip or _ClipProc(data)
        try:
            picks = sample_indices(clip.total, clip.fps)
            h, w = video_size(clip.h, clip.w)
            groups = -(-len(picks) // TEMPORAL)
            return picks, (h, w), groups * (h // PATCH) * (w // PATCH) // (MERGE * MERGE * VIDEO_VCR)
        finally:
            if own:
                clip.close()

    def _item(self, kind: str, data: bytes) -> Item:
        if kind == "image":
            patches, grid = image_patches(decode_image(data))
            return Item(kind, patches, grid, [], _digest(kind, grid, patches))
        with _VIDEO_SLOTS:  # the sampled frames are held resized (≤ 600 × 256 cells of 56 px)
            clip = _ClipProc(data)
            try:
                picks, size, _ = self._video_plan(data, clip)
                got = clip.read(picks, size)
            finally:
                clip.close()
            idx = [i for i, _ in got]
            patches, grid = video_patches([f for _, f in got])
        idx += [idx[-1]] * (grid[0] * TEMPORAL - len(idx))
        seconds = [idx[g * TEMPORAL] / clip.fps for g in range(grid[0])]
        return Item(kind, patches, grid, seconds, _digest(kind, grid, patches))

    def expand(self, ids, items, encode):
        return expand_prompt(ids, items, encode)


# ---- the engine side: a request's media through the prefill chunks (S3's binding: engine/tests/bind) -------------------
class Plan:
    """A request's preprocessed media and where its feature rows sit in the expanded prompt (expand()'s spans)."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans

    def key(self, ids):
        """the prompt's identity for prefix reuse: ids with each run's (digest, group) at its first row"""
        k = list(ids)
        for sp in self.spans:
            k[sp.row] = (k[sp.row], self.items[sp.item].digest, sp.group)
        return k


# (digest, group) whose embeddings the tower's output holds (the engine's one buffer, all requests): a group whose rows
# run across a chunk boundary is encoded once (its item keeps its patches until its last row is fed)
_HELD = [None]


def feed(eng, plan, c0, c1):
    """Before the prefill step of prompt rows [c0, c1): the tower (rank 0's engine, called directly — the patch bytes
    stay off the command link) encodes each image / temporal group the chunk needs, its rows go to the staging rows in
    prompt order, and the step gets its given rows (through the link: the other ranks write zeros there). Engine binding
    (S3): vision_encode(uint8 [P, 1176] cpu tensor, [[1, h, w]], video) — video: the tower's 2×2 pooling after the
    merger (P / 16 rows out, else P / 4); vision_stage(r0, n, d0); set_input_embeds(rows)."""
    import torch
    direct = getattr(eng, "eng", eng)  # server/link.py Mirror → the local engine
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        if _HELD[0] != (it.digest, sp.group):
            _, h, w = it.grid
            g = h * w
            direct.vision_encode(torch.from_numpy(it.patches[sp.group * g:(sp.group + 1) * g]), [[1, h, w]],
                                 int(it.kind == "video"))
            _HELD[0] = (it.digest, sp.group)
        direct.vision_stage(lo - sp.row, hi - lo, len(rows))
        rows += range(lo - c0, hi - c0)
    if rows:
        eng.set_input_embeds(rows)


# ------------------------------------------------------------------------------------------------------ selftest
def _selftest(model_dir: str, clips: list) -> bool:
    """the pure parts against the reference formulas (written out here from the three sources); the video decode with
    OpenCV when importable"""
    import importlib.util
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            msg = fn()
            print(f"  pass  {name}{' · ' + msg if msg else ''}")
        except AssertionError as e:
            ok = False
            print(f"  FAIL  {name}: {e}")

    def geometry():
        # the 448×224 test image of checks/server_check.py: 8 × 16 cells of 28 px → 128 tokens
        assert image_size(224, 448) == (224, 448) and image_tokens(224, 448) == 128
        assert image_tokens(4000, 3000) <= MAX_IMAGE_TOKENS and image_size(4000, 3000) == (2044, 1540), \
            image_size(4000, 3000)
        assert image_size(10, 1000) == (28, 1008), image_size(10, 1000)
        assert video_size(1080, 1920) == (672, 1176), video_size(1080, 1920)   # 12 × 21 cells of 56 px = 252 ≤ 256
        assert video_size(224, 224) == (224, 224)
        return "image 4000×3000 → 2044×1540 (73 × 55 cells = 4015 tokens), video 1080p → 672×1176"

    def sampling():
        import torch
        # the reference's code, line for line (vLLM _sample_video_indices)
        def ref(total, avg, fps=2.0, mx=600, pt=2):
            n = int(total * fps / avg)
            n = min(max(pt, n), mx, total)
            n = max(pt, (n // pt) * pt)
            return torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()
        for total, avg in ((180, 30.0), (181, 29.97), (7, 30.0), (100000, 60.0), (13, 2.0), (3, 24.0)):
            assert sample_indices(total, avg) == ref(total, avg), (total, avg)
        assert sample_indices(1, 30.0) == [0] and sample_indices(2, 30.0) == [0, 1]
        return f"6 s at 30 fps → {len(sample_indices(180, 30.0))} frames; 100,000 at 60 → {len(sample_indices(100000, 60.0))}"

    def layout():
        import torch
        rng = np.random.default_rng(5)
        fr = rng.integers(0, 256, (4, 56, 84, 3), dtype=np.uint8)
        got = patchify(fr)
        # SGLang preprocess_video's view / permute on [T, C, H, W]
        t = torch.from_numpy(fr).permute(0, 3, 1, 2)
        p = t.reshape(2, 2, 3, 4, 14, 6, 14).permute(0, 3, 5, 1, 2, 4, 6).reshape(2 * 4 * 6, 1176)
        assert np.array_equal(got, p.numpy())
        # transformers image patchify: one frame, the temporal axis expanded after (gh, gw)
        img = fr[0]
        x = torch.from_numpy(img).permute(2, 0, 1)[None]
        q = x.view(1, 3, 4, 14, 6, 14).permute(0, 2, 4, 1, 3, 5).unsqueeze(3).expand(-1, -1, -1, 2, -1, -1, -1)
        q = q.reshape(1, 24, 1176)[0]
        got2, grid = image_patches(img, resize=lambda *a: (_ for _ in ()).throw(AssertionError("no resize")))
        assert grid == (1, 4, 6) and np.array_equal(got2, q.numpy())
        return "video == SGLang view/permute, image == transformers patchify (56×84)"

    def normalize():
        import torch
        tbl = torch.from_numpy(norm_table())
        v = torch.arange(256, dtype=torch.float32)
        fused = (v - torch.tensor(0.5) * (1.0 / RESCALE)) / (torch.tensor(0.5) * (1.0 / RESCALE))
        sgl = ((v / 255.0) - 0.5) / 0.5
        assert torch.equal(tbl[0], fused) and torch.equal(tbl[0].bfloat16(), sgl.bfloat16())
        return "f32 = transformers' fused form; bf16 = SGLang's video form for all 256 bytes"

    def expansion():
        enc = {"Time: 0.0s": [1, 2], "Time: 1.0s": [3], "Time: 2.0s": [4, 5]}
        im = Item("image", None, (1, 4, 6), [], "a")
        vi = Item("video", None, (3, 8, 8), [0.0, 1.0, 2.0], "b")
        ids, spans = expand_prompt([9, IMAGE_ID, 8, VIDEO_ID, 7], [im, vi], lambda s: enc[s])
        want = [9, IMAGE_START] + [IMAGE_ID] * 6 + [IMAGE_END, 8, VID_START, 1, 2] + [VIDEO_ID] * 4 + [VID_SEP, 3] + \
            [VIDEO_ID] * 4 + [VID_SEP, 4, 5] + [VIDEO_ID] * 4 + [VID_END, 7]
        assert ids == want, ids
        assert [(s.item, s.group, s.row, s.n) for s in spans] == [(0, 0, 2, 6), (1, 0, 13, 4), (1, 1, 19, 4),
                                                                  (1, 2, 26, 4)]
        assert stamp(0.25) == "Time: 0.2s" and stamp(1 / 3) == "Time: 0.3s"
        return "image start/patches/end; video start, per group stamp + tokens + separator / end"

    def video_frames_lanczos():
        from PIL import Image
        rng = np.random.default_rng(1)
        f = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        h, w = video_size(1080, 1920)
        a = _resize_lanczos(f, h, w)
        b = np.asarray(Image.fromarray(f.astype(np.uint8, copy=False)).convert("RGB").resize((w, h),
                                                                                           Image.Resampling.LANCZOS))
        assert np.array_equal(a, b)
        return "frame resize == vLLM / SGLang PIL LANCZOS"

    def image_lanczos():
        from PIL import Image
        rng = np.random.default_rng(2)
        img = rng.integers(0, 256, (300, 500, 3), dtype=np.uint8)
        got, grid = image_patches(img)
        h, w = image_size(300, 500)
        ref = np.asarray(Image.fromarray(img, "RGB").resize((w, h), Image.Resampling.LANCZOS))
        assert ref.dtype == np.uint8 and np.array_equal(patchify(np.repeat(ref[None], 2, 0)), got)
        return f"300×500 → {h}×{w} by PIL LANCZOS (uint8), grid {grid}"

    def image_decode():
        from PIL import Image
        a = Image.new("RGBA", (30, 20), (10, 200, 30, 128))
        bio = io.BytesIO()
        a.save(bio, "PNG")
        got = decode_image(bio.getvalue())
        bg = Image.new("RGBA", a.size, (255, 255, 255, 255))
        assert np.array_equal(got, np.asarray(Image.alpha_composite(bg, a).convert("RGB"))) and got.shape == (20, 30, 3)
        return "RGBA over white (transformers convert_to_rgb)"

    def avi(frames, bits, top_down):
        """uncompressed AVI (BI_RGB) of BGR frames, rows bottom-up unless top_down, 2 fps"""
        n, H, W, _ = frames.shape
        stride = (W * bits // 8 + 3) & ~3
        def ck(cid, b):
            return cid + struct.pack("<I", len(b)) + b + (b"\0" if len(b) & 1 else b"")
        def lst(kind, b):
            return ck(b"LIST", kind + b)
        body = []
        for f in frames:
            px = f if bits == 24 else np.concatenate([f, np.zeros((H, W, 1), np.uint8)], 2)
            rows = px.reshape(H, W * bits // 8)
            rows = rows if top_down else rows[::-1]
            body.append(np.pad(rows, ((0, 0), (0, stride - W * bits // 8))).tobytes())
        avih = struct.pack("<10I4I", 500000, 0, 0, 0x10, n, 0, 1, stride * H, W, H, 0, 0, 0, 0)
        strh = b"vids" + b"\0\0\0\0" + struct.pack("<IHHIIIIIIiI4h", 0, 0, 0, 0, 1, 2, 0, n, stride * H, -1, 0,
                                                      0, 0, W, H)
        strf = struct.pack("<IiiHHIIiiII", 40, W, -H if top_down else H, 1, bits, 0, stride * H, 0, 0, 0, 0)
        hdrl = lst(b"hdrl", ck(b"avih", avih) + lst(b"strl", ck(b"strh", strh) + ck(b"strf", strf)))
        movi, idx, off = b"", b"", 4
        for b in body:
            idx += b"00db" + struct.pack("<III", 0x10, off, len(b))
            movi += ck(b"00db", b)
            off += 8 + len(b)
        riff = b"AVI " + hdrl + lst(b"movi", movi) + ck(b"idx1", idx)
        return b"RIFF" + struct.pack("<I", len(riff)) + riff

    def dib_clips():
        # gray 64×64, a red square moving right: the bench's clip; read through the child process as the server does
        fr = np.full((8, 64, 64, 3), 128, np.uint8)
        for i in range(8):
            fr[i, 8:24, 4 + 6 * i:20 + 6 * i] = (0, 0, 255)  # BGR red, near the top
        want = fr[..., ::-1]  # 8 frames at 2 fps: all 8 picked (4 temporal groups), RGB
        for bits in (24, 32):
            for top in (False, True):
                d = avi(fr, bits, top)
                assert (_avi_bottom_up_dib(d) is None) == (top or bits != 24), (bits, top)
                it = Media._item(Media.__new__(Media), "video", d)
                assert it.grid[0] == 4 and it.seconds == [0.0, 1.0, 2.0, 3.0], (it.grid, it.seconds)
                h, w = video_size(64, 64)
                got = it.patches.reshape(4, h // PATCH, w // PATCH, TEMPORAL, 3, PATCH, PATCH) \
                    .transpose(0, 3, 1, 5, 2, 6, 4).reshape(8, h, w, 3)
                assert np.array_equal(np.stack([_resize_lanczos(f, h, w) for f in want]), got), (bits, top)
        one = Media._item(Media.__new__(Media), "video", avi(fr[:1], 24, True))
        assert one.grid[0] == 1 and one.seconds == [0.0], (one.grid, one.seconds)
        return f"bottom-up (24 bits: read top-down, turned over) / top-down BI_RGB 24 / 32 bits: the square where " \
            f"drawn (grid {it.grid}); 1 frame: grid {one.grid}"

    def decoder_crash():
        global _WORKER
        _WORKER = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"]
        try:
            Media._item(Media.__new__(Media), "video", b"x")
        except MediaError as e:
            return str(e)
        finally:
            _WORKER = None
        raise AssertionError("no MediaError")

    print("media selftest (pure parts):")
    for n, f in (("geometry", geometry), ("sampling", sampling), ("layout", layout), ("normalize", normalize),
                 ("expansion", expansion), ("image resize", image_lanczos), ("video resize", video_frames_lanczos),
                 ("image decode", image_decode)):
        check(n, f)
    if model_dir:
        check("processor_config", lambda: (Media(model_dir), "the checkpoint's numbers")[1])
    if importlib.util.find_spec("cv2"):
        check("video decode (uncompressed AVI)", dib_clips)
        check("video decoder crash → 400", decoder_crash)
        for c in clips:
            def one(c=c):
                with open(c, "rb") as f:
                    it = Media._item(Media.__new__(Media), "video", f.read())
                return f"{os.path.basename(c)}: grid {it.grid}, {it.tokens} tokens, stamps {it.seconds[:3]}…"
            check("video decode", one)
    else:
        print("  skip  video decode: OpenCV not importable here (the image has it)")
    return ok


if __name__ == "__main__":
    import argparse
    _here = os.path.dirname(os.path.abspath(__file__))
    _common = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_here))), "common", "server")
    sys.path[:0] = [_here] + ([_common] if os.path.isdir(_common) else [])  # (tree layout: the common server)
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="", help="the checkpoint folder (processor_config.json)")
    ap.add_argument("--clip", action="append", default=[], help="a clip to decode (with OpenCV)")
    ap.add_argument("--clip-worker", action="store_true", help="(the server's) decode one clip: stdin → stdout")
    a = ap.parse_args()
    if a.clip_worker:
        sys.exit(_clip_worker())
    if a.selftest:
        sys.exit(0 if _selftest(a.model, a.clip) else 1)
