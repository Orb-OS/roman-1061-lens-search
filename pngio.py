"""Minimal PNG writer (stdlib zlib + numpy) for review cutouts: greyscale or RGB uint8."""
import struct
import zlib

import numpy as np


def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path, arr):
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        raise ValueError("uint8 required")
    if a.ndim == 2:
        ctype, h, w = 0, a.shape[0], a.shape[1]
        rows = a
    else:
        ctype, h, w = 2, a.shape[0], a.shape[1]
        rows = a.reshape(h, w * 3)
    raw = b"".join(b"\x00" + rows[i].tobytes() for i in range(h))
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def asinh_stretch(img, lo_pct=1, hi_pct=99.7, soft=0.1):
    v = img[np.isfinite(img)]
    lo, hi = np.percentile(v, lo_pct), np.percentile(v, hi_pct)
    x = np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-12), 0, 1)
    y = np.arcsinh(x / soft) / np.arcsinh(1 / soft)
    return (255 * y).astype(np.uint8)


def upscale(a, k):
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def rgb_composite(r, g, b, soft=0.08):
    """Lupton-like composite: common stretch on summed intensity, preserving colour ratios."""
    stack = np.stack([np.nan_to_num(r), np.nan_to_num(g), np.nan_to_num(b)], -1)
    inten = stack.mean(-1)
    v = inten[np.isfinite(inten)]
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.7)
    if not hi > lo:
        hi = lo + 1e-12
    i0 = np.clip(inten - lo, 1e-12, None)
    f = np.arcsinh(i0 / (soft * (hi - lo))) / np.arcsinh(1 / soft) / i0
    out = np.clip((stack - lo) * f[..., None], 0, 1)
    return (255 * out).astype(np.uint8)
