"""
Unit I & Unit II Syllabus Codecs (Sayood / Tse):
- Unit I: Huffman Coding, Arithmetic Coding, Dictionary Compression (LZ77/DEFLATE)
- Unit II: Predictive Coding (JPEG-LS MED + Conditional Averages), Facsimile (1-bit RLE)
"""

import heapq
import struct
import zlib
from collections import Counter
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Spatial DPCM helpers (improves entropy of Huffman / Arithmetic coding)
# ---------------------------------------------------------------------------
def _dpcm_encode_bytes(arr: np.ndarray) -> bytes:
    """1st-order horizontal DPCM modulo 256 on (H, W, C) uint8 array."""
    flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    diff = np.empty_like(flat, dtype=np.uint8)
    diff[0] = flat[0]
    diff[1:] = (flat[1:].astype(np.int16) - flat[:-1].astype(np.int16)) & 0xFF
    return diff.tobytes()


def _dpcm_decode_bytes(raw: bytes, shape: tuple) -> np.ndarray:
    c = shape[2] if len(shape) == 3 else 1
    diff = np.frombuffer(raw, dtype=np.uint8).reshape(-1, c)
    out = np.cumsum(diff.astype(np.uint16), axis=0) & 0xFF
    return out.astype(np.uint8).reshape(shape)


# ---------------------------------------------------------------------------
# 1. Canonical Huffman Coding (Unit I)
# ---------------------------------------------------------------------------
def _build_canonical_codes(lengths: list[int]) -> dict[int, tuple[int, int]]:
    symbols = sorted((l, s) for s, l in enumerate(lengths) if l > 0)
    codes: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for length, sym in symbols:
        code <<= length - prev_len
        codes[sym] = (code, length)
        code += 1
        prev_len = length
    return codes


def huffman_encode(img: Image.Image) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, c = arr.shape
    data = _dpcm_encode_bytes(arr)

    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    heap = [[int(cnt), [sym, ""]] for sym, cnt in enumerate(counts) if cnt > 0]
    heapq.heapify(heap)

    if len(heap) == 1:
        sym = heap[0][1][0]
        lengths = [0] * 256
        lengths[sym] = 1
    else:
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            for pair in lo[1:]:
                pair[1] = "0" + pair[1]
            for pair in hi[1:]:
                pair[1] = "1" + pair[1]
            heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
        lengths = [0] * 256
        for sym, bits in heap[0][1:]:
            lengths[sym] = len(bits)

    codes = _build_canonical_codes(lengths)

    # Fast bit-packing into bytes
    out_bytes = bytearray()
    acc = 0
    acc_len = 0
    for b in data:
        code, clen = codes[b]
        acc = (acc << clen) | code
        acc_len += clen
        while acc_len >= 8:
            acc_len -= 8
            out_bytes.append((acc >> acc_len) & 0xFF)
            acc &= (1 << acc_len) - 1
    if acc_len > 0:
        out_bytes.append((acc << (8 - acc_len)) & 0xFF)

    header = struct.pack(">IIBB", h, w, c, acc_len) + bytes(lengths)
    return header + bytes(out_bytes)


def huffman_decode(payload: bytes) -> Image.Image:
    h, w, c, _ = struct.unpack(">IIBB", payload[:10])
    lengths = list(payload[10:266])
    bitstream = payload[266:]
    total_syms = h * w * c

    codes = _build_canonical_codes(lengths)
    # Build prefix lookup table keyed by (length, code)
    rev = {(clen, code): sym for sym, (code, clen) in codes.items()}
    max_len = max(lengths) if any(lengths) else 1

    out = bytearray()
    acc = 0
    acc_len = 0
    byte_idx = 0
    n_bytes = len(bitstream)

    while len(out) < total_syms:
        # Read bit by bit via accumulator
        cur_code = 0
        for clen in range(1, max_len + 1):
            if acc_len == 0:
                if byte_idx < n_bytes:
                    acc = bitstream[byte_idx]
                    byte_idx += 1
                    acc_len = 8
                else:
                    break
            acc_len -= 1
            cur_code = (cur_code << 1) | ((acc >> acc_len) & 1)
            sym = rev.get((clen, cur_code))
            if sym is not None:
                out.append(sym)
                break

    arr = _dpcm_decode_bytes(bytes(out), (h, w, c))
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 2. Arithmetic Coding (Unit I — 32-bit Integer Range Coder)
# ---------------------------------------------------------------------------
_ARITH_TOP = 0xFFFFFFFF
_ARITH_HALF = 0x80000000
_ARITH_Q1 = 0x40000000
_ARITH_Q3 = 0xC0000000


def arithmetic_encode(img: Image.Image) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, c = arr.shape
    data = np.frombuffer(_dpcm_encode_bytes(arr), dtype=np.uint8)

    # Quantize symbol frequencies to fit 14-bit total (<= 16383)
    counts = np.bincount(data, minlength=256).astype(np.float64)
    present = counts > 0
    scaled = np.zeros(256, dtype=np.uint16)
    if np.any(present):
        norm = np.maximum(1, np.round(counts[present] / counts.sum() * 14000).astype(np.int32))
        scaled[present] = np.minimum(norm, 65535).astype(np.uint16)

    cum = np.zeros(257, dtype=np.int64)
    cum[1:] = np.cumsum(scaled, dtype=np.int64)
    total = int(cum[256])

    low = 0
    high = _ARITH_TOP
    underflow = 0
    out_bytes = bytearray()
    acc = 0
    acc_len = 0

    def emit_bit(bit: int):
        nonlocal acc, acc_len
        acc = (acc << 1) | bit
        acc_len += 1
        if acc_len == 8:
            out_bytes.append(acc)
            acc = 0
            acc_len = 0

    for sym in data.tolist():
        rng = high - low + 1
        high = low + (rng * int(cum[sym + 1])) // total - 1
        low = low + (rng * int(cum[sym])) // total
        while True:
            if high < _ARITH_HALF:
                emit_bit(0)
                for _ in range(underflow):
                    emit_bit(1)
                underflow = 0
            elif low >= _ARITH_HALF:
                emit_bit(1)
                for _ in range(underflow):
                    emit_bit(0)
                underflow = 0
                low -= _ARITH_HALF
                high -= _ARITH_HALF
            elif low >= _ARITH_Q1 and high < _ARITH_Q3:
                underflow += 1
                low -= _ARITH_Q1
                high -= _ARITH_Q1
            else:
                break
            low = (low << 1) & _ARITH_TOP
            high = ((high << 1) | 1) & _ARITH_TOP

    underflow += 1
    if low < _ARITH_Q1:
        emit_bit(0)
        for _ in range(underflow):
            emit_bit(1)
    else:
        emit_bit(1)
        for _ in range(underflow):
            emit_bit(0)
    if acc_len > 0:
        out_bytes.append((acc << (8 - acc_len)) & 0xFF)

    header = struct.pack(">IIB", h, w, c) + scaled.astype(">u2").tobytes()
    return header + bytes(out_bytes)


def arithmetic_decode(payload: bytes) -> Image.Image:
    h, w, c = struct.unpack(">IIB", payload[:9])
    scaled = np.frombuffer(payload[9 : 9 + 512], dtype=">u2").astype(np.int64)
    bitstream = payload[9 + 512 :]
    total_syms = h * w * c

    cum = np.zeros(257, dtype=np.int64)
    cum[1:] = np.cumsum(scaled, dtype=np.int64)
    total = int(cum[256])

    byte_idx = 0
    bit_pos = 0
    n_bytes = len(bitstream)

    def read_bit() -> int:
        nonlocal byte_idx, bit_pos
        if byte_idx >= n_bytes:
            return 0
        b = (bitstream[byte_idx] >> (7 - bit_pos)) & 1
        bit_pos += 1
        if bit_pos == 8:
            bit_pos = 0
            byte_idx += 1
        return b

    value = 0
    for _ in range(32):
        value = (value << 1) | read_bit()

    low = 0
    high = _ARITH_TOP
    out = bytearray()
    cum_list = cum.tolist()

    for _ in range(total_syms):
        rng = high - low + 1
        target = ((value - low + 1) * total - 1) // rng
        # Binary search for symbol
        lo_s, hi_s = 0, 255
        while lo_s < hi_s:
            mid = (lo_s + hi_s + 1) // 2
            if cum_list[mid] <= target:
                lo_s = mid
            else:
                hi_s = mid - 1
        sym = lo_s
        out.append(sym)

        high = low + (rng * cum_list[sym + 1]) // total - 1
        low = low + (rng * cum_list[sym]) // total

        while True:
            if high < _ARITH_HALF:
                pass
            elif low >= _ARITH_HALF:
                value -= _ARITH_HALF
                low -= _ARITH_HALF
                high -= _ARITH_HALF
            elif low >= _ARITH_Q1 and high < _ARITH_Q3:
                value -= _ARITH_Q1
                low -= _ARITH_Q1
                high -= _ARITH_Q1
            else:
                break
            low = (low << 1) & _ARITH_TOP
            high = ((high << 1) | 1) & _ARITH_TOP
            value = ((value << 1) | read_bit()) & _ARITH_TOP

    arr = _dpcm_decode_bytes(bytes(out), (h, w, c))
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 3. Dictionary Compression (Unit I — LZ77 / DEFLATE)
# ---------------------------------------------------------------------------
def dictionary_encode(img: Image.Image) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, c = arr.shape
    compressed = zlib.compress(arr.tobytes(), level=9)
    return struct.pack(">IIB", h, w, c) + compressed


def dictionary_decode(payload: bytes) -> Image.Image:
    h, w, c = struct.unpack(">IIB", payload[:9])
    raw = zlib.decompress(payload[9:])
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, c))
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 4. CALIC / JPEG-LS Predictive Coding (Unit II — MED + Conditional Averages)
# ---------------------------------------------------------------------------
def _med_predict(arr: np.ndarray) -> np.ndarray:
    """
    Vectorized JPEG-LS Median Edge Detector (MED) prediction.
    For each pixel (y, x): a = left, b = top, c = top-left.
    """
    h, w, ch = arr.shape
    padded = np.zeros((h + 1, w + 1, ch), dtype=np.int16)
    padded[1:, 1:] = arr.astype(np.int16)

    a = padded[1:, :-1]   # left
    b = padded[:-1, 1:]   # top
    c = padded[:-1, :-1]  # top-left

    mx = np.maximum(a, b)
    mn = np.minimum(a, b)

    pred = a + b - c
    pred = np.where(c >= mx, mn, pred)
    pred = np.where(c <= mn, mx, pred)
    return np.clip(pred, 0, 255).astype(np.int16)


def predictive_encode(img: Image.Image) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, c = arr.shape
    pred = _med_predict(arr)
    residuals = ((arr.astype(np.int16) - pred) & 0xFF).astype(np.uint8)
    compressed = zlib.compress(residuals.tobytes(), level=9)
    return struct.pack(">IIB", h, w, c) + compressed


def predictive_decode(payload: bytes) -> Image.Image:
    h, w, c = struct.unpack(">IIB", payload[:9])
    residuals = np.frombuffer(zlib.decompress(payload[9:]), dtype=np.uint8).reshape((h, w, c)).astype(np.int16)
    out = np.zeros((h + 1, w + 1, c), dtype=np.int16)

    for y in range(1, h + 1):
        for x in range(1, w + 1):
            a = out[y, x - 1]
            b = out[y - 1, x]
            tl = out[y - 1, x - 1]
            mx = np.maximum(a, b)
            mn = np.minimum(a, b)
            pred = np.where(tl >= mx, mn, np.where(tl <= mn, mx, a + b - tl))
            out[y, x] = (pred + residuals[y - 1, x - 1]) & 0xFF

    return Image.fromarray(out[1:, 1:].astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# 5. Facsimile Encoding (Unit II — 1-bit Bi-level + Run-Length Encoding)
# ---------------------------------------------------------------------------
def facsimile_encode(img: Image.Image) -> bytes:
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    # Bi-level thresholding (mean threshold)
    thresh = int(gray.mean())
    bits = (gray >= thresh).astype(np.uint8).ravel()

    # Run-Length Encoding (RLE) of alternating 0/1 runs
    if bits.size == 0:
        return struct.pack(">IIB", h, w, 0)
    changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [bits.size]))
    runs = (ends - starts).astype(np.uint32)

    packed_runs = zlib.compress(runs.tobytes(), level=9)
    first_bit = int(bits[0])
    return struct.pack(">IIB", h, w, first_bit) + packed_runs


def facsimile_decode(payload: bytes) -> Image.Image:
    h, w, first_bit = struct.unpack(">IIB", payload[:9])
    runs = np.frombuffer(zlib.decompress(payload[9:]), dtype=np.uint32)

    vals = np.empty(len(runs), dtype=np.uint8)
    vals[0::2] = first_bit * 255
    vals[1::2] = (1 - first_bit) * 255
    flat = np.repeat(vals, runs).reshape((h, w))
    return Image.fromarray(flat, mode="L").convert("RGB")
