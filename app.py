import io
import json
import math
import struct
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter
from skimage.metrics import structural_similarity as compare_ssim

from src.codecs import (
    arithmetic_encode,
    dictionary_encode,
    facsimile_decode,
    facsimile_encode,
    huffman_encode,
    predictive_decode,
    predictive_encode,
    arithmetic_decode,
    dictionary_decode,
    huffman_decode,
)
from src.dl_reconstructor import SRGeneratorCNN

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"
JOBS_DIR = BASE_DIR / "data" / "jobs"
SR_CKPT_PATH = BASE_DIR / "checkpoints" / "sr_gan_reconstructor.pt"

JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Container header: Magic (4B: b"HFCX") + metadata length (4B uint32) + JSON + payload
HFCX_MAGIC = b"HFCX"

app = FastAPI(title="RECAP — Reconstruction and Enhancement through Compressed AI Processing")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
app.mount("/jobs", StaticFiles(directory=str(JOBS_DIR)), name="jobs")

_sr_model_cache = {"model": None}


def _pack_hfcx(payload: bytes, meta: dict) -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return HFCX_MAGIC + struct.pack(">I", len(meta_bytes)) + meta_bytes + payload


def _unpack_hfcx(raw: bytes):
    if not raw.startswith(HFCX_MAGIC) or len(raw) < 8:
        return None, raw
    meta_len = struct.unpack(">I", raw[4:8])[0]
    if len(raw) < 8 + meta_len:
        raise ValueError("Corrupted HFCX container header.")
    meta = json.loads(raw[8 : 8 + meta_len].decode("utf-8"))
    payload = raw[8 + meta_len :]
    return meta, payload


def _get_sr_model() -> SRGeneratorCNN:
    if _sr_model_cache["model"] is None:
        model = SRGeneratorCNN(base_channels=48, n_res_blocks=4)
        if SR_CKPT_PATH.exists():
            ckpt = torch.load(str(SR_CKPT_PATH), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["generator"])
        model.eval()
        _sr_model_cache["model"] = model
    return _sr_model_cache["model"]


def _sr_reconstruct_pil(lr_img: Image.Image, target_w: Optional[int] = None, target_h: Optional[int] = None) -> Image.Image:
    """Run 2x CNN + GAN-trained Super-Resolution reconstruction on a PIL image."""
    model = _get_sr_model()
    arr = np.asarray(lr_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    out_img = Image.fromarray((out * 255.0).round().astype(np.uint8))
    if target_w and target_h and out_img.size != (target_w, target_h):
        out_img = out_img.resize((target_w, target_h), Image.BICUBIC)
    return out_img


def _compute_metrics(img_a: Image.Image, img_b: Image.Image) -> tuple[float, float]:
    """Compute PSNR (dB) and SSIM [0, 1] between two RGB PIL images."""
    a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.99 if mse < 1e-10 else round(20.0 * math.log10(255.0 / math.sqrt(mse)), 2)
    if mse < 1e-10:
        ssim = 1.0
    else:
        win = min(7, a.shape[0], a.shape[1])
        if win % 2 == 0:
            win = max(3, win - 1)
        ssim = round(float(compare_ssim(a, b, data_range=255.0, channel_axis=-1, win_size=win)), 4)
    return psnr, ssim


def _save_error_heatmap(img_a: Image.Image, img_b: Image.Image, out_path: Path) -> None:
    """Generate an amplified residual error heatmap (|Original - Reconstructed|)."""
    a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    diff = np.mean(np.abs(a - b), axis=2)  # [0, 255]
    # Amplify subtle differences for clear visual inspection
    norm = np.clip((diff * 4.5) / 255.0, 0.0, 1.0)
    # Warm high-contrast colormap: deep ink -> terracotta -> bright amber -> cream
    r = np.clip(norm * 2.2, 0.0, 1.0)
    g = np.clip((norm - 0.25) * 1.8, 0.0, 1.0)
    bl = np.clip((norm - 0.65) * 2.5, 0.0, 1.0)
    rgb = np.stack([r, g, bl], axis=-1)
    heat_img = Image.fromarray((rgb * 255.0).round().astype(np.uint8))
    heat_img.save(out_path, format="PNG")


def _shannon_entropy(vals: np.ndarray) -> float:
    counts = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    return round(float(-np.sum(probs * np.log2(probs))), 3)


def _compute_entropy_histograms(img: Image.Image) -> dict:
    """Compute raw luminance histogram vs 1st-order DPCM residual histogram & Shannon entropies."""
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    flat = gray.ravel()
    raw_ent = _shannon_entropy(flat)

    # 1st-order DPCM signed residuals shifted to [0, 255] (128 = zero error)
    diff = np.empty_like(flat, dtype=np.int16)
    diff[0] = 0
    diff[1:] = flat[1:].astype(np.int16) - flat[:-1].astype(np.int16)
    mod_diff = (diff & 0xFF).astype(np.uint8)
    res_ent = _shannon_entropy(mod_diff)

    # 32-bin histograms for clean plotting
    raw_bins, _ = np.histogram(flat, bins=32, range=(0, 256))
    centered = np.clip(diff + 128, 0, 255)
    res_bins, _ = np.histogram(centered, bins=32, range=(0, 256))

    raw_max = max(int(raw_bins.max()), 1)
    res_max = max(int(res_bins.max()), 1)
    return {
        "raw_entropy": raw_ent,
        "residual_entropy": res_ent,
        "raw_hist": [round(float(v) / raw_max, 4) for v in raw_bins],
        "residual_hist": [round(float(v) / res_max, 4) for v in res_bins],
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return index_file.read_text(encoding="utf-8")


@app.get("/api/status")
async def status():
    return {
        "status": "ok",
        "sr_gan_ready": SR_CKPT_PATH.exists(),
        "codecs": [
            "sr_gan",
            "jpeg",
            "progressive",
            "predictive",
            "facsimile",
            "huffman",
            "arithmetic",
            "dictionary",
        ],
    }


@app.get("/api/showcase")
async def showcase():
    """Return real before/after sample pairs from assets/originals and assets/hific."""
    orig_dir = ASSETS_DIR / "originals"
    hific_dir = ASSETS_DIR / "hific"
    if not orig_dir.exists() or not hific_dir.exists():
        return {"items": []}

    samples = [
        ("CLIC2020_5.png", "CLIC2020_5_RECON_0.160bpp.png", "CLIC2020 #5 (Architecture)", "0.160 bpp", "37.5x"),
        ("CLIC2020_3.png", "CLIC2020_3_RECON_0.269bpp.png", "CLIC2020 #3 (Portrait)", "0.269 bpp", "43.8x"),
        ("CLIC2020_20.png", "CLIC2020_20_RECON_0.330bpp.png", "CLIC2020 #20 (Landscape)", "0.330 bpp", "44.2x"),
        ("CLIC2020_18.png", "CLIC2020_18_RECON_0.209bpp.png", "CLIC2020 #18 (Coastal)", "0.209 bpp", "58.9x"),
        ("cathedral_13.2bpp.png", "cathedral_RECON_0.168bpp.png", "Cathedral", "0.168 bpp", "78.6x"),
        ("clocktower_9.93bpp.png", "clocktower_RECON_0.090bpp.png", "Clocktower", "0.090 bpp", "110.3x"),
    ]

    items = []
    for orig_name, recon_name, label, target_bpp, paper_ratio in samples:
        orig_path = orig_dir / orig_name
        recon_path = hific_dir / recon_name
        if not orig_path.exists() or not recon_path.exists():
            continue
        orig_bytes = orig_path.stat().st_size
        with Image.open(orig_path) as im:
            w, h = im.size
        bpp_val = float(target_bpp.split()[0])
        est_hfc_bytes = int((bpp_val * w * h) / 8)
        reduction = max(0.0, (1.0 - (est_hfc_bytes / orig_bytes)) * 100.0)
        items.append(
            {
                "label": label,
                "original_url": f"/assets/originals/{orig_name}",
                "reconstructed_url": f"/assets/hific/{recon_name}",
                "width": w,
                "height": h,
                "original_bytes": orig_bytes,
                "compressed_bytes": est_hfc_bytes,
                "reduction_percent": round(reduction, 1),
                "ratio": paper_ratio,
                "bpp": target_bpp,
            }
        )
    return {"items": items}


@app.post("/api/compress")
async def compress_image(
    file: UploadFile = File(...),
    quality: int = Form(25),
    engine: str = Form("sr_gan"),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    orig_size = len(raw_bytes)
    stem = Path(file.filename or "image").stem
    job_id = uuid.uuid4().hex[:10]
    q = max(5, min(95, int(quality)))

    if engine == "sr_gan":
        scale = 2 if min(w, h) >= 64 else 1
        lr_w, lr_h = max(1, w // scale), max(1, h // scale)
        lr_img = img.resize((lr_w, lr_h), Image.BICUBIC) if scale > 1 else img

        webp_buf = io.BytesIO()
        lr_img.save(webp_buf, format="WEBP", quality=q, method=4)
        payload = webp_buf.getvalue()

        meta = {"name": file.filename or "image", "w": w, "h": h, "scale": scale, "orig_bytes": orig_size, "quality": q, "codec": "sr_gan"}
        decoded_lr = Image.open(io.BytesIO(payload)).convert("RGB")
        recon_img = _sr_reconstruct_pil(decoded_lr, w, h) if scale == 2 else decoded_lr
        engine_label = f"AI Super-Resolution (Q={q})"

    elif engine in ("jpeg", "progressive"):
        is_prog = engine == "progressive"
        jpg_buf = io.BytesIO()
        img.save(jpg_buf, format="JPEG", quality=q, progressive=is_prog, optimize=True)
        payload = jpg_buf.getvalue()
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "quality": q, "codec": engine}
        recon_img = Image.open(io.BytesIO(payload)).convert("RGB")
        engine_label = f"Progressive JPEG (Q={q})" if is_prog else f"Standard JPEG (Q={q})"

    elif engine == "huffman":
        payload = huffman_encode(img)
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "codec": "huffman"}
        recon_img = img
        engine_label = "Canonical Huffman (Lossless)"

    elif engine == "arithmetic":
        payload = arithmetic_encode(img)
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "codec": "arithmetic"}
        recon_img = img
        engine_label = "Arithmetic Coding (Lossless)"

    elif engine == "dictionary":
        payload = dictionary_encode(img)
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "codec": "dictionary"}
        recon_img = img
        engine_label = "Dictionary DEFLATE (Lossless)"

    elif engine == "predictive":
        payload = predictive_encode(img)
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "codec": "predictive"}
        recon_img = img
        engine_label = "CALIC / JPEG-LS MED (Lossless)"

    elif engine == "facsimile":
        payload = facsimile_encode(img)
        meta = {"name": file.filename or "image", "w": w, "h": h, "orig_bytes": orig_size, "codec": "facsimile"}
        recon_img = facsimile_decode(payload)
        engine_label = "Facsimile 1-bit RLE"

    else:
        raise HTTPException(status_code=400, detail=f"Unknown engine: {engine}")

    hfcx_bytes = _pack_hfcx(payload, meta)
    psnr_db, ssim_val = _compute_metrics(img, recon_img)

    orig_saved_name = f"{stem}_{job_id}_orig.png"
    img.save(JOBS_DIR / orig_saved_name, format="PNG")

    preview_name = f"{stem}_{job_id}_recon.png"
    recon_img.save(JOBS_DIR / preview_name, format="PNG")

    heatmap_name = f"{stem}_{job_id}_heatmap.png"
    _save_error_heatmap(img, recon_img, JOBS_DIR / heatmap_name)

    jpg_name = f"{stem}_{job_id}.jpg"
    if engine in ("jpeg", "progressive"):
        (JOBS_DIR / jpg_name).write_bytes(payload)
        comp_name = jpg_name
        comp_size = len(payload)
    else:
        comp_name = f"{stem}_{job_id}.hfcx"
        (JOBS_DIR / comp_name).write_bytes(hfcx_bytes)
        comp_size = len(hfcx_bytes)
        recon_img.save(JOBS_DIR / jpg_name, format="JPEG", quality=q, optimize=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "job_id": job_id,
        "engine": engine_label,
        "filename": file.filename,
        "width": w,
        "height": h,
        "original_bytes": orig_size,
        "compressed_bytes": comp_size,
        "saved_bytes": orig_size - comp_size,
        "reduction_percent": round((1.0 - comp_size / orig_size) * 100.0, 2),
        "ratio": round(orig_size / max(comp_size, 1), 2),
        "original_bpp": round((orig_size * 8.0) / (w * h), 3),
        "compressed_bpp": round((comp_size * 8.0) / (w * h), 3),
        "psnr_db": psnr_db,
        "ssim": ssim_val,
        "elapsed_ms": round(elapsed_ms, 1),
        "compressed_filename": comp_name,
        "download_url": f"/jobs/{comp_name}",
        "jpg_filename": jpg_name,
        "jpg_download_url": f"/jobs/{jpg_name}",
        "preview_url": f"/jobs/{preview_name}",
        "heatmap_url": f"/jobs/{heatmap_name}",
        "original_preview_url": f"/jobs/{orig_saved_name}",
    }


@app.post("/api/benchmark")
async def benchmark_all_codecs(
    file: UploadFile = File(...),
    quality: int = Form(25),
):
    """
    Run all Unit I & II syllabus codecs + AI SR-GAN on the uploaded image
    (downscaled to max 256px if larger so pure-Python entropy coders finish in <1.5s)
    and return Rate-Distortion metrics + Shannon entropy histograms.
    """
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        orig_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    # Normalize benchmark canvas to max 256px for sub-second 8-codec comparison
    bw, bh = orig_img.size
    if max(bw, bh) > 256:
        scale_f = 256.0 / max(bw, bh)
        bw, bh = max(64, int(bw * scale_f)), max(64, int(bh * scale_f))
        bench_img = orig_img.resize((bw, bh), Image.BICUBIC)
    else:
        bench_img = orig_img

    ref_buf = io.BytesIO()
    bench_img.save(ref_buf, format="PNG")
    ref_bytes = len(ref_buf.getvalue())
    q = max(5, min(95, int(quality)))
    histograms = _compute_entropy_histograms(bench_img)

    results = []

    def record(key: str, name: str, category: str, lossless: bool, payload_len: int, recon: Image.Image, ms: float):
        psnr, ssim = _compute_metrics(bench_img, recon)
        bpp = round((payload_len * 8.0) / (bw * bh), 3)
        red = round((1.0 - payload_len / ref_bytes) * 100.0, 1)
        results.append(
            {
                "key": key,
                "name": name,
                "category": category,
                "lossless": lossless,
                "compressed_bytes": payload_len,
                "reduction_percent": red,
                "ratio": round(ref_bytes / max(payload_len, 1), 2),
                "bpp": bpp,
                "psnr_db": psnr,
                "ssim": ssim,
                "elapsed_ms": round(ms, 1),
            }
        )

    # 1. AI Super-Resolution (SR-GAN)
    t0 = time.perf_counter()
    lr = bench_img.resize((max(1, bw // 2), max(1, bh // 2)), Image.BICUBIC)
    wb = io.BytesIO()
    lr.save(wb, format="WEBP", quality=q, method=4)
    sr_recon = _sr_reconstruct_pil(Image.open(io.BytesIO(wb.getvalue())).convert("RGB"), bw, bh)
    record("sr_gan", f"AI SR-GAN (Q={q})", "AI Innovation", False, len(wb.getvalue()) + 64, sr_recon, (time.perf_counter() - t0) * 1000)

    # 2. Standard JPEG
    t0 = time.perf_counter()
    jb = io.BytesIO()
    bench_img.save(jb, format="JPEG", quality=q, optimize=True)
    record("jpeg", f"JPEG DCT (Q={q})", "Classical (Lossy)", False, len(jb.getvalue()), Image.open(io.BytesIO(jb.getvalue())).convert("RGB"), (time.perf_counter() - t0) * 1000)

    # 3. Progressive JPEG
    t0 = time.perf_counter()
    pb = io.BytesIO()
    bench_img.save(pb, format="JPEG", quality=q, progressive=True, optimize=True)
    record("progressive", f"Progressive JPEG (Q={q})", "Classical (Progressive)", False, len(pb.getvalue()), Image.open(io.BytesIO(pb.getvalue())).convert("RGB"), (time.perf_counter() - t0) * 1000)

    # 4. CALIC / JPEG-LS Predictive
    t0 = time.perf_counter()
    pred_bytes = predictive_encode(bench_img)
    record("predictive", "CALIC / JPEG-LS MED", "Predictive (Lossless)", True, len(pred_bytes), bench_img, (time.perf_counter() - t0) * 1000)

    # 5. Canonical Huffman
    t0 = time.perf_counter()
    huff_bytes = huffman_encode(bench_img)
    record("huffman", "Huffman Coding", "Entropy (Lossless)", True, len(huff_bytes), bench_img, (time.perf_counter() - t0) * 1000)

    # 6. Arithmetic Coding
    t0 = time.perf_counter()
    arith_bytes = arithmetic_encode(bench_img)
    record("arithmetic", "Arithmetic Coding", "Entropy (Lossless)", True, len(arith_bytes), bench_img, (time.perf_counter() - t0) * 1000)

    # 7. Dictionary DEFLATE
    t0 = time.perf_counter()
    dict_bytes = dictionary_encode(bench_img)
    record("dictionary", "Dictionary (DEFLATE)", "Dictionary (Lossless)", True, len(dict_bytes), bench_img, (time.perf_counter() - t0) * 1000)

    # 8. Facsimile 1-bit RLE
    t0 = time.perf_counter()
    fax_bytes = facsimile_encode(bench_img)
    record("facsimile", "Facsimile 1-bit RLE", "Bi-level (Fax RLE)", False, len(fax_bytes), facsimile_decode(fax_bytes), (time.perf_counter() - t0) * 1000)

    sr_model = _get_sr_model()
    sr_params = sum(p.numel() for p in sr_model.parameters())

    return {
        "filename": file.filename,
        "orig_width": orig_img.size[0],
        "orig_height": orig_img.size[1],
        "bench_width": bw,
        "bench_height": bh,
        "reference_png_bytes": ref_bytes,
        "quality": q,
        "sr_params": sr_params,
        "histograms": histograms,
        "results": results,
    }


@app.post("/api/decompress")
async def decompress_image(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    comp_size = len(raw_bytes)
    stem = Path(file.filename or "compressed").stem
    job_id = uuid.uuid4().hex[:10]

    if raw_bytes.startswith(HFCX_MAGIC):
        try:
            meta, payload = _unpack_hfcx(raw_bytes)
            codec = meta.get("codec", "sr_gan")
            target_w = meta.get("w")
            target_h = meta.get("h")

            if codec in ("sr_gan", "webp+sr_gan"):
                lr_img = Image.open(io.BytesIO(payload)).convert("RGB")
                scale = int(meta.get("scale", 1))
                recon_img = _sr_reconstruct_pil(lr_img, target_w, target_h) if scale == 2 else lr_img
                dec_label = "2x SR-GAN CNN Reconstructor"
            elif codec in ("jpeg", "progressive"):
                recon_img = Image.open(io.BytesIO(payload)).convert("RGB")
                dec_label = "Progressive JPEG Decoder" if codec == "progressive" else "JPEG Decoder"
            elif codec == "huffman":
                recon_img = huffman_decode(payload)
                dec_label = "Canonical Huffman Decoder"
            elif codec == "arithmetic":
                recon_img = arithmetic_decode(payload)
                dec_label = "Arithmetic Decoder"
            elif codec == "dictionary":
                recon_img = dictionary_decode(payload)
                dec_label = "Dictionary DEFLATE Decoder"
            elif codec == "predictive":
                recon_img = predictive_decode(payload)
                dec_label = "CALIC / JPEG-LS MED Decoder"
            elif codec == "facsimile":
                recon_img = facsimile_decode(payload)
                dec_label = "Facsimile 1-bit RLE Decoder"
            else:
                raise ValueError(f"Unsupported codec in HFCX: {codec}")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode HFCX file: {exc}")

        w, h = recon_img.size
        out_name = f"{stem}_{job_id}_decompressed.png"
        out_path = JOBS_DIR / out_name
        recon_img.save(out_path, format="PNG", optimize=True)
        decomp_size = out_path.stat().st_size
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "job_id": job_id,
            "engine": dec_label,
            "filename": file.filename,
            "width": w,
            "height": h,
            "original_bytes": meta.get("orig_bytes"),
            "compressed_bytes": comp_size,
            "decompressed_bytes": decomp_size,
            "quality": meta.get("quality"),
            "elapsed_ms": round(elapsed_ms, 1),
            "decompressed_filename": out_name,
            "preview_url": f"/jobs/{out_name}",
            "download_url": f"/jobs/{out_name}",
        }

    # Standard compressed image fallback -> 2x SR-GAN CNN reconstruction
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        recon_img = _sr_reconstruct_pil(img)
        w, h = recon_img.size
        out_name = f"{stem}_{job_id}_decompressed.png"
        out_path = JOBS_DIR / out_name
        recon_img.save(out_path, format="PNG")
        decomp_size = out_path.stat().st_size
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": job_id,
            "engine": "2x SR-GAN CNN Reconstructor",
            "filename": file.filename,
            "width": w,
            "height": h,
            "original_bytes": None,
            "compressed_bytes": comp_size,
            "decompressed_bytes": decomp_size,
            "elapsed_ms": round(elapsed_ms, 1),
            "decompressed_filename": out_name,
            "preview_url": f"/jobs/{out_name}",
            "download_url": f"/jobs/{out_name}",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or invalid compressed file: {exc}")
