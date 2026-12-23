import io
import json
import math
import os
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
from PIL import Image

from src.dl_reconstructor import SRGeneratorCNN

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASSETS_DIR = BASE_DIR / "assets"
JOBS_DIR = BASE_DIR / "data" / "jobs"
CKPT_DIR = BASE_DIR / "checkpoints"
SR_CKPT_PATH = CKPT_DIR / "sr_gan_reconstructor.pt"

JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Lightweight container header for low-bitrate compressed artifacts:
# Magic (4B: b"HFCX") + metadata length (4B uint32) + JSON metadata + payload bytes
HFCX_MAGIC = b"HFCX"

app = FastAPI(title="HiFiC Studio — Low-Bitrate Deep Learning Image Compression")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
app.mount("/jobs", StaticFiles(directory=str(JOBS_DIR)), name="jobs")

_hific_cache = {"ckpt": None, "model": None}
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


def _compute_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse < 1e-10:
        return 99.0
    return round(20.0 * math.log10(255.0 / math.sqrt(mse)), 2)


def _list_hific_checkpoints():
    if not CKPT_DIR.exists():
        return []
    return [str(p) for p in sorted(CKPT_DIR.glob("*.pt")) if p.name != SR_CKPT_PATH.name]


def _get_hific_model(ckpt_path: str):
    if _hific_cache["ckpt"] == ckpt_path and _hific_cache["model"] is not None:
        return _hific_cache["model"]
    import compress as hific_compress

    model, _ = hific_compress.prepare_model(ckpt_path, str(JOBS_DIR))
    _hific_cache["ckpt"] = ckpt_path
    _hific_cache["model"] = model
    return model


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
        "hific_checkpoints": _list_hific_checkpoints(),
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
    ckpt_path: Optional[str] = Form(None),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    orig_size = len(raw_bytes)
    stem = Path(file.filename or "image").stem
    job_id = uuid.uuid4().hex[:10]

    if engine == "hific":
        if not ckpt_path:
            ckpts = _list_hific_checkpoints()
            if not ckpts:
                raise HTTPException(
                    status_code=400,
                    detail="No full HiFiC .pt checkpoint found in checkpoints/. Use Low-Bitrate CNN+SR-GAN mode or add a HiFiC .pt checkpoint.",
                )
            ckpt_path = ckpts[0]
        if not os.path.exists(ckpt_path):
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {ckpt_path}")

        import torchvision
        from torchvision import transforms
        from src.compression import compression_utils

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
        tensor = transforms.ToTensor()(img).unsqueeze(0)
        model = _get_hific_model(ckpt_path)
        with torch.no_grad():
            compressed_output = model.compress(tensor)
            recon = model.decompress(compressed_output)

        hfc_name = f"{stem}_{job_id}.hfc"
        hfc_path = JOBS_DIR / hfc_name
        actual_bpp, _ = compression_utils.save_compressed_format(compressed_output, out_path=str(hfc_path))
        comp_size = hfc_path.stat().st_size

        preview_name = f"{stem}_{job_id}_preview.png"
        preview_path = JOBS_DIR / preview_name
        torchvision.utils.save_image(recon[0], str(preview_path), normalize=True)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": job_id,
            "engine": "HiFiC Full GAN",
            "filename": file.filename,
            "width": w,
            "height": h,
            "original_bytes": orig_size,
            "compressed_bytes": comp_size,
            "saved_bytes": orig_size - comp_size,
            "reduction_percent": round((1.0 - comp_size / orig_size) * 100.0, 2),
            "ratio": round(orig_size / max(comp_size, 1), 2),
            "original_bpp": round((orig_size * 8.0) / (w * h), 3),
            "compressed_bpp": round(float(actual_bpp), 3),
            "psnr_db": None,
            "elapsed_ms": round(elapsed_ms, 1),
            "compressed_filename": hfc_name,
            "download_url": f"/jobs/{hfc_name}",
            "preview_url": f"/jobs/{preview_name}",
            "original_preview_url": None,
        }

    # Low-Bitrate + CNN/GAN 2x Super-Resolution Pipeline
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    q = max(5, min(95, int(quality)))
    scale = 2 if min(w, h) >= 64 else 1
    lr_w, lr_h = max(1, w // scale), max(1, h // scale)
    lr_img = img.resize((lr_w, lr_h), Image.BICUBIC) if scale > 1 else img

    webp_buf = io.BytesIO()
    lr_img.save(webp_buf, format="WEBP", quality=q, method=4)
    webp_bytes = webp_buf.getvalue()

    meta = {
        "name": file.filename or "image",
        "w": w,
        "h": h,
        "scale": scale,
        "orig_bytes": orig_size,
        "quality": q,
        "codec": "webp+sr_gan",
    }
    hfcx_bytes = _pack_hfcx(webp_bytes, meta)

    # Reconstruct full-resolution image via PyTorch SR-GAN CNN
    decoded_lr = Image.open(io.BytesIO(webp_bytes)).convert("RGB")
    recon_img = _sr_reconstruct_pil(decoded_lr, w, h) if scale == 2 else decoded_lr
    psnr_db = _compute_psnr(img, recon_img)

    orig_saved_name = f"{stem}_{job_id}_orig.png"
    img.save(JOBS_DIR / orig_saved_name, format="PNG")

    comp_name = f"{stem}_{job_id}.hfcx"
    (JOBS_DIR / comp_name).write_bytes(hfcx_bytes)

    preview_name = f"{stem}_{job_id}_recon.png"
    recon_img.save(JOBS_DIR / preview_name, format="PNG")

    comp_size = len(hfcx_bytes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "job_id": job_id,
        "engine": f"Low-Bitrate + 2x SR-GAN CNN (Q={q})",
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
        "elapsed_ms": round(elapsed_ms, 1),
        "compressed_filename": comp_name,
        "download_url": f"/jobs/{comp_name}",
        "preview_url": f"/jobs/{preview_name}",
        "original_preview_url": f"/jobs/{orig_saved_name}",
    }


@app.post("/api/decompress")
async def decompress_image(
    file: UploadFile = File(...),
    ckpt_path: Optional[str] = Form(None),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    comp_size = len(raw_bytes)
    stem = Path(file.filename or "compressed").stem
    job_id = uuid.uuid4().hex[:10]

    # Case 1: Low-bitrate .hfcx container -> CNN/GAN 2x Super-Resolution reconstruction
    if raw_bytes.startswith(HFCX_MAGIC):
        try:
            meta, payload = _unpack_hfcx(raw_bytes)
            lr_img = Image.open(io.BytesIO(payload)).convert("RGB")
            scale = int(meta.get("scale", 1))
            target_w = meta.get("w")
            target_h = meta.get("h")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode HFCX file: {exc}")

        recon_img = _sr_reconstruct_pil(lr_img, target_w, target_h) if scale == 2 else lr_img
        w, h = recon_img.size

        out_name = f"{stem}_{job_id}_decompressed.png"
        out_path = JOBS_DIR / out_name
        recon_img.save(out_path, format="PNG", optimize=True)
        decomp_size = out_path.stat().st_size
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "job_id": job_id,
            "engine": "2x SR-GAN CNN Reconstructor" if scale == 2 else "HFCX Decoder",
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

    # Case 2: Full HiFiC .hfc binary bitstream
    if (file.filename or "").lower().endswith(".hfc"):
        if not ckpt_path:
            ckpts = _list_hific_checkpoints()
            if not ckpts:
                raise HTTPException(
                    status_code=400,
                    detail="Decoding .hfc bitstreams requires a full HiFiC .pt checkpoint in checkpoints/.",
                )
            ckpt_path = ckpts[0]

        import torchvision
        from src.compression import compression_utils

        tmp_hfc = JOBS_DIR / f"{stem}_{job_id}.hfc"
        tmp_hfc.write_bytes(raw_bytes)
        model = _get_hific_model(ckpt_path)
        compressed_output = compression_utils.load_compressed_format(str(tmp_hfc))
        with torch.no_grad():
            recon = model.decompress(compressed_output)

        out_name = f"{stem}_{job_id}_decompressed.png"
        out_path = JOBS_DIR / out_name
        torchvision.utils.save_image(recon[0], str(out_path), normalize=True)
        with Image.open(out_path) as im:
            w, h = im.size
        decomp_size = out_path.stat().st_size
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "job_id": job_id,
            "engine": "HiFiC Full GAN Decoder",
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

    # Case 3: Standard compressed image -> 2x SR-GAN CNN reconstruction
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
