"""Sky Vision routes: blind plate-solving (ASTAP / Astrometry.net) and WCS catalog overlay."""

from __future__ import annotations

import base64
import binascii
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from astropilote.app.routers.catalog import serialize_catalog_source
from astropilote.app.security import enforce_rate_limit
from astropilote.config import settings

router = APIRouter(tags=["vision"])

_ALLOWED_VISION_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".fits", ".fit"})


class VisionIdentifyRequest(BaseModel):
    """Request body for `/api/vision/identify`."""

    preset_id: str | None = Field(default=None, max_length=100)
    image_base64: str | None = Field(default=None, max_length=25_000_000)
    filename: str | None = Field(default="sky_capture.png", max_length=255)
    ra_hint_deg: float | None = Field(default=None)
    dec_hint_deg: float | None = Field(default=None)
    focal_length_mm: float | None = Field(default=None)
    sensor_width_mm: float | None = Field(default=None)
    field_width_deg: float | None = Field(default=None)
    pixel_scale_arcsec: float | None = Field(default=None)
    telescope: str | None = Field(default=None, max_length=200)
    camera: str | None = Field(default=None, max_length=200)
    exposure_seconds: float | None = Field(default=None)
    trust_fits_wcs: bool = Field(default=False)


@router.get("/api/vision/presets")
async def api_vision_presets() -> dict[str, Any]:
    """Return demo sky presets and detected local/cloud plate-solving capabilities."""
    from astropilote.vision.service import VISION_PRESETS
    from astropilote.vision.solvers import detect_available_solvers

    return {
        "presets": VISION_PRESETS,
        "solvers": detect_available_solvers(),
    }


@router.post("/api/vision/identify")
def api_vision_identify(req: VisionIdentifyRequest, request: Request) -> dict[str, Any]:
    """Identify catalog objects inside an uploaded sky photo (blind solve or manual framing)."""
    enforce_rate_limit(request, bucket="vision")
    from astropilote.vision.service import (
        PhotoError,
        PhotoMetadata,
        get_or_create_preset_image,
        run_vision_pipeline,
    )

    max_upload_bytes = max(1, int(settings.vision_max_upload_mb)) * 1024 * 1024

    try:
        if req.preset_id:
            preset, img_path = get_or_create_preset_image(req.preset_id)
            ra_hint = req.ra_hint_deg if req.ra_hint_deg is not None else preset["ra_hint_deg"]
            dec_hint = req.dec_hint_deg if req.dec_hint_deg is not None else preset["dec_hint_deg"]
            focal = (
                req.focal_length_mm
                if req.focal_length_mm is not None
                else preset["focal_length_mm"]
            )
            sensor_w = (
                req.sensor_width_mm
                if req.sensor_width_mm is not None
                else preset["sensor_width_mm"]
            )
            fov_w = (
                req.field_width_deg
                if req.field_width_deg is not None
                else preset["field_width_deg"]
            )
            meta = PhotoMetadata(
                ra_hint_deg=ra_hint,
                dec_hint_deg=dec_hint,
                focal_length_mm=focal,
                sensor_width_mm=sensor_w,
                field_width_deg=fov_w if req.pixel_scale_arcsec is None else None,
                pixel_scale_arcsec=req.pixel_scale_arcsec,
                telescope=req.telescope or preset.get("telescope"),
                camera=req.camera or preset.get("camera"),
                exposure_seconds=req.exposure_seconds or preset.get("exposure_seconds"),
            )
            out = run_vision_pipeline(
                img_path, meta, trust_fits_wcs=req.trust_fits_wcs, is_preset=True
            )
            preset_meta = preset
        elif req.image_base64:
            raw_b64 = req.image_base64.strip()
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            raw_b64 = "".join(raw_b64.split())
            try:
                img_bytes = base64.b64decode(raw_b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise PhotoError("Invalid base64 image payload.") from exc
            if not img_bytes:
                raise PhotoError("Image file is empty.")
            if len(img_bytes) > max_upload_bytes:
                raise PhotoError(
                    f"Image file exceeds {settings.vision_max_upload_mb} MiB upload limit."
                )

            raw_suffix = Path(req.filename or "").suffix.lower()
            ext = raw_suffix if raw_suffix in _ALLOWED_VISION_SUFFIXES else ".png"

            meta = PhotoMetadata(
                ra_hint_deg=req.ra_hint_deg,
                dec_hint_deg=req.dec_hint_deg,
                focal_length_mm=req.focal_length_mm,
                sensor_width_mm=req.sensor_width_mm,
                field_width_deg=req.field_width_deg if req.pixel_scale_arcsec is None else None,
                pixel_scale_arcsec=req.pixel_scale_arcsec,
                telescope=req.telescope,
                camera=req.camera,
                exposure_seconds=req.exposure_seconds,
            )
            with tempfile.TemporaryDirectory(prefix="astropilote-upload-") as tmp_dir:
                upload_path = Path(tmp_dir) / f"upload{ext}"
                upload_path.write_bytes(img_bytes)
                out = run_vision_pipeline(upload_path, meta, trust_fits_wcs=req.trust_fits_wcs)
            preset_meta = None
        else:
            raise PhotoError("Provide either preset_id or image_base64.")
    except (PhotoError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    res = out["result"]
    focal_for_framing = float(
        res.get("input_metadata", {}).get("focal_length_mm") or req.focal_length_mm or 480.0
    )
    sources_full: list[dict[str, Any]] = []
    for obj in res.get("objects", []):
        src = serialize_catalog_source(
            obj["doc_id"],
            is_cited=True,
            focal_length_mm=focal_for_framing,
            vision_pixel=obj.get("pixel"),
        )
        if src:
            sources_full.append(src)

    return {
        "status": "ok",
        "preset": preset_meta,
        "vision": res,
        "original_image_data_url": out["original_image_data_url"],
        "annotated_image_data_url": out["annotated_image_data_url"],
        "csv_content": out["csv_content"],
        "trace_steps": out["trace_steps"],
        "sources_full": sources_full,
    }
