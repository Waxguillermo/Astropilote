"""Ephemeris preview and field-ready session export routes (`.ics`, N.I.N.A. `.csv`, Stellarium `.json`)."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from astropilote.app.security import enforce_rate_limit
from astropilote.config import settings
from astropilote.export import (
    export_plan_csv,
    export_plan_ics,
    export_plan_stellarium,
    safe_download_filename,
)
from astropilote.tools.sky import compute_night_ephemeris, visibility
from astropilote.tools.world import geocode, weather

router = APIRouter(tags=["ephemeris", "export"])


class EphemerisPreviewRequest(BaseModel):
    """Request body for `/api/ephemeris`."""

    place_name: str = Field(..., min_length=1, max_length=200)
    obs_date: str = Field(default_factory=lambda: settings.get_reference_date().isoformat())
    focal_length_mm: float = 480.0
    aperture_mm: float = 80.0
    object_ids: list[str] = Field(
        default_factory=lambda: ["M031", "M013", "M027", "C014", "M045", "Jupiter"],
        max_length=25,
    )


class ExportPlanItem(BaseModel):
    """One scheduled target inside a session plan export request."""

    object_id: str = Field(default="", max_length=64)
    name: str = Field(default="", max_length=200)
    start: str = Field(default="", max_length=16)
    end: str = Field(default="", max_length=16)
    altitude_deg: float | None = None
    direction: str = Field(default="", max_length=16)
    imaging_notes: str = Field(default="", max_length=500)


class SessionExportRequest(BaseModel):
    """Request body for `/api/export/session`."""

    format: Literal["ics", "csv", "stellarium"] = Field(default="ics")
    obs_date: str | None = Field(default=None, max_length=32)
    location_name: str = Field(default="Observing Site", max_length=200)
    timezone: str | None = Field(default=None, max_length=100)
    night: dict[str, Any] = Field(default_factory=dict)
    weather: dict[str, Any] = Field(default_factory=dict)
    plan: list[ExportPlanItem] = Field(default_factory=list, max_length=30)


@router.post("/api/ephemeris")
def api_ephemeris_preview(req: EphemerisPreviewRequest, request: Request) -> dict[str, Any]:
    """Compute Astropy night twilight window, planets, Open-Meteo weather/dew risk, and altitude curves."""
    enforce_rate_limit(request, bucket="ephemeris")
    geo = geocode(place_name=req.place_name)
    if not geo.get("found"):
        raise HTTPException(
            status_code=404,
            detail=geo.get("message") or f"Location '{req.place_name}' could not be geocoded.",
        )
    lat = float(geo["lat"])
    lon = float(geo["lon"])

    night_info = compute_night_ephemeris(lat=lat, lon=lon, obs_date_str=req.obs_date)
    vis_info = visibility(
        object_ids=req.object_ids,
        lat=lat,
        lon=lon,
        obs_date=req.obs_date,
        focal_length_mm=req.focal_length_mm,
    )
    weather_info = weather(lat=lat, lon=lon, obs_date=req.obs_date)
    return {
        "location": geo,
        "night": night_info,
        "weather": weather_info,
        "visibility": vis_info,
    }


@router.post("/api/export/session")
def api_export_session(req: SessionExportRequest) -> Response:
    """Export a night plan as `.ics` calendar, N.I.N.A./Telescopius `.csv`, or Stellarium `.json`."""
    items = [item.model_dump() for item in req.plan]
    raw_date = req.obs_date or str(req.night.get("date") or "")[:10]
    try:
        obs_d = date.fromisoformat(raw_date) if raw_date else settings.get_reference_date()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid observation date.") from exc

    if req.format == "csv":
        body = export_plan_csv(items)
        filename = safe_download_filename(f"astropilote_nina_{obs_d.isoformat()}", "csv")
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    if req.format == "stellarium":
        body = export_plan_stellarium(
            items,
            obs_date=obs_d,
            location_name=req.location_name,
        )
        filename = safe_download_filename(f"astropilote_stellarium_{obs_d.isoformat()}", "json")
        return Response(
            content=body,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    body = export_plan_ics(
        items,
        obs_date=obs_d,
        location_name=req.location_name,
        tz_name=req.timezone,
        night=req.night,
        weather=req.weather,
    )
    filename = safe_download_filename(f"astropilote_session_{obs_d.isoformat()}", "ics")
    return Response(
        content=body,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
