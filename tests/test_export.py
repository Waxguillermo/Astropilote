"""Unit and API tests for field-ready `.ics` calendar, N.I.N.A. `.csv`, and Stellarium `.json` exports."""

from __future__ import annotations

import csv
import io
import json
from datetime import date

from fastapi.testclient import TestClient

from astropilote.app.main import app
from astropilote.export import (
    deg_to_dms,
    deg_to_hms,
    export_plan_csv,
    export_plan_ics,
    export_plan_stellarium,
    safe_download_filename,
)

client = TestClient(app)


def test_coordinate_formatters_for_nina_and_telescopius() -> None:
    assert deg_to_hms(10.6847) == "00h 42m 44.3s"
    assert deg_to_dms(41.2687) == "+41° 16' 07\""
    assert deg_to_dms(-5.3911) == "-05° 23' 28\""
    assert deg_to_hms(359.9999) == "00h 00m 00.0s"


def test_safe_download_filename_strips_header_injection() -> None:
    name = safe_download_filename('plan"; filename="evil\r\n', ".ics")
    assert '"' not in name
    assert "\r" not in name
    assert "\n" not in name
    assert name.endswith(".ics")


def test_export_plan_csv_enriches_catalog_coordinates_and_sanitizes_formulas() -> None:
    rows = export_plan_csv(
        [
            {
                "object_id": "M031",
                "name": "Andromeda Galaxy",
                "start": "=1+1",
                "end": "",
                "altitude_deg": 78.4,
                "direction": "SE",
                "imaging_notes": "=CMD|'/C calc'!A0",
            },
            {
                "object_id": "M042",
                "name": "Orion Nebula",
                "start": "23:30",
                "end": "01:30",
                "altitude_deg": 39.2,
                "direction": "S",
                "imaging_notes": "Use 30s core + 180s HDR subs",
            },
        ]
    )
    parsed = list(csv.DictReader(io.StringIO(rows)))
    assert len(parsed) == 2
    assert parsed[0]["Catalog ID"] == "M031"
    assert parsed[0]["RA"].startswith("00h 42m")
    assert parsed[0]["Dec"].startswith("+41° 16'")
    assert parsed[0]["Constellation"] == "AND"
    assert parsed[0]["Window"].startswith("'=")
    assert parsed[0]["Notes"].startswith("'=")
    assert parsed[1]["Catalog ID"] == "M042"
    assert parsed[1]["Window"] == "23:30-01:30"
    assert parsed[1]["Dec"].startswith("-05° 23'")


def test_export_endpoints_tolerate_malformed_night_weather() -> None:
    r_weird = client.post(
        "/api/export/session",
        json={
            "format": "ics",
            "obs_date": "2026-11-17",
            "night": {"timezone": 123, "moon_illumination_pct": "unknown"},
            "weather": {"available": True, "cloud_cover_pct": "NaN"},
            "plan": [],
        },
    )
    assert r_weird.status_code == 200
    assert "BEGIN:VCALENDAR" in r_weird.text


def test_export_plan_ics_handles_midnight_rollover_and_rfc5545_escaping() -> None:
    ics = export_plan_ics(
        [
            {
                "object_id": "M042",
                "name": "Orion Nebula; Core, Trap",
                "start": "23:30",
                "end": "01:30",
                "altitude_deg": 39.0,
                "direction": "S",
                "imaging_notes": "Dual-band filter, 120s subs",
            }
        ],
        obs_date=date(2026, 11, 17),
        location_name="Denver, CO",
        tz_name="Europe/Paris",
        night={"moon_illumination_pct": 18.0},
        weather={"available": True, "cloud_cover_pct": 10.0},
    )
    assert "\r\n" in ics
    assert ics.startswith("BEGIN:VCALENDAR\r\n")
    assert ics.endswith("END:VCALENDAR\r\n")
    assert "DTSTART:20261117T223000Z" in ics
    assert "DTEND:20261118T003000Z" in ics
    assert r"SUMMARY:Observe Orion Nebula\; Core\, Trap (M042)" in ics
    assert r"LOCATION:Denver\, CO" in ics
    assert "Moon: 18%" in ics
    assert "Clouds: 10%" in ics


def test_export_plan_stellarium_formats_v2_observing_list() -> None:
    raw = export_plan_stellarium(
        [{"object_id": "M031", "name": "Andromeda Galaxy", "imaging_notes": "Wide-field APO"}],
        obs_date=date(2026, 11, 17),
        location_name="Denver, CO",
    )
    parsed = json.loads(raw)
    assert parsed["version"] == "2.0"
    lists = list(parsed["lists"].values())
    assert len(lists) == 1
    obj = lists[0]["objects"][0]
    assert obj["designation"] == "M031"
    assert obj["ra"].startswith("00h 42m")
    assert obj["dec"].startswith("+41° 16'")


def test_export_api_endpoints_return_downloadable_ics_csv_and_stellarium() -> None:
    payload = {
        "format": "csv",
        "obs_date": "2026-11-17",
        "location_name": "Denver",
        "timezone": "America/Denver",
        "plan": [
            {
                "object_id": "M031",
                "name": "Andromeda Galaxy",
                "start": "21:00",
                "end": "23:00",
                "altitude_deg": 75.0,
                "direction": "SE",
                "imaging_notes": "Wide-field APO",
            }
        ],
    }
    r_csv = client.post("/api/export/session", json=payload)
    assert r_csv.status_code == 200
    assert r_csv.headers["content-type"].startswith("text/csv")
    assert 'filename="astropilote_nina_2026-11-17.csv"' in r_csv.headers["content-disposition"]
    assert "M031" in r_csv.text and "00h 42m" in r_csv.text

    r_ics = client.post("/api/export/session", json={**payload, "format": "ics"})
    assert r_ics.status_code == 200
    assert r_ics.headers["content-type"].startswith("text/calendar")
    assert 'filename="astropilote_session_2026-11-17.ics"' in r_ics.headers["content-disposition"]
    assert "BEGIN:VCALENDAR" in r_ics.text

    r_stel = client.post("/api/export/session", json={**payload, "format": "stellarium"})
    assert r_stel.status_code == 200
    assert r_stel.headers["content-type"].startswith("application/json")
    assert (
        'filename="astropilote_stellarium_2026-11-17.json"' in r_stel.headers["content-disposition"]
    )
    assert '"version": "2.0"' in r_stel.text
