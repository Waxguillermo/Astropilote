"""Integration tests for the AstroPilote FastAPI backend, security guards, and Web UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from astropilote.app.main import app

client = TestClient(app)


def test_health_and_static_index() -> None:
    """Verify `/api/health`, local-first default, full OpenNGC count, and `/` HTML delivery."""
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    payload = r_health.json()
    assert payload["status"] == "ok"
    assert payload["corpus_documents"] == 567
    assert payload["indexed_chunks"] >= 2000
    assert payload["openngc_objects"] >= 10000
    assert payload["sqlite_fts5_ready"] is True
    assert "solvers" in payload
    assert payload["llm"]["configured_mode"] == "local"
    assert "Content-Security-Policy" in r_health.headers

    r_index = client.get("/")
    assert r_index.status_code == 200
    html = r_index.text
    assert "Astro" in html and "Pilote" in html
    assert "Sky Vision" in html
    assert "<dialog" in html


def test_presets_and_catalog_endpoints() -> None:
    """Verify `/api/presets`, `/api/vision/presets`, `/api/catalog/{object_id}`, and full OpenNGC lookup."""
    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    data = r_presets.json()
    assert len(data["presets"]) >= 4
    assert len(data["vision_presets"]) >= 4
    assert len(data["equipment_presets"]) >= 5

    r_eq_presets = client.get("/api/equipment/presets")
    assert r_eq_presets.status_code == 200
    presets = r_eq_presets.json()["presets"]
    c8_preset = next(p for p in presets if p["preset_id"] == "sct_c8_1280")
    assert c8_preset["sensor_format"] == "1-inch-square"

    r_vis_presets = client.get("/api/vision/presets")
    assert r_vis_presets.status_code == 200
    assert len(r_vis_presets.json()["presets"]) >= 4
    assert "solvers" in r_vis_presets.json()

    r_obj = client.get(
        "/api/catalog/M031?focal_length_mm=135&aperture_mm=67.5&sensor_format=full-frame&mount_type=star_tracker"
    )
    assert r_obj.status_code == 200
    obj = r_obj.json()
    assert obj["doc_id"] == "M031"
    assert obj["framing_advice"] is not None
    assert obj["shooting_guide"] is not None
    assert obj["shooting_guide"]["camera_settings"]["mount_type"] == "star_tracker"
    assert "Messier" in obj["hierarchy"]
    assert obj["wikipedia_url"] == "https://en.wikipedia.org/wiki/Messier_31"
    assert len(obj["chunks"]) >= 1

    # Full OpenNGC lookup beyond the 567 curated Wikipedia articles
    r_ngc = client.get("/api/catalog/NGC7317")
    assert r_ngc.status_code == 200
    assert r_ngc.json()["doc_id"] == "NGC7317"

    r_corpus = client.get("/api/corpus")
    assert r_corpus.status_code == 200
    corpus = r_corpus.json()
    assert corpus["total_documents"] == 567
    assert corpus["openngc_objects"] >= 10000
    assert len(corpus["documents"]) == 567
    assert corpus["documents"][0]["wikipedia_url"].startswith("https://en.wikipedia.org/wiki/")


def test_ephemeris_planets_and_chat_endpoints() -> None:
    """Verify `/api/ephemeris` (including Solar System planets) and `/api/chat` offline."""
    r_eph = client.post(
        "/api/ephemeris",
        json={
            "place_name": "Fontainebleau",
            "obs_date": "2026-10-17",
            "focal_length_mm": 480.0,
            "aperture_mm": 80.0,
            "object_ids": ["M031", "M013", "Jupiter"],
        },
    )
    assert r_eph.status_code == 200
    eph = r_eph.json()
    assert eph["location"]["source"] == "fixture"
    assert eph["weather"]["source"] == "fixture"
    assert eph["night"]["has_astronomical_darkness"] is True
    assert "visible_planets" in eph["night"]
    assert "M031" in eph["visibility"]["objects"]
    assert "PLANET_JUPITER" in eph["visibility"]["objects"]

    r_chat = client.post(
        "/api/chat",
        json={
            "question": "In which constellation is Messier 13 located?",
            "mode": "agent",
            "focal_length_mm": 480.0,
            "aperture_mm": 80.0,
            "equipment_profile": {
                "enabled": True,
                "preset_id": "tele_135_tracker",
                "rig_name": "135mm f/2 Telephoto + Full-Frame",
                "telescope_or_lens": "Samyang 135mm f/2",
                "focal_length_mm": 135.0,
                "aperture_mm": 67.5,
                "camera_model": "Sony A7 III",
                "sensor_format": "full-frame",
                "mount_type": "star_tracker",
                "has_autoguiding": False,
                "filters": ["uv_ir_cut"],
                "bortle_class": 4,
            },
        },
    )
    assert r_chat.status_code == 200
    chat = r_chat.json()
    assert chat["answer"]["verified"] is True
    assert "M013" in chat["answer"]["sources"]
    assert len(chat["sources_full"]) >= 1
    assert chat["sources_full"][0]["shooting_guide"] is not None
    assert chat["intent"]["mount_type"] == "star_tracker"
    assert chat["intent"]["sensor_format"] == "full-frame"
    assert len(chat["tool_observations"]) >= 1


def test_vision_identify_endpoint() -> None:
    """Verify `/api/vision/identify` executes WCS catalog projection and annotated overlay."""
    r_vis = client.post(
        "/api/vision/identify",
        json={"preset_id": "andromeda_widefield"},
    )
    assert r_vis.status_code == 200
    payload = r_vis.json()
    assert payload["status"] == "ok"
    vis = payload["vision"]
    assert vis["schema_version"] == "1.0"
    assert vis["status"] == "ok"
    found_ids = [o["doc_id"] for o in vis["objects"]]
    assert "M031" in found_ids
    assert "M032" in found_ids
    assert "M110" in found_ids
    assert payload["annotated_image_data_url"].startswith("data:image/png;base64,")
    assert (
        "doc_id,title,object_type,magnitude,x_px,y_px,distance_to_edge_px" in payload["csv_content"]
    )
    assert len(payload["trace_steps"]) == 3
    assert len(payload["sources_full"]) == vis["object_count"]
    assert payload["sources_full"][0]["vision_pixel"] is not None


def test_config_endpoints_block_reverse_proxy_headers() -> None:
    """Configuration write endpoints must reject requests carrying reverse-proxy forwarding headers."""
    r_key = client.post(
        "/api/config/key",
        json={"api_key": "sk-ant-1234567890abcdef"},
        headers={"X-Forwarded-For": "203.0.113.42"},
    )
    assert r_key.status_code == 403

    r_llm = client.post(
        "/api/config/llm",
        json={"ollama_model": "qwen2.5:7b"},
        headers={"Forwarded": "for=203.0.113.42"},
    )
    assert r_llm.status_code == 403


def test_full_openngc_catalog_browse_endpoint() -> None:
    """Verify `/api/catalog` queries the full ~13,372 OpenNGC catalog with search & filters."""
    r_all = client.get("/api/catalog", params={"limit": 10})
    assert r_all.status_code == 200
    data = r_all.json()
    assert data["total_openngc"] >= 10000
    assert data["total"] == data["total_openngc"]
    assert len(data["items"]) == 10

    r_ngc = client.get("/api/catalog", params={"q": "NGC 7000", "category": "NGC"})
    assert r_ngc.status_code == 200
    ngc_data = r_ngc.json()
    assert any(item["doc_id"] == "NGC7000" for item in ngc_data["items"])
