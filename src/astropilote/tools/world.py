"""Real-world context tools (`geocode`, `weather`) and deterministic multi-night ranking."""

from __future__ import annotations

import atexit
import copy
import json
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from datetime import date, timedelta
from functools import lru_cache

import httpx

from astropilote import __version__
from astropilote.config import PROJECT_ROOT, settings

FIXTURES_PATH = PROJECT_ROOT / "eval" / "fixtures" / "world_fixtures.json"
USER_AGENT = (
    f"AstroPilote/{__version__} (+https://github.com/Waxguillermo/Astropilote; "
    "open-source astronomy & astrophotography session planner)"
)

_COORD_PAIR_RE = re.compile(
    r"^\s*([+-]?\d{1,2}(?:\.\d+)?)\s*°?\s*([NSns])?\s*[,;/\s]+\s*([+-]?\d{1,3}(?:\.\d+)?)\s*°?\s*([EWew])?\s*$"
)

_http_client: httpx.Client | None = None
_http_client_lock = threading.Lock()

_nominatim_lock = threading.Lock()
_last_nominatim_ts: float = 0.0
_NOMINATIM_MIN_INTERVAL_S = 1.05

_WEATHER_TTL_SECONDS = 15.0 * 60.0
_WEATHER_CACHE_MAX_SIZE = 256
_weather_cache: OrderedDict[tuple[float, float, str, int], tuple[float, dict]] = OrderedDict()
_weather_cache_lock = threading.Lock()


def _get_http_client() -> httpx.Client:
    """Return a shared persistent `httpx.Client` with compliant project User-Agent."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        with _http_client_lock:
            if _http_client is None or _http_client.is_closed:
                _http_client = httpx.Client(
                    timeout=10.0,
                    follow_redirects=True,
                    headers={"User-Agent": USER_AGENT},
                )
    return _http_client


def _close_http_client() -> None:
    global _http_client
    with _http_client_lock:
        if _http_client is not None and not _http_client.is_closed:
            try:
                _http_client.close()
            except (httpx.HTTPError, OSError):
                pass
        _http_client = None


atexit.register(_close_http_client)


def _normalize_place_key(raw: str) -> str:
    """Normalize accents, punctuation, and whitespace for resilient location lookup."""
    decomposed = unicodedata.normalize("NFKD", raw)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[-'’_]+", " ", ascii_only.lower())
    cleaned = re.sub(r"\b(?:region|area|departement|department)\b", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_nominatim_query(raw: str) -> str:
    """Normalize query casing and whitespace before `@lru_cache` while keeping country/comma context."""
    return re.sub(r"\s+", " ", raw).strip().lower()


@lru_cache(maxsize=1)
def _load_fixtures() -> dict:
    if FIXTURES_PATH.exists():
        return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    return {"locations": {}, "weather_by_date": {}}


@lru_cache(maxsize=256)
def _nominatim_lookup(normalized_query: str) -> dict | None:
    """Query OpenStreetMap Nominatim with normalized LRU key and strict >= 1.05s rate-limit lock."""
    global _last_nominatim_ts
    with _nominatim_lock:
        now = time.monotonic()
        wait_s = _NOMINATIM_MIN_INTERVAL_S - (now - _last_nominatim_ts)
        if wait_s > 0.0:
            time.sleep(wait_s)
        try:
            resp = _get_http_client().get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": normalized_query,
                    "format": "json",
                    "limit": 1,
                    "accept-language": "en,fr",
                },
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            items = resp.json()
            if items:
                return items[0]
        finally:
            _last_nominatim_ts = time.monotonic()
    return None


def _lookup_fixture_location(raw: str) -> dict | None:
    """Look up `raw` in offline evaluation fixtures (`EVAL_OFFLINE_MODE=true`)."""
    fixtures = _load_fixtures()
    first_segment = raw.split(",")[0].strip()
    norm_key = _normalize_place_key(first_segment)
    locations_map = fixtures.get("locations", {})
    matched = locations_map.get(first_segment.lower()) or locations_map.get(norm_key)
    if matched is None:
        for fk, finfo in locations_map.items():
            if _normalize_place_key(fk) == norm_key:
                matched = finfo
                break
    if matched is None:
        return None
    display = str(matched["name"])
    return {
        "found": True,
        "place_name": display,
        "short_name": display.split(",")[0].strip(),
        "lat": matched["lat"],
        "lon": matched["lon"],
        "elevation_m": matched.get("elevation_m", 100),
        "source": "fixture",
    }


def _resolve_fixture_weather_entry(
    fixtures: dict,
    lat: float,
    lon: float,
    cur_iso: str,
    place_name: str | None = None,
) -> dict | None:
    """Look up offline weather supporting optional `'ville|YYYY-MM-DD'` keys with `'YYYY-MM-DD'` fallback."""
    weather_map: dict[str, dict] = fixtures.get("weather_by_date", {})
    if not weather_map:
        return None

    candidate_cities: list[str] = []
    if place_name:
        seg = place_name.split(",")[0].strip()
        candidate_cities.extend([seg.lower(), _normalize_place_key(seg)])

    for fk, finfo in fixtures.get("locations", {}).items():
        try:
            flat = float(finfo["lat"])
            flon = float(finfo["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if abs(flat - lat) <= 0.15 and abs(flon - lon) <= 0.15:
            short = str(finfo.get("name", "")).split(",")[0].strip()
            candidate_cities.extend(
                [fk.lower(), _normalize_place_key(fk), short.lower(), _normalize_place_key(short)]
            )

    dedup_cities = [c for c in dict.fromkeys(candidate_cities) if c]
    if dedup_cities:
        # 1. Exact or normalized match on "city|YYYY-MM-DD"
        for city in dedup_cities:
            direct = weather_map.get(f"{city}|{cur_iso}")
            if direct is not None:
                return direct
        norm_city_set = {_normalize_place_key(c) for c in dedup_cities}
        for wk, wval in weather_map.items():
            if "|" in wk:
                w_city, w_date = wk.split("|", 1)
                if w_date.strip() == cur_iso and _normalize_place_key(w_city) in norm_city_set:
                    return wval

    # 2. Fallback to date-only key "YYYY-MM-DD"
    return weather_map.get(cur_iso)


def geocode(place_name: str) -> dict:
    """Convert a city, region, landmark, or coordinate string into geographic `(lat, lon)`."""
    raw = place_name.strip()
    if not raw:
        return {"found": False, "place_name": place_name, "message": "Empty location name."}

    coord_m = _COORD_PAIR_RE.match(raw)
    if coord_m:
        lat_v = float(coord_m.group(1))
        lon_v = float(coord_m.group(3))
        if (coord_m.group(2) or "").upper() == "S":
            lat_v = -abs(lat_v)
        if (coord_m.group(4) or "").upper() == "W":
            lon_v = -abs(lon_v)
        if -90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0:
            return {
                "found": True,
                "place_name": f"{lat_v:.4f}, {lon_v:.4f}",
                "short_name": f"{lat_v:.2f}°, {lon_v:.2f}°",
                "lat": round(lat_v, 4),
                "lon": round(lon_v, 4),
                "source": "coordinates",
            }

    if settings.eval_offline_mode:
        offline_hit = _lookup_fixture_location(raw)
        if offline_hit is not None:
            return offline_hit
        return {
            "found": False,
            "place_name": place_name,
            "message": f"Location '{place_name}' not found in offline evaluation fixtures.",
        }

    norm_query = _normalize_nominatim_query(raw)
    try:
        top = _nominatim_lookup(norm_query)
        if top:
            display = str(top.get("display_name", place_name))
            short_label = str(top.get("name") or display.split(",")[0]).strip()
            return {
                "found": True,
                "place_name": display,
                "short_name": short_label,
                "lat": round(float(top["lat"]), 4),
                "lon": round(float(top["lon"]), 4),
                "source": "nominatim",
            }
    except (httpx.HTTPError, OSError, ValueError, KeyError):
        fallback_hit = _lookup_fixture_location(raw)
        if fallback_hit is not None:
            return {**fallback_hit, "source": "fixture_fallback"}
        return {
            "found": False,
            "place_name": place_name,
            "message": "Geocoding service temporarily unavailable.",
        }

    return {"found": False, "place_name": place_name, "message": "Location not found."}


def _summarize_single_night_hourly(
    d: date,
    times: list[str],
    clouds: list[float | None],
    precips: list[float | None],
    winds: list[float | None],
    humidities: list[float | None],
    temperatures: list[float | None] | None = None,
    dew_points: list[float | None] | None = None,
    clouds_low: list[float | None] | None = None,
    clouds_mid: list[float | None] | None = None,
    clouds_high: list[float | None] | None = None,
) -> dict:
    """Aggregate Open-Meteo local hourly forecasts across the astronomical night (`20:00` -> `05:00`)."""
    d_iso = d.isoformat()
    next_iso = (d + timedelta(days=1)).isoformat()

    evening_idx: list[int] = []
    late_idx: list[int] = []
    night_slots: list[tuple[str, float, float, float, float]] = []
    temp_vals: list[float] = []
    dew_vals: list[float] = []
    low_vals: list[float] = []
    mid_vals: list[float] = []
    high_vals: list[float] = []

    for idx, ts in enumerate(times):
        if len(ts) < 13:
            continue
        day_part = ts[:10]
        hour_val = int(ts[11:13])
        is_evening = day_part == d_iso and hour_val >= 20
        is_late = day_part == next_iso and hour_val <= 5
        if not (is_evening or is_late):
            continue

        c_val = float(clouds[idx]) if idx < len(clouds) and clouds[idx] is not None else 50.0
        p_val = float(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0.0
        w_val = float(winds[idx]) if idx < len(winds) and winds[idx] is not None else 10.0
        h_val = (
            float(humidities[idx])
            if idx < len(humidities) and humidities[idx] is not None
            else 70.0
        )
        if temperatures and idx < len(temperatures) and temperatures[idx] is not None:
            temp_vals.append(float(temperatures[idx]))
        if dew_points and idx < len(dew_points) and dew_points[idx] is not None:
            dew_vals.append(float(dew_points[idx]))
        if clouds_low and idx < len(clouds_low) and clouds_low[idx] is not None:
            low_vals.append(float(clouds_low[idx]))
        if clouds_mid and idx < len(clouds_mid) and clouds_mid[idx] is not None:
            mid_vals.append(float(clouds_mid[idx]))
        if clouds_high and idx < len(clouds_high) and clouds_high[idx] is not None:
            high_vals.append(float(clouds_high[idx]))

        if is_evening:
            evening_idx.append(len(night_slots))
        else:
            late_idx.append(len(night_slots))
        night_slots.append((ts[11:16], c_val, p_val, w_val, h_val))

    if not night_slots:
        return {
            "available": False,
            "date": d_iso,
            "weekday": d.strftime("%A"),
            "reason": f"No nighttime hourly forecast slots returned for {d_iso}.",
        }

    avg_cloud = int(round(sum(s[1] for s in night_slots) / len(night_slots)))
    eve_cloud = (
        int(round(sum(night_slots[i][1] for i in evening_idx) / len(evening_idx)))
        if evening_idx
        else avg_cloud
    )
    late_cloud = (
        int(round(sum(night_slots[i][1] for i in late_idx) / len(late_idx)))
        if late_idx
        else avg_cloud
    )
    max_precip = int(round(max(s[2] for s in night_slots)))
    avg_wind = round(sum(s[3] for s in night_slots) / len(night_slots), 1)
    avg_hum = int(round(sum(s[4] for s in night_slots) / len(night_slots)))

    avg_temp = round(sum(temp_vals) / len(temp_vals), 1) if temp_vals else None
    avg_dew = round(sum(dew_vals) / len(dew_vals), 1) if dew_vals else None
    dew_margin = (
        round(avg_temp - avg_dew, 1) if (avg_temp is not None and avg_dew is not None) else None
    )
    if dew_margin is None:
        dew_risk: str | None = None
    elif dew_margin <= 2.0:
        dew_risk = "high"
    elif dew_margin <= 4.0:
        dew_risk = "moderate"
    else:
        dew_risk = "low"

    cloud_layers: dict[str, int] | None = None
    if low_vals or mid_vals or high_vals:
        cloud_layers = {
            "low": int(round(sum(low_vals) / len(low_vals))) if low_vals else 0,
            "mid": int(round(sum(mid_vals) / len(mid_vals))) if mid_vals else 0,
            "high": int(round(sum(high_vals) / len(high_vals))) if high_vals else 0,
        }

    clear_slot_hours = [s[0] for s in night_slots if s[1] <= 35.0 and s[2] <= 25.0]
    clear_hours = len(clear_slot_hours)
    if clear_slot_hours:
        end_hr = (int(clear_slot_hours[-1][:2]) + 1) % 24
        best_clear_window: str | None = f"{clear_slot_hours[0]}–{end_hr:02d}:00"
    else:
        best_clear_window = None

    if avg_cloud <= 20 and avg_hum <= 80:
        transparency = "excellent"
    elif avg_cloud <= 40:
        transparency = "good"
    elif avg_cloud <= 65:
        transparency = "moderate"
    else:
        transparency = "poor"

    win_note = f", clearest {best_clear_window}" if best_clear_window else ""
    dew_note = (
        f", temp {avg_temp}°C / dew {avg_dew}°C (margin {dew_margin}°C, {dew_risk} dew risk)"
        if dew_margin is not None
        else ""
    )
    summary = (
        f"{d.strftime('%a %Y-%m-%d')}: {avg_cloud}% night clouds "
        f"(evening {eve_cloud}%, late-night {late_cloud}%, {clear_hours}/{len(night_slots)}h clear{win_note}), "
        f"max precip {max_precip}%, wind {avg_wind} km/h, humidity {avg_hum}%{dew_note}."
    )
    result = {
        "available": True,
        "date": d_iso,
        "weekday": d.strftime("%A"),
        "cloud_cover_pct": avg_cloud,
        "evening_cloud_cover_pct": eve_cloud,
        "late_night_cloud_cover_pct": late_cloud,
        "clear_hours": clear_hours,
        "total_night_hours": len(night_slots),
        "best_clear_window": best_clear_window,
        "max_precip_prob_pct": max_precip,
        "wind_kmh": avg_wind,
        "humidity_pct": avg_hum,
        "transparency": transparency,
        "summary": summary,
        "source": "open-meteo",
    }
    if avg_temp is not None:
        result["temperature_c"] = avg_temp
    if avg_dew is not None:
        result["dew_point_c"] = avg_dew
    if dew_margin is not None:
        result["dew_margin_c"] = dew_margin
        result["dew_risk"] = dew_risk
    if cloud_layers is not None:
        result["cloud_layers_pct"] = cloud_layers
    return result


def weather(
    lat: float,
    lon: float,
    obs_date: str,
    days: int = 1,
    place_name: str | None = None,
) -> dict:
    """Fetch hourly nighttime cloud cover and observing conditions for `(lat, lon)` over `days` nights."""
    clean_date = obs_date.strip()[:10]
    span = max(1, min(int(days or 1), settings.max_forecast_days))

    try:
        start_d = date.fromisoformat(clean_date)
        ref_today = settings.get_reference_date()
        delta_days = (start_d - ref_today).days
        if delta_days > settings.max_forecast_days:
            return {
                "available": False,
                "date": clean_date,
                "reason": (
                    f"Date {clean_date} is {delta_days} days in the future. "
                    f"Weather forecasts are only reliable up to {settings.max_forecast_days} days ahead."
                ),
            }
    except ValueError:
        return {"available": False, "date": obs_date, "reason": "Invalid date format."}

    max_allowed_end = ref_today + timedelta(days=settings.max_forecast_days)
    end_d = min(start_d + timedelta(days=span - 1), max_allowed_end)
    effective_span = max(1, (end_d - start_d).days + 1)

    if settings.eval_offline_mode:
        fixtures = _load_fixtures()
        daily_offline = []
        for offset in range(effective_span):
            cur_d = start_d + timedelta(days=offset)
            cur_iso = cur_d.isoformat()
            fix_w = _resolve_fixture_weather_entry(
                fixtures=fixtures,
                lat=lat,
                lon=lon,
                cur_iso=cur_iso,
                place_name=place_name,
            )
            if fix_w:
                daily_offline.append(
                    {
                        "available": True,
                        "date": cur_iso,
                        "weekday": cur_d.strftime("%A"),
                        "lat": lat,
                        "lon": lon,
                        **fix_w,
                        "source": "fixture",
                    }
                )
            else:
                daily_offline.append(
                    {
                        "available": True,
                        "date": cur_iso,
                        "weekday": cur_d.strftime("%A"),
                        "lat": lat,
                        "lon": lon,
                        "cloud_cover_pct": 15,
                        "clear_hours": 8,
                        "total_night_hours": 10,
                        "seeing_arcsec": 1.9,
                        "transparency": "good",
                        "summary": "Simulated clear sky (15% cloud cover) in offline evaluation mode.",
                        "source": "offline_default",
                    }
                )
        if effective_span == 1:
            return daily_offline[0]
        return {
            **daily_offline[0],
            "days": effective_span,
            "end_date": end_d.isoformat(),
            "daily_forecasts": daily_offline,
        }

    cache_key = (round(float(lat), 3), round(float(lon), 3), start_d.isoformat(), effective_span)
    now_mono = time.monotonic()
    with _weather_cache_lock:
        cached_item = _weather_cache.get(cache_key)
        if cached_item is not None and (now_mono - cached_item[0]) < _WEATHER_TTL_SECONDS:
            _weather_cache.move_to_end(cache_key)
            hit = copy.deepcopy(cached_item[1])
            hit["lat"] = lat
            hit["lon"] = lon
            return hit

    fetch_end_d = min(end_d + timedelta(days=1), ref_today + timedelta(days=15))
    try:
        resp = _get_http_client().get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": (
                    "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
                    "precipitation_probability,wind_speed_10m,relative_humidity_2m,"
                    "temperature_2m,dew_point_2m"
                ),
                "timezone": "auto",
                "start_date": start_d.isoformat(),
                "end_date": fetch_end_d.isoformat(),
            },
        )
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times = hourly.get("time", [])
        clouds = hourly.get("cloud_cover", [])
        precips = hourly.get("precipitation_probability", [])
        winds = hourly.get("wind_speed_10m", [])
        humidities = hourly.get("relative_humidity_2m", [])
        temperatures = hourly.get("temperature_2m")
        dew_points = hourly.get("dew_point_2m")
        clouds_low = hourly.get("cloud_cover_low")
        clouds_mid = hourly.get("cloud_cover_mid")
        clouds_high = hourly.get("cloud_cover_high")

        daily_results = []
        for offset in range(effective_span):
            cur_d = start_d + timedelta(days=offset)
            entry = _summarize_single_night_hourly(
                cur_d,
                times,
                clouds,
                precips,
                winds,
                humidities,
                temperatures=temperatures,
                dew_points=dew_points,
                clouds_low=clouds_low,
                clouds_mid=clouds_mid,
                clouds_high=clouds_high,
            )
            entry["lat"] = lat
            entry["lon"] = lon
            daily_results.append(entry)

        if effective_span == 1:
            result = daily_results[0]
        else:
            result = {
                **daily_results[0],
                "days": effective_span,
                "end_date": end_d.isoformat(),
                "daily_forecasts": daily_results,
            }

        with _weather_cache_lock:
            cutoff = time.monotonic() - _WEATHER_TTL_SECONDS
            expired = [k for k, (ts, _) in _weather_cache.items() if ts < cutoff]
            for k in expired:
                _weather_cache.pop(k, None)
            while len(_weather_cache) >= _WEATHER_CACHE_MAX_SIZE:
                _weather_cache.popitem(last=False)
            _weather_cache[cache_key] = (time.monotonic(), copy.deepcopy(result))

        return result
    except (httpx.HTTPError, ValueError, KeyError):
        return {
            "available": False,
            "date": clean_date,
            "lat": lat,
            "lon": lon,
            "reason": "Live meteorological forecast service temporarily unavailable.",
            "source": "error",
        }


def rank_observing_nights(
    daily_nights: list[dict],
    daily_forecasts: list[dict],
) -> list[dict]:
    """Deterministically score and rank multi-day nights combining cloud cover, precipitation, and Moon darkness."""
    weather_by_d = {str(w.get("date")): w for w in daily_forecasts if isinstance(w, dict)}
    ranked: list[dict] = []

    for n_info in daily_nights:
        d_str = str(n_info.get("date", ""))
        w_info = weather_by_d.get(d_str, {})
        w_avail = bool(w_info.get("available"))
        clouds = int(w_info.get("cloud_cover_pct", 50)) if w_avail else None
        clear_h = int(w_info.get("clear_hours", 0)) if w_avail else None
        max_precip = int(w_info.get("max_precip_prob_pct", 0)) if w_avail else 0

        moon_pct = int(n_info.get("moon_illumination_pct", 50))
        moonless_h = float(n_info.get("moonless_dark_hours", 0.0))
        min_sun_alt = float(n_info.get("min_sun_altitude_deg", -25.0))

        if min_sun_alt > -12.0:
            total_score = 0.0
            rating = (
                "Midnight Sun (No Night)"
                if min_sun_alt > -0.833
                else "Bright Twilight (No Dark Window)"
            )
        elif w_avail and clouds is not None:
            cloud_base = max(0.0, 100.0 - float(clouds))
            clear_bonus = min(15.0, float(clear_h or 0) * 1.8)
            rain_pen = max(0.0, (float(max_precip) - 25.0) * 0.45)
            clarity_score = max(0.0, min(100.0, 0.85 * cloud_base + clear_bonus - rain_pen))
            lunar_bonus = min(12.0, moonless_h * 2.0) + (100.0 - float(moon_pct)) * 0.08
            total_score = round(
                min(100.0, clarity_score * 0.82 + lunar_bonus * (clarity_score / 100.0)),
                1,
            )
            if clouds <= 25 and max_precip <= 20:
                rating = (
                    "Excellent (Clear & Dark)"
                    if moon_pct <= 45
                    else "Good (Clear Sky, Bright Moon)"
                )
            elif clouds <= 48 and (clear_h or 0) >= 3:
                rating = "Fair (Partly Clear Windows)"
            else:
                rating = "Poor (Mostly Cloudy / Rain Risk)"
        else:
            total_score = round(min(100.0, moonless_h * 8.0 + (100.0 - float(moon_pct)) * 0.5), 1)
            rating = "Dark Moon Window" if moon_pct <= 45 else "Bright Moon"

        if min_sun_alt > -12.0:
            recommended_focus = "Deep-sky observation impossible (Sun remains above -12° all night)"
        elif moon_pct <= 40 or moonless_h >= 3.5:
            recommended_focus = "Galaxies, faint nebulae & Milky Way (dark sky)"
        else:
            recommended_focus = "Bright star clusters, double stars, planetary & Hα/OIII narrowband nebulae (bright Moon)"

        ranked.append(
            {
                "date": d_str,
                "weekday": n_info.get("weekday", ""),
                "observability_score": total_score,
                "rating": rating,
                "weather_available": w_avail,
                "cloud_cover_pct": clouds,
                "evening_cloud_cover_pct": w_info.get("evening_cloud_cover_pct"),
                "late_night_cloud_cover_pct": w_info.get("late_night_cloud_cover_pct"),
                "clear_hours": clear_h,
                "best_clear_window": w_info.get("best_clear_window"),
                "max_precip_prob_pct": w_info.get("max_precip_prob_pct"),
                "wind_kmh": w_info.get("wind_kmh"),
                "astronomical_dark_start": n_info.get("astronomical_dark_start"),
                "astronomical_dark_end": n_info.get("astronomical_dark_end"),
                "observing_window_start": n_info.get("observing_window_start"),
                "observing_window_end": n_info.get("observing_window_end"),
                "twilight_note": n_info.get("twilight_note"),
                "tz_label": n_info.get("tz_label", "UTC"),
                "moon_illumination_pct": moon_pct,
                "moon_phase_name": n_info.get("moon_phase_name", ""),
                "moon_rise_local": n_info.get("moon_rise_local"),
                "moon_set_local": n_info.get("moon_set_local"),
                "moonless_dark_hours": moonless_h,
                "recommended_focus": recommended_focus,
            }
        )

    ranked.sort(key=lambda item: float(item["observability_score"]), reverse=True)
    for idx, entry in enumerate(ranked, start=1):
        entry["rank"] = idx
    return ranked
