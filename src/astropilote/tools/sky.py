"""Astronomical ephemeris and visibility tools (`night`, `visibility`, `planets`).

Uses Astropy topocentric coordinates (`get_body`, `AltAz`, `SkyCoord`) with J2000→date precession,
topocentric lunar parallax, Pickering (2002) airmass, and worldwide IANA timezone / DST lookup.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body
from astropy.time import Time

from astropilote.config import settings
from astropilote.optics import angular_separation_deg
from astropilote.tools.catalog import resolve_object_record

COMPASS_DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

SOLAR_SYSTEM_PLANETS: dict[str, dict[str, str]] = {
    "mercury": {"doc_id": "PLANET_MERCURY", "title": "Mercury (Planet)", "object_type": "planet"},
    "venus": {"doc_id": "PLANET_VENUS", "title": "Venus (Planet)", "object_type": "planet"},
    "mars": {"doc_id": "PLANET_MARS", "title": "Mars (Planet)", "object_type": "planet"},
    "jupiter": {"doc_id": "PLANET_JUPITER", "title": "Jupiter (Planet)", "object_type": "planet"},
    "saturn": {"doc_id": "PLANET_SATURN", "title": "Saturn (Planet)", "object_type": "planet"},
    "uranus": {"doc_id": "PLANET_URANUS", "title": "Uranus (Planet)", "object_type": "planet"},
    "neptune": {"doc_id": "PLANET_NEPTUNE", "title": "Neptune (Planet)", "object_type": "planet"},
}

_PLANET_ALIASES: dict[str, str] = {
    "mercury": "mercury",
    "mercure": "mercury",
    "planet_mercury": "mercury",
    "venus": "venus",
    "vénus": "venus",
    "planet_venus": "venus",
    "mars": "mars",
    "planet_mars": "mars",
    "jupiter": "jupiter",
    "planet_jupiter": "jupiter",
    "saturn": "saturn",
    "saturne": "saturn",
    "planet_saturn": "saturn",
    "uranus": "uranus",
    "planet_uranus": "uranus",
    "neptune": "neptune",
    "planet_neptune": "neptune",
}


@lru_cache(maxsize=1)
def _get_timezone_finder():
    """Return a singleton `TimezoneFinder` instance for exact worldwide IANA timezone lookup."""
    from timezonefinder import TimezoneFinder

    return TimezoneFinder(in_memory=True)


def _format_utc_offset(offset_h: float) -> str:
    """Format fractional hour offset (e.g. `+1.0` -> `+1`, `+5.5` -> `+5:30`, `-3.0` -> `-3`)."""
    sign = "+" if offset_h >= 0 else "-"
    total_minutes = int(round(abs(offset_h) * 60.0))
    hh, mm = divmod(total_minutes, 60)
    if mm == 0:
        return f"{sign}{hh}"
    return f"{sign}{hh}:{mm:02d}"


def _resolve_timezone_details(
    lat: float, lon: float, d: date
) -> tuple[float, str, str | None, ZoneInfo | None]:
    """Resolve exact fractional timezone offset, display label, IANA name, and `ZoneInfo`."""
    tz_name: str | None = None
    try:
        tf = _get_timezone_finder()
        tz_name = tf.timezone_at(lat=lat, lng=lon) or tf.certain_timezone_at(lat=lat, lng=lon)
    except Exception:
        tz_name = None

    if tz_name is not None:
        try:
            tz = ZoneInfo(tz_name)
            probe = datetime(d.year, d.month, d.day, 21, 0, tzinfo=tz)
            utcoff = probe.utcoffset()
            if utcoff is not None:
                offset_h = round(utcoff.total_seconds() / 3600.0, 4)
                off_str = _format_utc_offset(offset_h)
                abbr = probe.tzname() or ""
                if abbr and not abbr.startswith(("+", "-")):
                    label = f"{abbr} ({tz_name}, UTC{off_str})"
                else:
                    label = f"{tz_name} (UTC{off_str})"
                return offset_h, label, tz_name, tz
        except ZoneInfoNotFoundError:
            pass

    offset_h = float(round(lon / 15.0))
    off_str = _format_utc_offset(offset_h)
    return offset_h, f"UTC{off_str}", None, None


def _resolve_timezone_info(lat: float, lon: float, d: date) -> tuple[float, str]:
    """Resolve civil timezone offset in hours (`float`) and human-readable label."""
    offset_h, label, _, _ = _resolve_timezone_details(lat, lon, d)
    return offset_h, label


def _local_to_utc_naive(
    t_local_naive: datetime, tz: ZoneInfo | None, fallback_offset_h: float
) -> datetime:
    """Convert a naive local wall-clock datetime to naive UTC, respecting exact DST transitions."""
    if tz is not None:
        aware = t_local_naive.replace(tzinfo=tz)
        return aware.astimezone(UTC).replace(tzinfo=None)
    return t_local_naive - timedelta(hours=fallback_offset_h)


def _compass_from_az(az_deg: float) -> str:
    return COMPASS_DIRS[int(((az_deg + 22.5) % 360.0) // 45)]


def compute_pickering_airmass(alt_deg: float) -> float | None:
    """Compute atmospheric airmass using Pickering (2002), accurate down to low horizon altitudes."""
    if alt_deg <= 0.0:
        return None
    h = max(0.5, float(alt_deg))
    denom = math.sin(math.radians(h + 244.0 / (165.0 + 47.0 * (h**1.1))))
    if denom <= 0:
        return None
    return round(1.0 / denom, 2)


def lst_degrees(dt_utc: datetime, lon_deg: float) -> float:
    """Compute Local Mean Sidereal Time in degrees [0, 360) via Astropy."""
    t = Time(dt_utc.replace(tzinfo=UTC))
    return float(t.sidereal_time("mean", longitude=lon_deg * u.deg).deg) % 360.0


def sun_altitudes_deg(lat_deg: float, lon_deg: float, utc_datetimes: list[datetime]) -> list[float]:
    """Vectorized Astropy topocentric Sun altitudes (deg) for a list of UTC datetimes."""
    if not utc_datetimes:
        return []
    location = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg, height=0 * u.m)
    times = Time([dt.replace(tzinfo=UTC) for dt in utc_datetimes])
    frame = AltAz(
        obstime=times, location=location, pressure=1013.25 * u.hPa, temperature=10 * u.deg_C
    )
    alts = get_body("sun", times, location).transform_to(frame).alt.deg
    return [float(a) for a in np.asarray(alts, dtype=float)]


def moon_radec_at(dt_utc: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float, int]:
    """Compute topocentric Moon `(ra_deg, dec_deg, illum_pct)` via Astropy."""
    location = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg, height=0 * u.m)
    t = Time(dt_utc.replace(tzinfo=UTC))
    sun_c = get_body("sun", t, location)
    moon_c = get_body("moon", t, location)
    illum_pct, _ = _moon_illumination_and_phase(sun_c, moon_c)
    return float(moon_c.ra.deg) % 360.0, float(moon_c.dec.deg), illum_pct


def radec_to_altaz(
    ra_deg: float,
    dec_deg: float,
    lat_deg: float,
    lon_deg: float,
    dt_utc: datetime,
) -> tuple[float, float, str]:
    """Compute topocentric `(altitude_deg, azimuth_deg, compass_dir)` for J2000 `(ra_deg, dec_deg)`."""
    location = EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg, height=0 * u.m)
    obstime = Time(dt_utc.replace(tzinfo=UTC))
    frame = AltAz(
        obstime=obstime, location=location, pressure=1013.25 * u.hPa, temperature=10 * u.deg_C
    )
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    altaz = coord.transform_to(frame)
    alt_deg = round(float(altaz.alt.deg), 1)
    az_deg = round(float(altaz.az.deg) % 360.0, 1)
    return alt_deg, az_deg, _compass_from_az(az_deg)


def _moon_phase_label(elongation_deg: float, illum_pct: int) -> str:
    """Map solar-lunar ecliptic elongation [0, 360) and illumination % to standard lunar phase name."""
    if illum_pct <= 3 or elongation_deg < 12.0 or elongation_deg >= 348.0:
        return "New Moon"
    if illum_pct >= 97 or 168.0 <= elongation_deg <= 192.0:
        return "Full Moon"
    if 78.0 <= elongation_deg <= 102.0:
        return "First Quarter"
    if 258.0 <= elongation_deg <= 282.0:
        return "Last Quarter"
    if elongation_deg < 90.0:
        return "Waxing Crescent"
    if elongation_deg < 180.0:
        return "Waxing Gibbous"
    if elongation_deg < 270.0:
        return "Waning Gibbous"
    return "Waning Crescent"


def _moon_illumination_and_phase(sun_gcrs: SkyCoord, moon_gcrs: SkyCoord) -> tuple[int, str]:
    """Compute exact lunar illumination percentage and phase label from Astropy Sun & Moon coordinates."""
    sep = sun_gcrs.separation(moon_gcrs)
    sun_dist = sun_gcrs.distance
    moon_dist = moon_gcrs.distance
    # Phase angle i via law of sines/atan2 on Earth-Moon-Sun triangle
    phase_angle = np.arctan2(
        sun_dist * np.sin(sep),
        moon_dist - sun_dist * np.cos(sep),
    )
    illum_frac = float((1.0 + np.cos(phase_angle)) / 2.0)
    illum_pct = int(round(max(0.0, min(1.0, illum_frac)) * 100.0))

    # Signed ecliptic longitude difference for waxing vs waning
    sun_ecl_lon = float(sun_gcrs.geocentrictrueecliptic.lon.deg)
    moon_ecl_lon = float(moon_gcrs.geocentrictrueecliptic.lon.deg)
    elongation_deg = (moon_ecl_lon - sun_ecl_lon) % 360.0
    return illum_pct, _moon_phase_label(elongation_deg, illum_pct)


def _compute_visible_planets(
    location: EarthLocation,
    dark_times: Time,
    dark_time_strs: list[str],
) -> list[dict]:
    """Compute peak altitude & observing windows for major Solar System planets across dark slots."""
    if len(dark_time_strs) == 0:
        return []
    frame = AltAz(
        obstime=dark_times, location=location, pressure=1013.25 * u.hPa, temperature=10 * u.deg_C
    )
    results: list[dict] = []
    for name in ("mercury", "venus", "mars", "jupiter", "saturn"):
        body = get_body(name, dark_times, location)
        altaz = body.transform_to(frame)
        alts = np.asarray(altaz.alt.deg, dtype=float)
        azs = np.asarray(altaz.az.deg, dtype=float)
        best_idx = int(np.argmax(alts))
        max_alt = round(float(alts[best_idx]), 1)
        if max_alt < 5.0:
            continue
        best_az = round(float(azs[best_idx]) % 360.0, 1)
        mid_idx = len(dark_time_strs) // 2
        results.append(
            {
                "name": name.capitalize(),
                "doc_id": SOLAR_SYSTEM_PLANETS[name]["doc_id"],
                "observable": max_alt >= 15.0,
                "max_altitude_deg": max_alt,
                "best_time_local": dark_time_strs[best_idx],
                "best_azimuth_deg": best_az,
                "best_direction": _compass_from_az(best_az),
                "ra_deg": round(float(body[mid_idx].ra.deg), 2),
                "dec_deg": round(float(body[mid_idx].dec.deg), 2),
            }
        )
    results.sort(key=lambda p: p["max_altitude_deg"], reverse=True)
    return results


@lru_cache(maxsize=256)
def _compute_night_ephemeris_cached(lat_r: float, lon_r: float, obs_date_iso: str) -> dict:
    """Cached core topocentric Astropy ephemeris keyed on 3-decimal `(lat, lon)` and ISO date."""
    d = date.fromisoformat(obs_date_iso)
    tz_offset_hours, tz_label, tz_name, tz_obj = _resolve_timezone_details(lat_r, lon_r, d)
    location = EarthLocation(lat=lat_r * u.deg, lon=lon_r * u.deg, height=0 * u.m)

    # Vectorized sweep: 15:00 local on day `d` through 09:00 local on `d + 1` in 5-min steps (217 samples)
    start_local = datetime(d.year, d.month, d.day, 15, 0)
    local_dts = [start_local + timedelta(minutes=mins) for mins in range(0, 18 * 60 + 1, 5)]
    time_strs = [dt.strftime("%H:%M") for dt in local_dts]
    utc_dts = [
        _local_to_utc_naive(dt, tz_obj, tz_offset_hours).replace(tzinfo=UTC) for dt in local_dts
    ]

    times = Time(utc_dts)
    altaz_frame = AltAz(
        obstime=times, location=location, pressure=1013.25 * u.hPa, temperature=10 * u.deg_C
    )

    sun_coords = get_body("sun", times, location)
    moon_coords = get_body("moon", times, location)
    sun_alts = np.asarray(sun_coords.transform_to(altaz_frame).alt.deg, dtype=float)
    moon_alts = np.asarray(moon_coords.transform_to(altaz_frame).alt.deg, dtype=float)

    # Midnight (23:30 local) reference for Moon RA/Dec & illumination
    mid_local = datetime(d.year, d.month, d.day, 23, 30)
    mid_utc = _local_to_utc_naive(mid_local, tz_obj, tz_offset_hours).replace(tzinfo=UTC)
    mid_time = Time(mid_utc)
    sun_mid = get_body("sun", mid_time, location)
    moon_mid = get_body("moon", mid_time, location)
    moon_ra_deg = float(moon_mid.ra.deg) % 360.0
    moon_dec_deg = float(moon_mid.dec.deg)
    moon_illum_pct, moon_phase_name = _moon_illumination_and_phase(sun_mid, moon_mid)

    sunset_local: str | None = None
    sunrise_local: str | None = None
    nautical_dark_start: str | None = None
    nautical_dark_end: str | None = None
    last_nautical_local: str | None = None
    dark_start: str | None = None
    dark_end: str | None = None
    last_dark_local: str | None = None
    moon_set: str | None = None
    moon_rise: str | None = None

    min_sun_alt = float(np.min(sun_alts))
    dark_samples = 0
    moonless_dark_samples = 0
    prev_sun_alt: float | None = None
    prev_moon_alt: float | None = None

    # Use apparent horizon -0.266° (solar semi-diameter; atmospheric refraction is already in AltAz!)
    sun_horizon = -0.266
    for idx, t_str in enumerate(time_strs):
        s_alt = float(sun_alts[idx])
        m_alt = float(moon_alts[idx])

        if s_alt <= -12.0:
            if nautical_dark_start is None:
                nautical_dark_start = t_str
            last_nautical_local = t_str

        if s_alt <= -18.0:
            dark_samples += 1
            if dark_start is None:
                dark_start = t_str
            last_dark_local = t_str
            if m_alt <= 0.0 or moon_illum_pct <= 10:
                moonless_dark_samples += 1

        if prev_sun_alt is not None:
            if prev_sun_alt > sun_horizon and s_alt <= sun_horizon and sunset_local is None:
                sunset_local = t_str
            elif (
                prev_sun_alt <= sun_horizon
                and s_alt > sun_horizon
                and (sunset_local is not None or idx > 0)
                and sunrise_local is None
            ):
                sunrise_local = t_str

            if (
                prev_sun_alt <= -12.0
                and s_alt > -12.0
                and nautical_dark_start is not None
                and nautical_dark_end is None
            ):
                nautical_dark_end = t_str

            if (
                prev_sun_alt <= -18.0
                and s_alt > -18.0
                and dark_start is not None
                and dark_end is None
            ):
                dark_end = t_str

        if prev_moon_alt is not None:
            if prev_moon_alt > 0.0 and m_alt <= 0.0 and moon_set is None:
                moon_set = t_str
            elif prev_moon_alt <= 0.0 and m_alt > 0.0 and moon_rise is None:
                moon_rise = t_str

        prev_sun_alt = s_alt
        prev_moon_alt = m_alt

    if nautical_dark_start is not None and nautical_dark_end is None:
        nautical_dark_end = last_nautical_local
    if dark_start is not None and dark_end is None:
        dark_end = last_dark_local

    # Sample every 30 min across dark slots (Sun <= -12°) for bright planet visibility
    dark_30m_indices = [i for i in range(0, len(time_strs), 6) if float(sun_alts[i]) <= -12.0]
    visible_planets: list[dict] = []
    if dark_30m_indices:
        planet_times = times[dark_30m_indices]
        planet_strs = [time_strs[i] for i in dark_30m_indices]
        visible_planets = _compute_visible_planets(location, planet_times, planet_strs)

    has_true_darkness = dark_start is not None and dark_end is not None and min_sun_alt <= -18.0
    dark_hours = round((dark_samples * 5) / 60.0, 1)
    moonless_dark_hours = round((moonless_dark_samples * 5) / 60.0, 1)

    if has_true_darkness:
        twilight_regime = "astronomical_darkness"
        astro_start: str | None = dark_start
        astro_end: str | None = dark_end
        obs_win_start: str | None = nautical_dark_start or dark_start
        obs_win_end: str | None = nautical_dark_end or dark_end
        twilight_note = f"Astronomical darkness from {dark_start} to {dark_end} ({tz_label})."
    elif min_sun_alt > sun_horizon:
        twilight_regime = "midnight_sun"
        astro_start = None
        astro_end = None
        obs_win_start = None
        obs_win_end = None
        twilight_note = (
            "Midnight sun — the Sun remains above the horizon all night; "
            "deep-sky observation is impossible."
        )
    elif min_sun_alt > -6.0:
        twilight_regime = "civil_twilight"
        astro_start = None
        astro_end = None
        obs_win_start = None
        obs_win_end = None
        twilight_note = (
            f"Civil twilight persists all night (Sun only reaches {min_sun_alt:.1f}°, above -6°); "
            "sky stays too bright for deep-sky observation."
        )
    elif min_sun_alt > -12.0:
        twilight_regime = "nautical_twilight"
        astro_start = None
        astro_end = None
        obs_win_start = None
        obs_win_end = None
        twilight_note = (
            f"Nautical twilight persists all night (Sun only reaches {min_sun_alt:.1f}°, above -12°); "
            "no dark sky window for deep-sky observation."
        )
    else:
        twilight_regime = "astronomical_twilight"
        astro_start = nautical_dark_start
        astro_end = nautical_dark_end
        obs_win_start = nautical_dark_start
        obs_win_end = nautical_dark_end
        win_txt = (
            f"{nautical_dark_start} to {nautical_dark_end} ({tz_label})"
            if nautical_dark_start and nautical_dark_end
            else tz_label
        )
        twilight_note = (
            f"Persistent astronomical twilight around solar midnight (Sun reaches {min_sun_alt:.1f}°, "
            f"between -12° and -18°, usable twilight window {win_txt}); no true astronomical darkness, "
            "though planetary, lunar, bright cluster, and narrowband imaging remain possible."
        )

    return {
        "date": d.isoformat(),
        "weekday": d.strftime("%A"),
        "lat": lat_r,
        "lon": lon_r,
        "timezone": tz_name or tz_label,
        "tz_offset_hours": tz_offset_hours,
        "tz_label": tz_label,
        "sunset_local": sunset_local,
        "sunrise_local": sunrise_local,
        "has_astronomical_darkness": has_true_darkness,
        "twilight_regime": twilight_regime,
        "twilight_note": twilight_note,
        "astronomical_dark_start": astro_start,
        "astronomical_dark_end": astro_end,
        "observing_window_start": obs_win_start,
        "observing_window_end": obs_win_end,
        "astronomical_dark_hours": dark_hours,
        "moonless_dark_hours": moonless_dark_hours,
        "min_sun_altitude_deg": round(min_sun_alt, 1),
        "moon_illumination_pct": moon_illum_pct,
        "moon_phase_name": moon_phase_name,
        "moon_ra_deg": round(moon_ra_deg, 2),
        "moon_dec_deg": round(moon_dec_deg, 2),
        "moon_set_local": moon_set,
        "moon_rise_local": moon_rise,
        "visible_planets": visible_planets,
        "summary": twilight_note,
    }


def compute_night_ephemeris(lat: float, lon: float, obs_date_str: str) -> dict:
    """Compute topocentric astronomical darkness window, Moon conditions, and visible planets."""
    cached = _compute_night_ephemeris_cached(
        round(float(lat), 3),
        round(float(lon), 3),
        obs_date_str.strip()[:10],
    )
    return {**cached, "lat": lat, "lon": lon}


compute_night_ephemeris.cache_info = _compute_night_ephemeris_cached.cache_info  # type: ignore[attr-defined]
compute_night_ephemeris.cache_clear = _compute_night_ephemeris_cached.cache_clear  # type: ignore[attr-defined]


def night(lat: float, lon: float, obs_date: str, days: int = 1) -> dict:
    """Calculate astronomical darkness start/end times, Moon phase/rise/set, and planets over 1–14 nights."""
    span = max(1, min(int(days or 1), 14))
    start_d = date.fromisoformat(obs_date.strip()[:10])
    if span == 1:
        return compute_night_ephemeris(lat=lat, lon=lon, obs_date_str=start_d.isoformat())

    daily = [
        compute_night_ephemeris(
            lat=lat,
            lon=lon,
            obs_date_str=(start_d + timedelta(days=offset)).isoformat(),
        )
        for offset in range(span)
    ]
    return {
        **daily[0],
        "days": span,
        "end_date": daily[-1]["date"],
        "daily_nights": daily,
    }


def visibility(
    object_ids: list[str],
    lat: float,
    lon: float,
    obs_date: str,
    focal_length_mm: float | None = None,
) -> dict:
    """Compute topocentric altitude, azimuth, Pickering airmass, and lunar separation every 30 min.

    Supports both deep-sky catalog objects (Messier/Caldwell/NGC/IC) and Solar System planets
    (`Mercury`, `Venus`, `Mars`, `Jupiter`, `Saturn`, `Uranus`, `Neptune`).
    """
    _ = focal_length_mm  # Preserved for backward-compatible tool schema callers
    d = date.fromisoformat(obs_date.strip()[:10])
    night_info = compute_night_ephemeris(lat, lon, obs_date)
    tz_offset, _, _, tz_obj = _resolve_timezone_details(lat, lon, d)
    location = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m)

    # Sample 30-min slots across 16:30..07:30 local, filtered on Sun <= -12.0°
    base_local = datetime(d.year, d.month, d.day, 16, 30)
    cand_local = [base_local + timedelta(minutes=30 * i) for i in range(31)]
    cand_utc = [_local_to_utc_naive(dt, tz_obj, tz_offset).replace(tzinfo=UTC) for dt in cand_local]
    cand_times = Time(cand_utc)
    cand_frame = AltAz(
        obstime=cand_times, location=location, pressure=1013.25 * u.hPa, temperature=10 * u.deg_C
    )
    sun_alts = np.asarray(
        get_body("sun", cand_times, location).transform_to(cand_frame).alt.deg, dtype=float
    )

    dark_indices = [i for i, alt in enumerate(sun_alts) if float(alt) <= -12.0]
    dark_time_strs = [cand_local[i].strftime("%H:%M") for i in dark_indices]
    dark_times = cand_times[dark_indices] if dark_indices else None
    dark_frame = (
        AltAz(
            obstime=dark_times,
            location=location,
            pressure=1013.25 * u.hPa,
            temperature=10 * u.deg_C,
        )
        if dark_times is not None
        else None
    )
    moon_dark = get_body("moon", dark_times, location) if dark_times is not None else None

    moon_ra_deg = float(night_info["moon_ra_deg"])
    moon_dec_deg = float(night_info["moon_dec_deg"])

    objects_report: dict[str, dict] = {}
    unique_raw_ids = list(dict.fromkeys(object_ids))

    for raw_id in unique_raw_ids:
        planet_key = _PLANET_ALIASES.get(raw_id.strip().lower())
        if planet_key is not None:
            pmeta = SOLAR_SYSTEM_PLANETS[planet_key]
            doc_id = pmeta["doc_id"]
            if doc_id in objects_report:
                continue
            if dark_times is None or dark_frame is None or moon_dark is None:
                objects_report[doc_id] = {
                    "found": True,
                    "doc_id": doc_id,
                    "title": pmeta["title"],
                    "object_type": "planet",
                    "constellation": None,
                    "magnitude": None,
                    "size_major_arcmin": None,
                    "narrowband_friendly": False,
                    "observable": False,
                    "max_altitude_deg": -90.0,
                    "moon_separation_deg": None,
                    "best_slot": None,
                    "slots": [],
                    "reason": night_info["twilight_note"],
                }
                continue
            body = get_body(planet_key, dark_times, location)
            altaz = body.transform_to(dark_frame)
            alts = np.asarray(altaz.alt.deg, dtype=float)
            azs = np.asarray(altaz.az.deg, dtype=float)
            seps = np.asarray(body.separation(moon_dark).deg, dtype=float)
            samples: list[dict] = []
            best_slot: dict | None = None
            for idx, time_str in enumerate(dark_time_strs):
                alt_v = round(float(alts[idx]), 1)
                az_v = round(float(azs[idx]) % 360.0, 1)
                slot_entry = {
                    "time": time_str,
                    "altitude_deg": alt_v,
                    "azimuth_deg": az_v,
                    "direction": _compass_from_az(az_v),
                    "airmass": compute_pickering_airmass(alt_v),
                }
                samples.append(slot_entry)
                if best_slot is None or alt_v > best_slot["altitude_deg"]:
                    best_slot = slot_entry
            best_idx = int(np.argmax(alts))
            max_alt = best_slot["altitude_deg"] if best_slot else -90.0
            objects_report[doc_id] = {
                "found": True,
                "doc_id": doc_id,
                "title": pmeta["title"],
                "object_type": "planet",
                "constellation": None,
                "magnitude": None,
                "size_major_arcmin": None,
                "narrowband_friendly": False,
                "observable": max_alt >= settings.min_observable_altitude_deg,
                "max_altitude_deg": max_alt,
                "moon_separation_deg": round(float(seps[best_idx]), 1),
                "best_slot": best_slot,
                "slots": samples,
            }
            continue

        rec = resolve_object_record(raw_id)
        if rec is None:
            objects_report[raw_id] = {
                "found": False,
                "observable": False,
                "reason": f"Object '{raw_id}' not found in catalog.",
            }
            continue

        doc_id = rec["doc_id"]
        if doc_id in objects_report:
            continue

        meta = rec.get("metadata", {})
        ra_deg = meta.get("ra_deg")
        dec_deg = meta.get("dec_deg")
        if ra_deg is None or dec_deg is None:
            objects_report[doc_id] = {
                "found": True,
                "observable": False,
                "reason": "Missing RA/Dec coordinates.",
            }
            continue

        ra_f = float(ra_deg)
        dec_f = float(dec_deg)
        moon_sep = round(angular_separation_deg(ra_f, dec_f, moon_ra_deg, moon_dec_deg), 1)

        if dark_times is None or dark_frame is None or moon_dark is None:
            objects_report[doc_id] = {
                "found": True,
                "doc_id": doc_id,
                "title": rec["title"],
                "object_type": meta.get("object_type"),
                "constellation": meta.get("constellation"),
                "magnitude": meta.get("magnitude"),
                "size_major_arcmin": meta.get("size_major_arcmin"),
                "narrowband_friendly": meta.get("narrowband_friendly", False),
                "observable": False,
                "max_altitude_deg": -90.0,
                "moon_separation_deg": moon_sep,
                "best_slot": None,
                "slots": [],
                "reason": night_info["twilight_note"],
            }
            continue

        target_coord = SkyCoord(ra=ra_f * u.deg, dec=dec_f * u.deg, frame="icrs")
        altaz = target_coord.transform_to(dark_frame)
        alts = np.asarray(altaz.alt.deg, dtype=float)
        azs = np.asarray(altaz.az.deg, dtype=float)
        best_idx = int(np.argmax(alts))
        # Exact Moon separation at the target's peak altitude timestamp
        m_peak = moon_dark[best_idx]
        peak_moon_sep = round(
            angular_separation_deg(ra_f, dec_f, float(m_peak.ra.deg), float(m_peak.dec.deg)),
            1,
        )

        samples = []
        best_slot = None
        for idx, time_str in enumerate(dark_time_strs):
            alt_v = round(float(alts[idx]), 1)
            az_v = round(float(azs[idx]) % 360.0, 1)
            slot_entry = {
                "time": time_str,
                "altitude_deg": alt_v,
                "azimuth_deg": az_v,
                "direction": _compass_from_az(az_v),
                "airmass": compute_pickering_airmass(alt_v),
            }
            samples.append(slot_entry)
            if best_slot is None or alt_v > best_slot["altitude_deg"]:
                best_slot = slot_entry

        max_alt = best_slot["altitude_deg"] if best_slot else -90.0
        observable = max_alt >= settings.min_observable_altitude_deg
        objects_report[doc_id] = {
            "found": True,
            "doc_id": doc_id,
            "title": rec["title"],
            "object_type": meta.get("object_type"),
            "constellation": meta.get("constellation"),
            "magnitude": meta.get("magnitude"),
            "size_major_arcmin": meta.get("size_major_arcmin"),
            "narrowband_friendly": meta.get("narrowband_friendly", False),
            "observable": observable,
            "max_altitude_deg": max_alt,
            "moon_separation_deg": peak_moon_sep,
            "best_slot": best_slot,
            "slots": samples,
        }

    return {
        "date": d.isoformat(),
        "lat": lat,
        "lon": lon,
        "moon_ra_deg": moon_ra_deg,
        "moon_dec_deg": moon_dec_deg,
        "night_window": {
            "dark_start": night_info["astronomical_dark_start"],
            "dark_end": night_info["astronomical_dark_end"],
            "observing_window_start": night_info["observing_window_start"],
            "observing_window_end": night_info["observing_window_end"],
            "has_astronomical_darkness": night_info["has_astronomical_darkness"],
            "twilight_regime": night_info["twilight_regime"],
            "twilight_note": night_info["twilight_note"],
            "moon_illumination_pct": night_info["moon_illumination_pct"],
            "moon_phase_name": night_info["moon_phase_name"],
            "moon_ra_deg": moon_ra_deg,
            "moon_dec_deg": moon_dec_deg,
            "moon_set_local": night_info["moon_set_local"],
            "moon_rise_local": night_info["moon_rise_local"],
            "visible_planets": night_info.get("visible_planets", []),
        },
        "objects": objects_report,
    }
