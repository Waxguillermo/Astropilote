"""Catalog browsing, object inspection, and Wikipedia serialization routes."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import lru_cache
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query

from astropilote.config import settings
from astropilote.ingest.catalog import CALDWELL_TO_OPENNGC, IAU_CONSTELLATIONS
from astropilote.retrieval.hybrid import strip_chunk_header
from astropilote.tools.catalog import (
    get_object,
    get_retriever,
    load_documents_lookup,
    resolve_object_record,
)

router = APIRouter(tags=["catalog"])

_CONSTELLATION_WIKI_MAP: dict[str, str] = {
    f"CON_{code}": wtitle for code, _cname, wtitle, _ra, _dec in IAU_CONSTELLATIONS
}


def resolve_wikipedia_info(rec: dict[str, Any]) -> tuple[str, str]:
    """Return `(wikipedia_page_title, wikipedia_url)` for a catalog document record."""
    doc_id = str(rec.get("doc_id") or "")
    title = str(rec.get("title") or doc_id)
    if doc_id in _CONSTELLATION_WIKI_MAP:
        wpage = _CONSTELLATION_WIKI_MAP[doc_id]
    elif doc_id == "M045":
        wpage = "Pleiades"
    elif doc_id.startswith("M") and doc_id[1:].isdigit():
        wpage = f"Messier {int(doc_id[1:])}"
    elif doc_id.startswith("C") and doc_id[1:].isdigit():
        ngc_key, fallback_common = CALDWELL_TO_OPENNGC.get(int(doc_id[1:]), ("", title))
        if ngc_key.startswith("NGC"):
            wpage = f"NGC {ngc_key[3:].lstrip('0')}"
        elif ngc_key.startswith("IC"):
            wpage = f"IC {ngc_key[2:].lstrip('0')}"
        else:
            wpage = fallback_common
    elif doc_id.startswith("NGC") and doc_id[3:].isdigit():
        wpage = f"NGC {int(doc_id[3:])}"
    elif doc_id.startswith("IC") and doc_id[2:].isdigit():
        wpage = f"IC {int(doc_id[2:])}"
    else:
        wpage = str(rec.get("wikipedia_title") or title).split("(")[0].strip() or title

    slug = quote(wpage.replace(" ", "_"), safe="()_:-'")
    return wpage, f"https://en.wikipedia.org/wiki/{slug}"


def get_doc_chunks(doc_id: str) -> list[dict[str, Any]]:
    """Return all indexed chunks for `doc_id` in reading order."""
    retriever = get_retriever()
    retriever._ensure_bm25_loaded()
    return [
        {"chunk_id": ch.chunk_id, "section": ch.section, "text": ch.text}
        for ch in retriever._chunks
        if ch.doc_id == doc_id
    ]


def serialize_catalog_source(
    object_id: str,
    *,
    is_cited: bool = True,
    focal_length_mm: float = 480.0,
    aperture_mm: float | None = 80.0,
    sensor_format: str = "APS-C",
    mount_type: str = "equatorial_goto",
    has_autoguiding: bool = False,
    filters: list[str] | None = None,
    vision_pixel: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve any catalog object (curated or full OpenNGC) into a rich inspector dictionary."""
    rec = resolve_object_record(object_id)
    if rec is None:
        return None
    doc_id = rec["doc_id"]
    obj_info = get_object(
        object_id=doc_id,
        focal_length_mm=focal_length_mm,
        sensor_format=sensor_format,
        aperture_mm=aperture_mm,
        mount_type=mount_type,
        has_autoguiding=has_autoguiding,
        filters=filters,
    )
    cat_name = str(obj_info.get("catalog") or "Deep-Sky Catalog")
    const_name = str(obj_info.get("constellation") or "Sky")
    otype = str(obj_info.get("object_type") or "object").replace("_", " ").title()
    wpage, wurl = resolve_wikipedia_info(rec)
    doc_chunks = get_doc_chunks(doc_id)
    full_text = rec.get("text") or "\n\n".join(
        f"### {c['section']}\n{c['text']}" for c in doc_chunks
    )
    hierarchy = f"{cat_name} › {const_name} › {otype} › Wikipedia ({wpage})"
    return {
        **obj_info,
        "hierarchy": hierarchy,
        "wikipedia_page": wpage,
        "wikipedia_url": wurl,
        "num_chunks": rec.get("num_chunks", len(doc_chunks)),
        "chunks": doc_chunks,
        "full_text": full_text,
        "is_cited": is_cited,
        "vision_pixel": vision_pixel,
    }


def count_openngc_objects() -> int:
    """Return total indexed OpenNGC catalog objects in SQLite, or 0 if not yet built."""
    db_path = settings.sqlite_index_path
    if not db_path.exists():
        return 0
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            row = conn.execute("SELECT COUNT(*) FROM catalog_objects").fetchone()
            return int(row[0]) if row else 0
    except sqlite3.Error:
        return 0


@lru_cache(maxsize=1)
def _build_corpus_payload_cached() -> dict[str, Any]:
    by_id, _ = load_documents_lookup()
    retriever = get_retriever()
    retriever._ensure_bm25_loaded()

    first_excerpt_by_doc: dict[str, str] = {}
    for ch in retriever._chunks:
        if ch.doc_id not in first_excerpt_by_doc:
            first_excerpt_by_doc[ch.doc_id] = strip_chunk_header(ch.text or "")[:220]

    docs_out: list[dict[str, Any]] = []
    breakdown: dict[str, int] = {
        "Messier": 0,
        "Caldwell": 0,
        "Herschel": 0,
        "Astrophoto": 0,
        "Constellation": 0,
        "Guide": 0,
    }
    for doc_id, rec in by_id.items():
        cat = str(rec.get("catalog") or "Messier")
        breakdown[cat] = breakdown.get(cat, 0) + 1
        meta = rec.get("metadata", {}) or {}
        wpage, wurl = resolve_wikipedia_info(rec)
        docs_out.append(
            {
                "doc_id": doc_id,
                "title": rec.get("title", doc_id),
                "catalog": cat,
                "object_type": meta.get("object_type", "deep_sky_object"),
                "constellation": meta.get("constellation", ""),
                "ra_deg": meta.get("ra_deg"),
                "dec_deg": meta.get("dec_deg"),
                "magnitude": meta.get("magnitude"),
                "size_major_arcmin": meta.get("size_major_arcmin"),
                "narrowband_friendly": bool(meta.get("narrowband_friendly")),
                "num_chunks": rec.get("num_chunks", 4),
                "wikipedia_page": wpage,
                "wikipedia_url": wurl,
                "excerpt": first_excerpt_by_doc.get(doc_id, ""),
            }
        )

    return {
        "total_documents": len(docs_out),
        "total_chunks": len(retriever._chunks),
        "openngc_objects": count_openngc_objects(),
        "catalog_breakdown": breakdown,
        "sources": {
            "wikipedia": "https://en.wikipedia.org/w/api.php (CC BY-SA 4.0)",
            "openngc": "https://github.com/mattiaverga/OpenNGC (CC-BY-SA-4.0)",
        },
        "documents": docs_out,
    }


@router.get("/api/corpus")
def api_corpus() -> dict[str, Any]:
    """Return curated astronomy corpus documents and full OpenNGC catalog count."""
    return _build_corpus_payload_cached()


@lru_cache(maxsize=1)
def _openngc_category_counts() -> dict[str, int]:
    """Compute category counts across the full OpenNGC SQLite catalog."""
    db_path = settings.sqlite_index_path
    counts: dict[str, int] = {
        "ALL": 0,
        "Messier": 0,
        "NGC": 0,
        "IC": 0,
        "Galaxies": 0,
        "Nebulae": 0,
        "Clusters": 0,
    }
    if not db_path.exists():
        return counts
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN catalog = 'Messier' OR doc_id LIKE 'M%' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN doc_id LIKE 'NGC%' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN doc_id LIKE 'IC%' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN object_type LIKE '%galaxy%' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN object_type LIKE '%nebula%' OR object_type = 'supernova_remnant' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN object_type LIKE '%cluster%' THEN 1 ELSE 0 END)
                FROM catalog_objects
                """
            ).fetchone()
            if row:
                counts["ALL"] = int(row[0] or 0)
                counts["Messier"] = int(row[1] or 0)
                counts["NGC"] = int(row[2] or 0)
                counts["IC"] = int(row[3] or 0)
                counts["Galaxies"] = int(row[4] or 0)
                counts["Nebulae"] = int(row[5] or 0)
                counts["Clusters"] = int(row[6] or 0)
    except sqlite3.Error:
        pass
    return counts


@router.get("/api/catalog")
def api_browse_catalog(
    q: str = Query(default="", max_length=120),
    category: str = Query(default="ALL", max_length=32),
    limit: int = Query(default=60, ge=1, le=150),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Browse and search the full ~13,372 OpenNGC deep-sky catalog (plus curated guides)."""
    clean_q = q.strip()
    cat = category.strip() or "ALL"
    counts = dict(_openngc_category_counts())
    corpus = _build_corpus_payload_cached()
    curated_guides = [
        d for d in corpus["documents"] if d.get("catalog") in ("Guide", "Constellation")
    ]
    counts["Guides"] = len(curated_guides)

    if cat == "Guides":
        ql = clean_q.lower()
        matched = [
            d
            for d in curated_guides
            if not ql
            or ql in str(d.get("doc_id", "")).lower()
            or ql in str(d.get("title", "")).lower()
            or ql in str(d.get("constellation", "")).lower()
            or ql in str(d.get("object_type", "")).lower()
        ]
        page = matched[offset : offset + limit]
        return {
            "total": len(matched),
            "total_openngc": counts["ALL"],
            "offset": offset,
            "limit": limit,
            "category": cat,
            "counts": counts,
            "items": page,
        }

    db_path = settings.sqlite_index_path
    if not db_path.exists():
        # Fallback to curated documents if SQLite index has not been built yet
        docs = corpus["documents"]
        return {
            "total": len(docs),
            "total_openngc": len(docs),
            "offset": offset,
            "limit": limit,
            "category": cat,
            "counts": counts,
            "items": docs[offset : offset + limit],
        }

    where_clauses: list[str] = []
    params: list[Any] = []

    if cat == "Messier":
        where_clauses.append("(catalog = 'Messier' OR doc_id LIKE 'M%')")
    elif cat == "NGC":
        where_clauses.append("doc_id LIKE 'NGC%'")
    elif cat == "IC":
        where_clauses.append("doc_id LIKE 'IC%'")
    elif cat == "Galaxies":
        where_clauses.append("object_type LIKE '%galaxy%'")
    elif cat == "Nebulae":
        where_clauses.append("(object_type LIKE '%nebula%' OR object_type = 'supernova_remnant')")
    elif cat == "Clusters":
        where_clauses.append("object_type LIKE '%cluster%'")

    if clean_q:
        compact_q = clean_q.replace(" ", "").upper()
        like_raw = f"%{clean_q}%"
        like_compact = f"%{compact_q}%"
        where_clauses.append(
            "(doc_id LIKE ? OR title LIKE ? OR aliases_text LIKE ? OR constellation LIKE ? OR object_type LIKE ?)"
        )
        params.extend([like_compact, like_raw, like_raw, like_raw, like_raw])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    items: list[dict[str, Any]] = []
    total = 0
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        row_cnt = conn.execute(
            f"SELECT COUNT(*) FROM catalog_objects {where_sql}",
            params,
        ).fetchone()
        total = int(row_cnt[0]) if row_cnt else 0

        rows = conn.execute(
            f"""
            SELECT doc_id, title, catalog, object_type, constellation,
                   ra_deg, dec_deg, magnitude, size_major_arcmin, narrowband_friendly, aliases_text
            FROM catalog_objects
            {where_sql}
            ORDER BY
                CASE WHEN catalog = 'Messier' THEN 0 ELSE 1 END ASC,
                CASE WHEN magnitude IS NULL THEN 1 ELSE 0 END ASC,
                magnitude ASC,
                doc_id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        for r in rows:
            rec = {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "catalog": r["catalog"],
            }
            wpage, wurl = resolve_wikipedia_info(rec)
            items.append(
                {
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "catalog": r["catalog"],
                    "object_type": r["object_type"],
                    "constellation": r["constellation"],
                    "ra_deg": r["ra_deg"],
                    "dec_deg": r["dec_deg"],
                    "magnitude": r["magnitude"],
                    "size_major_arcmin": r["size_major_arcmin"],
                    "narrowband_friendly": bool(r["narrowband_friendly"]),
                    "aliases": r["aliases_text"],
                    "wikipedia_page": wpage,
                    "wikipedia_url": wurl,
                }
            )

    return {
        "total": total,
        "total_openngc": counts["ALL"],
        "offset": offset,
        "limit": limit,
        "category": cat,
        "counts": counts,
        "items": items,
    }


@router.get("/api/catalog/{object_id}")
def api_get_catalog_object(
    object_id: str,
    focal_length_mm: float = 480.0,
    aperture_mm: float = 80.0,
    sensor_format: str = "APS-C",
    mount_type: str = "equatorial_goto",
    has_autoguiding: bool = False,
) -> dict[str, Any]:
    """Return full metadata, FOV framing, and shooting guide for any Messier/Caldwell/NGC/IC ID."""
    src = serialize_catalog_source(
        object_id,
        is_cited=True,
        focal_length_mm=focal_length_mm,
        aperture_mm=aperture_mm,
        sensor_format=sensor_format,
        mount_type=mount_type,
        has_autoguiding=has_autoguiding,
    )
    if src is None:
        raise HTTPException(status_code=404, detail=f"Object '{object_id}' not found in catalog.")
    return src
