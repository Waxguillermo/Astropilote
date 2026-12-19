# AstroPilote Architecture

## Overview

AstroPilote separates **deterministic astronomical computation** from **LLM reasoning** so coordinates, altitudes, dew-point margins, field-of-view framing, and citations are never hallucinated.

```mermaid
flowchart LR
    UI["Web UI / REST API (FastAPI)"] --> GRAPH["LangGraph Copilot (guard -> agent <-> tools -> compose -> validate -> scrub)"]
    MCP["Claude Desktop / Cursor (MCP stdio)"] --> TOOLS["Deterministic Astronomy Tools"]
    GRAPH --> TOOLS
    TOOLS --> EPH["Astropy Ephemeris (Sun, Moon, Planets, Pickering Airmass)"]
    TOOLS --> WX["Open-Meteo Weather (Clouds, Layers, Dew Point Margin)"]
    TOOLS --> CAT["SQLite WAL + FTS5 (13,372 OpenNGC + 567 Guides)"]
    UI --> VIS["Sky Vision (ASTAP / Astrometry.net / Astropy TAN WCS)"]
    UI --> EXP["Field Exports (.ics, N.I.N.A. .csv, Stellarium .json)"]
```

## Core Subsystems

1. **LangGraph Orchestrator (`src/astropilote/agent/`)**
   - `guard_node`: Scope, catalog range (`M1–M110`, `C1–C109`), and prompt-injection checks.
   - `agent_node` ↔ `tools_node`: Bounded ReAct loop (`MAX_AGENT_STEPS`, `MAX_TOOL_CALLS`, `MAX_TOKENS_BUDGET`, `MAX_COST_USD`, per-tool timeouts).
   - `compose_node` & `validator.py`: Grounds answers strictly on deterministic tool observations and verifies inline `[DOC_ID]` citations, altitudes, and twilight windows.

2. **Lightweight Lock-Free Retrieval (`src/astropilote/index/` & `src/astropilote/retrieval/`)**
   - Zero PyTorch and zero embedded Qdrant lock files.
   - SQLite WAL database (`data/index/astropilote.sqlite3`) containing:
     - `catalog_objects` + `catalog_aliases`: ~13,372 localized OpenNGC objects (Messier, NGC, IC, Caldwell) with exact J2000 coordinates, magnitudes, angular dimensions, and constellations.
     - `chunks` + `chunks_fts` (FTS5 Porter/Unicode61 BM25): 567 curated Wikipedia astronomy articles, constellations, and observing guides.
   - Optional `[semantic]` extra (`fastembed` ONNX + lock-free `float16` NumPy vectors) fused via Reciprocal Rank Fusion (RRF).

3. **Exact Astropy Ephemeris & Astrophotography Weather (`src/astropilote/tools/`)**
   - `sky.py`: Vectorized Astropy topocentric `get_body` + `AltAz` for Sun, Moon, and Solar System planets (Mercury–Neptune) with atmospheric refraction, J2000→date precession, and Pickering (2002) airmass.
   - `world.py`: Rate-limited Nominatim geocoding + Open-Meteo hourly nighttime weather with `temperature_2m`, `dew_point_2m` (dew margin & dew risk), and `cloud_cover_low/mid/high`.
   - `optics.py`: Exact rectilinear FOV (`2 * atan(size / (2 * f))`), image scale (`206.265 * p_um / f_mm`), Sahavre's NPF rule, and accurate sensor definitions (including square `11.31 × 11.31 mm` IMX533).

4. **Sky Vision Plate-Solving (`src/astropilote/vision/`)**
   - 3-tier resolution chain: local `ASTAP` CLI auto-detection → cached `nova.astrometry.net` API → manual TAN framing overlay (North-Up), plus FITS WCS header trust mode.
   - Projects J2000 catalog objects onto uploaded images and exports annotated PNGs + pixel/sky coordinate CSVs.

5. **Universal LLM Layer (`src/astropilote/llm.py`)**
   - Native Ollama (with live installed-model discovery), generic OpenAI-compatible endpoints (`LLM_BASE_URL` for LM Studio, `llama.cpp`, vLLM, OpenAI, Groq, Mistral, Gemini), OpenRouter, and direct Anthropic (with `cache_control` prompt caching).
