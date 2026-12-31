# Changelog

All notable changes to **AstroPilote** will be documented in this file.

## [1.1.2] - 2026-12-31

### Highlights
- **Zero-Clone PyPI & MCP Registry Support (`uvx astropilote --mcp`)**: Added automatic per-user data directory fallback when installed as a wheel outside a source checkout, `astropilote --mcp` CLI flag, and stdout-safe `stdio` transport redirection so MCP catalog auto-bootstrapping never interferes with JSON-RPC frames.
- **Official MCP Registry Manifest**: Added `server.json` (`io.github.waxguillermo/astropilote`) and automated PyPI Trusted Publishing in `.github/workflows/release.yml`.
- **Architecture Infographic**: Replaced the Mermaid diagram in `README.md` and `docs/ARCHITECTURE.md` with a visual architecture diagram (`docs/assets/architecture.png`).

## [1.1.1] - 2026-12-19

### Highlights
- **Exact Astropy Ephemeris**: Topocentric Sun, Moon, Solar System planets (Mercury to Neptune), J2000-to-date precession, atmospheric refraction, and Pickering (2002) airmass.
- **Full OpenNGC Catalog (~13,372 Objects) + SQLite WAL/FTS5**: Replaced heavy PyTorch/Qdrant dependencies with a lock-free SQLite WAL + FTS5 + BM25 index (`.venv` ~245 MB, `< 0.5s` index build), live `/api/catalog` search across all 13,372 DSOs in the Web UI, plus optional `[semantic]` ONNX embeddings (`fastembed`).
- **Astrophotography Weather & Optics**: Added Open-Meteo `dew_point_2m`, `temperature_2m` (dew margin and dew risk alerts), and low/mid/high cloud layers; fixed ZWO ASI533MC Pro to accurate square `11.31 × 11.31 mm` (`1-inch-square`) sensor dimensions.
- **Sky Vision Blind Plate-Solving**: Integrated 3-tier solver chain (local `ASTAP` auto-detection, cached `nova.astrometry.net` API, and manual TAN framing overlay) with annotated WCS projections and CSV export.
- **Universal Local & Cloud LLM Support**: Native Ollama (live installed-model dropdown) plus any API key across OpenAI, Anthropic, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek, xAI, and custom OpenAI-compatible endpoints (`LM Studio`, `llama.cpp`, `vLLM`).
- **Google Material 3 Dark & Red Night-Vision UI**: Clean Material 3 Dark interface with scotopic Red Night-Vision toggle, Sky Vision upload studio, and full OpenNGC catalog explorer.
- **Field-Ready Exports**: Calendar (`.ics`), N.I.N.A. / Telescopius (`.csv`), and Stellarium v2.0 Observing List (`.json`).
- **Standalone MCP Server**: `astropilote-mcp` (`stdio`) exposing read-only astronomy tools for Claude Desktop, Cursor, and MCP-compatible clients.
- **Security, Packaging & CI/CD**: Lightweight Docker + `docker-compose.yml`, reverse-proxy guard on local config endpoints, rate limiting, `Content-Security-Policy` headers, optional `[tracing]` extra, Python 3.11-3.13 CI matrix, and automated GitHub Releases.
