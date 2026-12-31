# AstroPilote

[![CI](https://github.com/Waxguillermo/Astropilote/actions/workflows/ci.yml/badge.svg)](https://github.com/Waxguillermo/Astropilote/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11--3.13-3b82f6.svg)](pyproject.toml)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**AstroPilote** is a local-first, open-source astronomy & astrophotography session planner. It combines exact **Astropy** ephemeris (Sun, Moon & Solar System planets), the full **OpenNGC catalog (~13,372 DSOs)**, astrophotography weather with **dew-point risk & cloud layers**, **ASTAP / Astrometry.net** sky-photo plate solving, **N.I.N.A. / Stellarium / Calendar** exports, and a **Red Night-Vision UI**, running locally at `$0` (Ollama, LM Studio, `llama.cpp`) or with any cloud LLM API key.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/ui_home.png" alt="AstroPilote Home Stage" /></td>
    <td width="50%"><img src="docs/assets/ui_red_night.png" alt="AstroPilote Red Night-Vision Mode" /></td>
  </tr>
  <tr>
    <td align="center"><sub><strong>Sky Copilot</strong>: Full OpenNGC catalog, rig presets &amp; universal local/API model switcher</sub></td>
    <td align="center"><sub><strong>Red Night-Vision Mode</strong>: Scotopic palette for field dark adaptation</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/assets/ui_sky_vision.png" alt="AstroPilote Sky Vision WCS Overlay and Shooting Guide" /></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><strong>Sky Vision</strong>: Astropy WCS catalog overlay + automatic framing &amp; star-hopping guide (works 100% offline, no LLM required)</sub></td>
  </tr>
</table>

---

## Why AstroPilote?

- **Exact Ephemeris, Zero Hallucinations**: Deterministic topocentric **Astropy** calculations for twilight regimes, Moon phase/separation, Solar System planets (Mercury to Neptune), and Pickering airmass, validated post-generation against tool outputs.
- **Astrophotography-Grade Weather & Optics**: 14-day **Open-Meteo** nighttime forecasts including **dew-point margin** (dew-heater risk) and **low/mid/high cloud layers**, paired with rectilinear FOV, pixel scale (`"/px`), and **NPF rule** calculators (including square `11.31 × 11.31 mm` IMX533 sensors).
- **Lightweight & Fast (`~245 MB`, Zero PyTorch)**: Full **13,372-object OpenNGC** catalog + 567 curated Wikipedia observing guides indexed in lock-free **SQLite WAL + FTS5** in `< 0.5s`.
- **Sky Vision Plate Solving**: 3-tier solver chain (auto-detected local **ASTAP** CLI, cached **`nova.astrometry.net`** API, or manual TAN framing overlay) with annotated PNG + CSV export.
- **Field-Ready Exports**: One-click export of planned nights to **N.I.N.A. / Telescopius (`.csv`)**, **Stellarium Observing List (`.json`)**, and **Calendar (`.ics`)**.
- **Works With Any Local or Cloud LLM**: Native **Ollama** (live dropdown of installed models in the UI) or any API key: **OpenAI**, **Anthropic**, **Google Gemini**, **OpenRouter**, **Groq**, **Mistral**, **DeepSeek**, **xAI**, or custom **OpenAI-compatible servers** (`LM Studio`, `llama.cpp`, `vLLM`).
- **Standalone MCP Server**: Plug `astropilote-mcp` directly into **Claude Desktop** or **Cursor** for verified astronomy tools.

## Architecture

<p align="center">
  <img src="docs/assets/architecture.png" alt="AstroPilote Architecture — Sky Copilot (LangGraph), FastAPI & MCP Server, AstroPilote Core, Astropy Ephemeris, Open-Meteo, Optics & Rig, SQLite WAL + FTS5, Local & Cloud LLMs, Sky Vision WCS, and Field Exports" width="100%" />
</p>

---

## Quickstart (`uv`)

```bash
# 1. Clone and install (~245 MB, zero PyTorch)
git clone https://github.com/Waxguillermo/Astropilote.git
cd Astropilote
uv sync

# 2. Configure environment (works out of the box with Ollama, LM Studio, or any API key)
cp .env.example .env

# 3. Launch the Web UI on http://127.0.0.1:8000
uv run astropilote
```

> **Zero-key / offline test**: Even without an LLM running, **Sky Vision**, the **OpenNGC Catalog Explorer**, and `/api/ephemeris` work immediately. To enrich the catalog with full Wikipedia observing guides (optional, ~1–2 min once), run:
> ```bash
> make ingest && make index
> ```

### Docker (1 Command)

```bash
docker compose up --build
# Opens on http://127.0.0.1:8000 and connects to host Ollama at host.docker.internal:11434
```

### Use as an MCP Server (Claude Desktop / Cursor / VS Code)

Add AstroPilote to your MCP client configuration to give Claude Desktop, Cursor, or VS Code 6 read-only deterministic astronomy tools (`search_catalog`, `get_object`, `geocode`, `night`, `weather`, `visibility`) with zero API key required:

```json
{
  "mcpServers": {
    "astropilote": {
      "command": "uvx",
      "args": ["astropilote", "--mcp"]
    }
  }
}
```

Or run directly from a local git clone:

```json
{
  "mcpServers": {
    "astropilote": {
      "command": "uv",
      "args": ["--directory", "/path/to/Astropilote", "run", "astropilote-mcp"]
    }
  }
}
```

---

## Configuration (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_MODE` | `local` | `local` (Ollama) or `api` (OpenAI-compatible / Anthropic / OpenRouter) |
| `OLLAMA_MODEL` | `gemma4` | Any installed Ollama model (switchable live inside the Web UI) |
| `LLM_BASE_URL` | *(empty)* | OpenAI-compatible URL (e.g. `http://localhost:1234/v1` for LM Studio or `http://localhost:8080/v1` for `llama.cpp`) |
| `LLM_MODEL` | *(empty)* | Model slug for `LLM_BASE_URL` (e.g. `qwen2.5-14b-instruct`, `gpt-4o-mini`) |
| `LLM_API_KEY` | *(empty)* | API key for OpenAI-compatible providers (`ANTHROPIC_API_KEY` also supported for Anthropic/OpenRouter) |
| `ASTAP_BIN` / `ASTROMETRY_API_KEY` | *(auto/empty)* | Optional blind plate-solving (ASTAP auto-detected if installed; free key from `nova.astrometry.net`) |

Optional extras:
- `uv sync --extra semantic`: enable optional ONNX semantic vector fusion (`fastembed` + `float16` NumPy).
- `uv sync --extra tracing`: enable opt-in Arize Phoenix OpenTelemetry tracing (`PHOENIX_ENABLED=true`).

---

## Codebase Map

| Path | Role |
| :--- | :--- |
| [`src/astropilote/app/main.py`](src/astropilote/app/main.py) | FastAPI entrypoint (`uv run astropilote`), SSE chat streaming, security headers |
| [`src/astropilote/app/routers/`](src/astropilote/app/routers/) | Modular REST routers (`catalog.py`, `ephemeris.py`, `vision.py`) |
| [`src/astropilote/tools/sky.py`](src/astropilote/tools/sky.py) | Vectorized Astropy topocentric ephemeris (Sun, Moon, planets, Pickering airmass) |
| [`src/astropilote/tools/world.py`](src/astropilote/tools/world.py) | Nominatim geocoding & Open-Meteo nighttime weather (dew margin + cloud layers) |
| [`src/astropilote/optics.py`](src/astropilote/optics.py) | Optical sensors, exact rectilinear FOV, pixel scale, NPF rule & rig presets |
| [`src/astropilote/vision/`](src/astropilote/vision/) | ASTAP / `nova.astrometry.net` blind solvers (`solvers.py`), WCS projection & overlays |
| [`src/astropilote/index/build_index.py`](src/astropilote/index/build_index.py) | SQLite WAL + FTS5 + full OpenNGC (~13,372 objects) & BM25 indexer |
| [`src/astropilote/export.py`](src/astropilote/export.py) | N.I.N.A./Telescopius `.csv`, Stellarium v2.0 `.json`, and RFC 5545 `.ics` exporters |
| [`src/astropilote/mcp/sky_server.py`](src/astropilote/mcp/sky_server.py) | Standalone read-only `stdio` MCP server (`uv run astropilote-mcp`) |
| [`src/astropilote/llm.py`](src/astropilote/llm.py) | Unified Ollama, OpenAI-compatible, OpenRouter, and Anthropic client |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Deep-dive architecture & verification pipeline |

---

## Development & Testing

```bash
uv sync --extra dev
uv run pytest -q
uvx ruff check src tests eval && uvx ruff format --check src tests eval
node --check src/astropilote/app/static/app.js
```

## Feedback Wanted

AstroPilote is actively looking for feedback from amateur astronomers, astrophotographers, and local-LLM builders! Feel free to open an [Issue](https://github.com/Waxguillermo/Astropilote/issues) to share:
- Which **export formats** you use in the field (ASIAIR, KStars/Ekos, SharpCap, SkySafari…),
- Which **local models** (Qwen, Llama, Gemma, Mistral) work best or struggle with multi-step tool calling,
- Any **ephemeris, framing, or plate-solving edge cases** you encounter with real subs.

---

## License & Data Attribution

Source code is released under the [MIT License](LICENSE). External datasets downloaded at runtime (OpenNGC, English Wikipedia, Open-Meteo, Nominatim) remain under their respective open licenses (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).

<!-- mcp-name: io.github.waxguillermo/astropilote -->
