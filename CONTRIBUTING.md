# Contributing to AstroPilote

Thank you for your interest in contributing to **AstroPilote**! Bug reports, astronomy accuracy fixes, export format integrations (ASIAIR, KStars/Ekos, SharpCap, Stellarium), and local LLM improvements are all very welcome.

## Development Setup (`uv`)

```bash
git clone https://github.com/Waxguillermo/Astropilote.git
cd Astropilote
uv sync --extra dev
cp .env.example .env

# Optional: build full OpenNGC + Wikipedia index
make ingest && make index

# Launch the Web UI on http://127.0.0.1:8000
make app
```

## Code Quality & Testing

Before opening a Pull Request, please run:

```bash
uv run ruff check --fix src tests eval
uv run ruff format src tests eval
node --check src/astropilote/app/static/app.js
uv run pytest -v
```

- Use **`uv`** exclusively for Python environment and dependency management (never bare `pip install`).
- Keep unit tests hermetic and offline by default (`EVAL_OFFLINE_MODE=true` is automatically enforced in `tests/conftest.py`).
- Mark any optional live network smoke tests with `@pytest.mark.live`.
- Do not commit secrets (`.env`), generated datasets (`data/raw/*`, `data/processed/*`, `data/index/*`), or ad-hoc scratch scripts.

## Ideas for First Contributions

- Additional session export formats (KStars/Ekos `.esl`, ASIAIR, AstroPlanner, SkySafari).
- Enhanced planetary/comet ephemeris or Bortle light-pollution map overlays.
- Additional camera/telescope presets in `src/astropilote/optics.py`.
- Improved tool-calling prompts for small local models (Qwen, Llama, Gemma, Mistral).
