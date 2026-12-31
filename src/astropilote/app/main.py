"""FastAPI backend for AstroPilote (Local Ollama / OpenAI-compatible / Anthropic + Astropy WCS Vision).

Usage:
    uv run astropilote
    uv run uvicorn astropilote.app.main:app --reload --port 8000
"""

from __future__ import annotations

import inspect
import json
import logging
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import astropilote.agent.graph as graph_mod
from astropilote import __version__
from astropilote.agent.graph import get_astro_graph, run_agent
from astropilote.agent.schemas import ConversationTurn, EquipmentProfile
from astropilote.app.routers.catalog import (
    count_openngc_objects,
    serialize_catalog_source,
)
from astropilote.app.routers.catalog import router as catalog_router
from astropilote.app.routers.ephemeris import router as ephemeris_router
from astropilote.app.routers.vision import router as vision_router
from astropilote.app.security import enforce_rate_limit, require_local_client
from astropilote.config import settings
from astropilote.llm import (
    LLMUnavailableError,
    check_llm_status,
    save_anthropic_key,
    save_llm_config,
)
from astropilote.optics import EQUIPMENT_PRESETS
from astropilote.tools.catalog import get_retriever, load_documents_lookup
from astropilote.tracing import setup_tracing

logger = logging.getLogger(__name__)

_DEFAULT_RUN_AGENT = run_agent
_DEFAULT_RUN_AGENT_STREAM = getattr(graph_mod, "run_agent_stream", None)
run_agent_stream = _DEFAULT_RUN_AGENT_STREAM

STATIC_DIR = Path(__file__).parent / "static"

_DEFAULT_CORS_ORIGINS = ["http://127.0.0.1:8000", "http://localhost:8000"]
ALLOWED_CORS_ORIGINS: list[str] = [
    origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()
] or list(_DEFAULT_CORS_ORIGINS)

_STREAM_END = object()

PRESET_SCENARIOS: list[dict[str, str]] = [
    {
        "id": "tonight_session_denver",
        "label": "Tonight's targets & planets from Denver (135mm)",
        "subtitle": "Live weather, dew risk & Moon phase",
        "mode": "agent",
        "query": (
            "Tonight from Denver, CO with a 135mm telephoto lens and star tracker, "
            "what are the best deep-sky targets and planets to observe and image, "
            "and what is the cloud cover and dew risk?"
        ),
    },
    {
        "id": "m31_m42_compare",
        "label": "Andromeda (M31) & Orion (M42) framing guide",
        "subtitle": "480mm refractor FOV & companion galaxies",
        "mode": "agent",
        "query": (
            "Explain the Andromeda Galaxy (M31) and its two brightest companion galaxies "
            "(M32 and M110), and tell me how M31 frames on a 480mm f/6 refractor with an APS-C camera."
        ),
    },
    {
        "id": "narrowband_moonlight",
        "label": "Best narrowband nebulae under moonlight",
        "subtitle": "Dual-band H-alpha/OIII targets & exposures",
        "mode": "agent",
        "query": (
            "Which bright emission and planetary nebulae are best suited for a dual-band "
            "H-alpha/OIII filter under bright moonlight, and what sub-exposures should I use?"
        ),
    },
    {
        "id": "latitude_geometry_c80",
        "label": "Can Omega Centauri (C80) be seen from London tonight?",
        "subtitle": "Declination geometry at 51.5°N",
        "mode": "agent",
        "query": (
            "Can I observe Omega Centauri (Caldwell 80) from London tonight? "
            "Explain the declination geometry simply."
        ),
    },
]


class ChatRequest(BaseModel):
    """Request body for `/api/chat` and `/api/chat/stream`."""

    question: str = Field(..., min_length=2, max_length=4000)
    mode: Literal["agent", "rag"] = Field(default="agent")
    llm_mode: Literal["api", "local"] | None = Field(default=None)
    date_override: str | None = Field(default=None, max_length=32)
    focal_length_mm: float | None = Field(default=None, gt=0)
    aperture_mm: float | None = Field(default=None, gt=0)
    equipment_profile: EquipmentProfile | None = Field(default=None)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=10)


class ApiKeyRequest(BaseModel):
    """Request body for `/api/config/key` (supports any LLM provider key)."""

    api_key: str = Field(
        ...,
        min_length=8,
        max_length=256,
        pattern=r"^[^\x00-\x20\"'`]+$",
    )


class LLMConfigRequest(BaseModel):
    """Request body for `/api/config/llm` (Ollama or any Cloud / OpenAI-compatible provider)."""

    provider: str | None = Field(default=None, max_length=40)
    ollama_model: str | None = Field(default=None, max_length=120)
    llm_base_url: str | None = Field(default=None, max_length=300)
    llm_model: str | None = Field(default=None, max_length=160)
    llm_api_key: str | None = Field(default=None, max_length=256)
    llm_mode: Literal["local", "api"] | None = Field(default=None)


def _to_json_dict(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _prepare_chat_call(
    req: ChatRequest, fn: Any
) -> tuple[EquipmentProfile | None, float | None, float | None, dict[str, Any]]:
    prof = (
        req.equipment_profile if (req.equipment_profile and req.equipment_profile.enabled) else None
    )
    eff_focal = prof.focal_length_mm if prof else req.focal_length_mm
    eff_aperture = prof.aperture_mm if prof else req.aperture_mm
    kwargs: dict[str, Any] = {
        "question_id": "web_session",
        "llm_mode": req.llm_mode,
        "mode": req.mode,
        "date_override": req.date_override,
        "focal_length_mm": eff_focal,
        "aperture_mm": eff_aperture,
        "equipment_profile": prof,
    }
    if _accepts_kwarg(fn, "conversation_history"):
        kwargs["conversation_history"] = req.history
    return prof, eff_focal, eff_aperture, kwargs


def _invoke_run_agent(
    req: ChatRequest,
) -> tuple[Any, dict[str, Any], Any, EquipmentProfile | None, float | None, float | None]:
    prof, eff_focal, eff_aperture, kwargs = _prepare_chat_call(req, run_agent)
    answer, state, eval_row = run_agent(req.question, **kwargs)
    return answer, state, eval_row, prof, eff_focal, eff_aperture


def _build_chat_response_payload(
    *,
    req: ChatRequest,
    answer: Any,
    state: dict[str, Any],
    eval_row: Any,
    prof: EquipmentProfile | None,
    eff_focal: float | None,
    eff_aperture: float | None,
) -> dict[str, Any]:
    vis_objects: dict[str, Any] = {}
    vis_date: str | None = None
    night_payload: dict[str, Any] = {}
    weather_payload: dict[str, Any] = {}
    tool_outputs_list: list[str] = []

    for msg in state.get("messages", []):
        role = _get_field(msg, "role", "")
        if role == "tool":
            content = str(_get_field(msg, "content", ""))
            msg_name = _get_field(msg, "name", "")
            tool_outputs_list.append(content[:360])
            try:
                data = json.loads(content)
                if msg_name == "visibility":
                    vis_objects = data.get("objects", {})
                    vis_date = data.get("date")
                elif msg_name == "night":
                    night_payload = data
                elif msg_name == "weather":
                    weather_payload = data
            except (json.JSONDecodeError, TypeError):
                pass

    if vis_date:
        daily_n = night_payload.get("daily_nights")
        if isinstance(daily_n, list):
            matched_n = next((n for n in daily_n if n.get("date") == vis_date), None)
            if isinstance(matched_n, dict):
                night_payload = {**night_payload, **matched_n, "daily_nights": daily_n}
        daily_w = weather_payload.get("daily_forecasts")
        if isinstance(daily_w, list):
            matched_w = next((w for w in daily_w if w.get("date") == vis_date), None)
            if isinstance(matched_w, dict):
                weather_payload = {**weather_payload, **matched_w, "daily_forecasts": daily_w}

    intent = state.get("intent")
    retrieved_chunks = [_to_json_dict(c) for c in state.get("retrieved", [])]

    answer_dict = _to_json_dict(answer) if answer is not None else {}
    cited_ids = list(_get_field(answer_dict, "sources") or _get_field(answer, "sources") or [])
    retrieved_doc_ids = list(
        dict.fromkeys(
            c["doc_id"] for c in retrieved_chunks if isinstance(c, dict) and c.get("doc_id")
        )
    )
    ordered_ids = list(dict.fromkeys(cited_ids + retrieved_doc_ids))
    cited_set = set(cited_ids)

    intent_focal = _get_field(intent, "focal_length_mm") if intent else None
    intent_aperture = _get_field(intent, "aperture_mm") if intent else None
    intent_sensor = _get_field(intent, "sensor_format") if intent else None
    intent_mount = _get_field(intent, "mount_type") if intent else None
    intent_guiding = _get_field(intent, "has_autoguiding") if intent else None
    intent_filters = _get_field(intent, "filters") if intent else None

    focal_mm = float(intent_focal or eff_focal or 480.0)
    aperture_mm = float(intent_aperture or eff_aperture or 80.0)
    sensor_fmt = intent_sensor or (prof.sensor_format if prof else "APS-C")
    mount_type = prof.mount_type if prof else (intent_mount or "equatorial_goto")
    has_autoguiding = bool(
        prof.has_autoguiding if prof else (intent_guiding if intent_guiding is not None else False)
    )
    filters_list = list(prof.filters if prof else (intent_filters or []))

    sources_full: list[dict[str, Any]] = []
    for did in ordered_ids:
        src = serialize_catalog_source(
            did,
            is_cited=(did in cited_set),
            focal_length_mm=focal_mm,
            aperture_mm=aperture_mm,
            sensor_format=sensor_fmt,
            mount_type=mount_type,
            has_autoguiding=has_autoguiding,
            filters=filters_list,
        )
        if src:
            sources_full.append(src)

    eval_dict = _to_json_dict(eval_row) if eval_row is not None else {}
    raw_tool_calls = (_get_field(eval_row, "tool_calls") if eval_row is not None else []) or []

    tool_observations: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls, start=1):
        obs_preview = tool_outputs_list[idx - 1] if (idx - 1) < len(tool_outputs_list) else ""
        tool_observations.append(
            {
                "step": idx,
                "name": _get_field(tc, "name", ""),
                "arguments": _get_field(tc, "arguments", {}) or {},
                "status": _get_field(tc, "status", "ok") or "ok",
                "latency_ms": round(float(_get_field(tc, "duration_s", 0.0) or 0.0) * 1000.0, 1),
                "result": obs_preview,
            }
        )

    harness_payload = {
        "engine": "langgraph",
        "steps": int(state.get("steps", 0) or 0),
        "react_thoughts": list(state.get("react_thoughts") or []),
        "events": list(state.get("harness_events") or []),
        "budget_tripped": state.get("harness_budget_tripped"),
    }

    return {
        "mode": req.mode,
        "answer": answer_dict,
        "telemetry": eval_dict,
        "harness": harness_payload,
        "tool_observations": tool_observations,
        "intent": _to_json_dict(intent) if intent else None,
        "equipment_profile": prof.model_dump(mode="json") if prof else None,
        "night": night_payload,
        "weather": weather_payload,
        "visibility_objects": vis_objects,
        "retrieved_chunks": retrieved_chunks,
        "sources_full": sources_full,
    }


def _format_sse_event(
    ev: dict[str, Any],
    *,
    req: ChatRequest,
    prof: EquipmentProfile | None,
    eff_focal: float | None,
    eff_aperture: float | None,
) -> str:
    if ev.get("event") == "done":
        if (
            "sources_full" in ev
            and "tool_observations" in ev
            and "telemetry" in ev
            and "answer" in ev
        ):
            done_payload = {"event": "done", **ev}
        else:
            answer_obj = ev.get("answer")
            state_obj = (
                ev.get("state") if ev.get("state") is not None else (ev.get("final_state") or {})
            )
            eval_obj = ev.get("eval_row") if ev.get("eval_row") is not None else ev.get("telemetry")
            final_payload = _build_chat_response_payload(
                req=req,
                answer=answer_obj,
                state=state_obj,
                eval_row=eval_obj,
                prof=prof,
                eff_focal=eff_focal,
                eff_aperture=eff_aperture,
            )
            done_payload = {"event": "done", **final_payload}
        return f"data: {json.dumps(jsonable_encoder(done_payload), ensure_ascii=False)}\n\n"
    return f"data: {json.dumps(jsonable_encoder(ev), ensure_ascii=False)}\n\n"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Preload catalog lookup and lightweight FTS5/BM25 index on startup."""
    setup_tracing()
    docs_path = settings.data_dir / "processed" / "documents.jsonl"
    if not docs_path.exists() or docs_path.stat().st_size == 0:
        logger.warning(
            "Local corpus not found at %s — bootstrapping lightweight OpenNGC catalog now. "
            "Run `make ingest && make index` for full Wikipedia observing articles.",
            docs_path,
        )
    load_documents_lookup()
    retriever = get_retriever()
    ensure_bm25 = getattr(retriever, "_ensure_bm25_loaded", None)
    if callable(ensure_bm25):
        ensure_bm25()
    yield


app = FastAPI(
    title="AstroPilote API",
    description=(
        "Local-first open-source astronomy & astrophotography copilot with Astropy ephemeris, "
        "full OpenNGC catalog, ASTAP/Astrometry WCS plate-solving, and N.I.N.A./Stellarium exports."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Response:
    """Attach standard HTTP security headers including Content-Security-Policy."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data: blob:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "frame-ancestors 'none'",
    )
    return response


app.include_router(catalog_router)
app.include_router(ephemeris_router)
app.include_router(vision_router)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    """Return live system status, LLM backends, plate-solvers, and OpenNGC catalog metrics."""
    from astropilote.vision.solvers import detect_available_solvers

    by_id, _ = load_documents_lookup()
    retriever = get_retriever()
    retriever._ensure_bm25_loaded()
    llm_info = check_llm_status()
    solvers = detect_available_solvers()
    has_local_solver = bool(solvers.get("astap") or solvers.get("solve_field"))
    localizable_count = sum(
        1
        for rec in by_id.values()
        if (rec.get("metadata") or {}).get("ra_deg") is not None
        and (rec.get("metadata") or {}).get("dec_deg") is not None
    )
    return {
        "status": "ok",
        "version": __version__,
        "llm": {**llm_info, "has_local_astrometry": has_local_solver},
        "solvers": solvers,
        "has_local_astrometry": has_local_solver,
        "corpus_documents": len(by_id),
        "openngc_objects": count_openngc_objects(),
        "localizable_documents": localizable_count,
        "indexed_chunks": len(retriever._chunks),
        "sqlite_fts5_ready": settings.sqlite_index_path.exists(),
    }


@app.post("/api/config/key")
def api_save_key(req: ApiKeyRequest, request: Request) -> dict[str, Any]:
    """Save an API key into `.env` (restricted to direct local loopback clients)."""
    require_local_client(request)
    try:
        llm_info = save_anthropic_key(req.api_key)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "llm": llm_info}


@app.post("/api/config/llm")
def api_save_llm_config(req: LLMConfigRequest, request: Request) -> dict[str, Any]:
    """Configure Ollama or any Cloud / OpenAI-compatible LLM provider."""
    require_local_client(request)
    try:
        llm_info = save_llm_config(
            provider=req.provider,
            ollama_model=req.ollama_model,
            llm_base_url=req.llm_base_url,
            llm_model=req.llm_model,
            llm_api_key=req.llm_api_key,
            llm_mode=req.llm_mode,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "llm": llm_info}


@app.get("/api/presets")
async def api_presets() -> dict[str, Any]:
    """Return curated international preset questions, vision presets, and rig presets."""
    from astropilote.vision.service import VISION_PRESETS

    return {
        "presets": PRESET_SCENARIOS,
        "vision_presets": VISION_PRESETS,
        "equipment_presets": EQUIPMENT_PRESETS,
    }


@app.get("/api/equipment/presets")
async def api_equipment_presets() -> dict[str, Any]:
    """Return curated photography equipment profile presets."""
    return {"presets": EQUIPMENT_PRESETS}


@app.get("/api/graph")
def api_graph() -> dict[str, Any]:
    """Return the compiled LangGraph `StateGraph` topology and Mermaid diagram."""
    workflow = get_astro_graph()
    return {
        "engine": "langgraph",
        "nodes": ["guard", "refuse", "agent", "tools", "compose", "validate", "scrub"],
        "mermaid": workflow.get_mermaid(),
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest, request: Request) -> dict[str, Any]:
    """Execute the AstroPilote Sky Copilot workflow on `req.question`."""
    enforce_rate_limit(request, bucket="chat")
    try:
        answer, state, eval_row, prof, eff_focal, eff_aperture = _invoke_run_agent(req)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return _build_chat_response_payload(
        req=req,
        answer=answer,
        state=state,
        eval_row=eval_row,
        prof=prof,
        eff_focal=eff_focal,
        eff_aperture=eff_aperture,
    )


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """Stream live stage, tool, token, and final verified response events via Server-Sent Events."""
    enforce_rate_limit(request, bucket="chat")
    sse_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    graph_stream_fn = getattr(graph_mod, "run_agent_stream", None)
    if run_agent_stream is not _DEFAULT_RUN_AGENT_STREAM:
        stream_fn = run_agent_stream
    elif graph_stream_fn is not _DEFAULT_RUN_AGENT_STREAM:
        stream_fn = graph_stream_fn
    elif (
        run_agent is not _DEFAULT_RUN_AGENT
        or getattr(graph_mod, "run_agent", None) is not _DEFAULT_RUN_AGENT
    ):
        stream_fn = None
    else:
        stream_fn = run_agent_stream

    if callable(stream_fn):
        prof, eff_focal, eff_aperture, kwargs = _prepare_chat_call(req, stream_fn)
        try:
            raw_stream = stream_fn(req.question, **kwargs)
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if inspect.isasyncgen(raw_stream):

            async def async_event_generator() -> AsyncIterator[str]:
                try:
                    async for ev in raw_stream:
                        if isinstance(ev, dict):
                            yield _format_sse_event(
                                ev,
                                req=req,
                                prof=prof,
                                eff_focal=eff_focal,
                                eff_aperture=eff_aperture,
                            )
                except LLMUnavailableError as exc:
                    err_frame = {"event": "error", "status": 503, "detail": str(exc)}
                    yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                async_event_generator(),
                media_type="text/event-stream",
                headers=sse_headers,
            )

        stream_iter = iter(raw_stream)
        try:
            first_ev = next(stream_iter, _STREAM_END)
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        def sync_event_generator() -> Iterator[str]:
            try:
                if first_ev is not _STREAM_END and isinstance(first_ev, dict):
                    yield _format_sse_event(
                        first_ev,
                        req=req,
                        prof=prof,
                        eff_focal=eff_focal,
                        eff_aperture=eff_aperture,
                    )
                for ev in stream_iter:
                    if isinstance(ev, dict):
                        yield _format_sse_event(
                            ev,
                            req=req,
                            prof=prof,
                            eff_focal=eff_focal,
                            eff_aperture=eff_aperture,
                        )
            except LLMUnavailableError as exc:
                err_frame = {"event": "error", "status": 503, "detail": str(exc)}
                yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            sync_event_generator(),
            media_type="text/event-stream",
            headers=sse_headers,
        )

    def fallback_event_generator() -> Iterator[str]:
        initial_stage = {
            "event": "stage",
            "stage": "guard",
            "title": "Analyzing query & retrieving catalog sources",
        }
        yield f"data: {json.dumps(initial_stage, ensure_ascii=False)}\n\n"
        try:
            answer, state, eval_row, prof, eff_focal, eff_aperture = _invoke_run_agent(req)
        except LLMUnavailableError as exc:
            err_frame = {"event": "error", "status": 503, "detail": str(exc)}
            yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"
            return
        final_payload = _build_chat_response_payload(
            req=req,
            answer=answer,
            state=state,
            eval_row=eval_row,
            prof=prof,
            eff_focal=eff_focal,
            eff_aperture=eff_aperture,
        )
        done_payload = {"event": "done", **final_payload}
        yield f"data: {json.dumps(jsonable_encoder(done_payload), ensure_ascii=False)}\n\n"

    return StreamingResponse(
        fallback_event_generator(),
        media_type="text/event-stream",
        headers=sse_headers,
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon() -> Response:
    return Response(status_code=204)


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(index_path)


def main(argv: list[str] | None = None) -> None:
    """Launch the local FastAPI server (or the MCP stdio server when invoked with `--mcp`)."""
    args = sys.argv[1:] if argv is None else argv
    if "--mcp" in args:
        from astropilote.mcp.sky_server import main as run_mcp

        run_mcp()
        return
    uvicorn.run("astropilote.app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
