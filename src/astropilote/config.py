"""Centralized configuration for AstroPilote (Ollama, OpenAI-compatible, and Anthropic API)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = PROJECT_ROOT


class Settings(BaseSettings):
    """Application settings loaded from `.env` or environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM Mode & Providers ---
    # "local" (Ollama daemon or local OpenAI-compatible server) or "api" (Cloud API)
    llm_mode: Literal["local", "api"] = Field(default="local", alias="LLM_MODE")

    # Native Ollama settings (Local default, $0)
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="gemma4", alias="OLLAMA_MODEL")

    # Generic OpenAI-compatible endpoint (LM Studio, llama.cpp, vLLM, OpenAI, Groq, Mistral, OpenRouter, Gemini)
    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="", alias="LLM_MODEL")

    # Anthropic / OpenRouter Cloud API settings (backward-compatible aliases)
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-6", alias="ANTHROPIC_MODEL")
    router_model: str = Field(default="claude-haiku-4-5", alias="ROUTER_MODEL")
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")
    llm_backend_fallback: bool = Field(default=True, alias="LLM_BACKEND_FALLBACK")

    # --- Optional Semantic Embeddings (requires `uv sync --extra semantic`) ---
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    use_semantic_search: bool = Field(default=False, alias="USE_SEMANTIC_SEARCH")
    use_reranker: bool = Field(default=False, alias="USE_RERANKER")

    # --- Retrieval & Agent Hyperparameters ---
    max_chunk_tokens: int = Field(default=320, alias="MAX_CHUNK_TOKENS")
    bm25_top_k: int = Field(default=20, alias="BM25_TOP_K")
    dense_top_k: int = Field(default=20, alias="DENSE_TOP_K")
    rrf_k: int = Field(default=60, alias="RRF_K")
    final_top_k: int = Field(default=5, alias="FINAL_TOP_K")
    max_agent_steps: int = Field(default=6, alias="MAX_AGENT_STEPS")
    max_compose_retries: int = Field(default=1, alias="MAX_COMPOSE_RETRIES")

    # --- Agent Harness Circuit-Breakers & Budgets ---
    max_tool_calls: int = Field(default=18, alias="MAX_TOOL_CALLS")
    max_tokens_budget: int = Field(default=28000, alias="MAX_TOKENS_BUDGET")
    max_cost_usd: float = Field(default=0.25, alias="MAX_COST_USD")
    tool_timeout_s: float = Field(default=12.0, alias="TOOL_TIMEOUT_S")
    max_consecutive_tool_errors: int = Field(default=2, alias="MAX_CONSECUTIVE_TOOL_ERRORS")

    # --- Guardrail & Ephemeris Thresholds ---
    strict_corpus_guard: bool = Field(default=False, alias="STRICT_CORPUS_GUARD")
    max_forecast_days: int = Field(default=14, alias="MAX_FORECAST_DAYS")
    min_observable_altitude_deg: float = Field(default=20.0, alias="MIN_OBSERVABLE_ALTITUDE_DEG")
    altitude_tolerance_deg: float = Field(default=5.0, alias="ALTITUDE_TOLERANCE_DEG")
    twilight_margin_minutes: int = Field(default=15, alias="TWILIGHT_MARGIN_MINUTES")
    reference_date: str | None = Field(default=None, alias="REFERENCE_DATE")

    # --- Sky Vision & Plate Solving (ASTAP local / nova.astrometry.net opt-in) ---
    astap_bin: str = Field(default="", alias="ASTAP_BIN")
    astap_db_dir: str = Field(default="", alias="ASTAP_DB_DIR")
    astrometry_api_key: str = Field(default="", alias="ASTROMETRY_API_KEY")
    vision_max_upload_mb: int = Field(default=15, alias="VISION_MAX_UPLOAD_MB")

    # --- Storage Paths ---
    data_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data",
        alias="DATA_DIR",
    )
    sqlite_index_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "index" / "astropilote.sqlite3",
        alias="SQLITE_INDEX_PATH",
    )
    bm25_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "index" / "bm25",
        alias="BM25_PATH",
    )
    vectors_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / "data" / "index" / "vectors.npz",
        alias="VECTORS_PATH",
    )
    eval_offline_mode: bool = Field(default=False, alias="EVAL_OFFLINE_MODE")

    # --- Optional Observability: Arize Phoenix (requires `uv sync --extra tracing`) ---
    phoenix_enabled: bool = Field(default=False, alias="PHOENIX_ENABLED")
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces", alias="PHOENIX_COLLECTOR_ENDPOINT"
    )
    phoenix_project_name: str = Field(default="astropilote", alias="PHOENIX_PROJECT_NAME")

    # --- Web API ---
    cors_origins: str = Field(default="", alias="CORS_ORIGINS")
    rate_limit_rpm: int = Field(default=60, alias="RATE_LIMIT_RPM")

    def get_effective_api_key(self) -> str:
        """Return configured cloud/OpenAI-compatible API key (`LLM_API_KEY` or `ANTHROPIC_API_KEY`)."""
        return (self.llm_api_key or self.anthropic_api_key or "").strip()

    def get_reference_date(self) -> date:
        """Return configured reference date or today's date dynamically."""
        if self.reference_date:
            try:
                return date.fromisoformat(self.reference_date.strip()[:10])
            except ValueError:
                pass
        return date.today()


settings = Settings()
