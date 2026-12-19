"""Lightweight lock-free retrieval engine: SQLite FTS5 + BM25 + optional ONNX NumPy semantic fusion.

Zero PyTorch and zero Qdrant lock files required.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from astropilote.agent.schemas import CatalogName, Chunk, ChunkMetadata
from astropilote.config import settings

try:
    import bm25s
except ImportError:  # pragma: no cover
    bm25s = None  # type: ignore[assignment]

_GALAXY_OBJECT_TYPES: tuple[str, ...] = ("galaxy", "galaxy_pair", "galaxy_triplet")

_CHUNK_HEADER_RE = re.compile(r"^\[[^\n]*\]\s*\n(?:Section:\s*[^\n]*\n)?")
_FR_ACCENT_RE = re.compile(r"[àâäçéèêëîïôöùûüÿœæ]", re.IGNORECASE)
_FR_ELISION_RE = re.compile(r"\b(?:l|d|qu|c|n|s|j)['’](?=\w)", re.IGNORECASE)

_FR_INDICATOR_WORDS: frozenset[str] = frozenset(
    {
        "le",
        "la",
        "les",
        "de",
        "du",
        "des",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "pourquoi",
        "comment",
        "est-ce",
        "nebuleuse",
        "nébuleuse",
        "etoile",
        "étoile",
        "galaxie",
        "amas",
        "lunette",
        "telescope",
        "télescope",
        "pose",
        "poses",
        "darks",
        "biais",
        "monture",
        "oculaire",
        "jumelles",
        "empilement",
    }
)

_FR_STOPWORDS: frozenset[str] = frozenset(
    {
        "de",
        "la",
        "le",
        "les",
        "du",
        "des",
        "un",
        "une",
        "et",
        "ou",
        "dans",
        "sur",
        "pour",
        "avec",
        "par",
        "est",
        "ce",
        "cette",
        "ces",
        "que",
        "qui",
        "quoi",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "pourquoi",
        "comment",
        "quand",
        "combien",
        "au",
        "aux",
        "ne",
        "pas",
        "sont",
        "faut",
        "peut",
        "qu",
        "l",
        "d",
    }
)

_FR_TO_EN_ASTRO: tuple[tuple[str, str], ...] = (
    ("échelle de bortle", "bortle scale light pollution"),
    ("echelle de bortle", "bortle scale light pollution"),
    ("pollution lumineuse", "light pollution bortle scale"),
    ("vision décalée", "averted vision"),
    ("vision decalee", "averted vision"),
    ("vision nocturne", "dark adaptation scotopic vision"),
    ("adaptation à l'obscurité", "dark adaptation"),
    ("mise en station", "polar alignment equatorial mount"),
    ("monture équatoriale", "equatorial mount"),
    ("monture equatoriale", "equatorial mount"),
    ("monture azimutale", "altazimuth mount"),
    ("suivi sidéral", "sidereal tracking autoguiding"),
    ("autoguidage", "autoguiding"),
    ("temps de pose", "exposure time sub-exposure"),
    ("images de calibration", "calibration frames dark flat bias"),
    ("trame de dark", "dark frame"),
    ("darks", "dark frame calibration"),
    ("flats", "flat-field correction calibration"),
    ("offsets", "bias frame calibration"),
    ("empilement", "image stacking astrophotography"),
    ("filtre bande étroite", "narrowband filter h-alpha oiii"),
    ("filtre bande etroite", "narrowband filter h-alpha oiii"),
    ("bande étroite", "narrowband filter h-alpha oiii"),
    ("bande etroite", "narrowband filter h-alpha oiii"),
    ("filtre dual-band", "dual-band narrowband filter"),
    ("nébuleuse planétaire", "planetary nebula"),
    ("nebuleuse planetaire", "planetary nebula"),
    ("nébuleuse en émission", "emission nebula"),
    ("nebuleuse en emission", "emission nebula"),
    ("nébuleuse par réflexion", "reflection nebula"),
    ("nebuleuse par reflexion", "reflection nebula"),
    ("nébuleuse obscure", "dark nebula"),
    ("nebuleuse obscure", "dark nebula"),
    ("nébuleuse", "nebula"),
    ("nebuleuse", "nebula"),
    ("amas globulaire", "globular cluster"),
    ("amas ouvert", "open cluster"),
    ("rémanent de supernova", "supernova remnant"),
    ("remanent de supernova", "supernova remnant"),
    ("galaxie spirale", "spiral galaxy"),
    ("galaxie", "galaxy"),
    ("andromède", "andromeda"),
    ("andromede", "andromeda"),
    ("pléiades", "pleiades"),
    ("pleiades", "pleiades"),
    ("tête de cheval", "horsehead nebula"),
    ("tete de cheval", "horsehead nebula"),
    ("voile", "veil nebula"),
    ("dentelles du cygne", "veil nebula"),
    ("lagune", "lagoon nebula"),
    ("trifide", "trifid nebula"),
    ("haltère", "dumbbell nebula"),
    ("haltere", "dumbbell nebula"),
    ("anneau de la lyre", "ring nebula"),
    ("tourbillon", "whirlpool galaxy"),
    ("sombrero", "sombrero galaxy"),
    ("rosette", "rosette nebula"),
    ("amérique du nord", "north america nebula"),
    ("amerique du nord", "north america nebula"),
    ("pélican", "pelican nebula"),
    ("pelican", "pelican nebula"),
    ("coeur", "heart nebula"),
    ("cœur", "heart nebula"),
    ("âme", "soul nebula"),
    ("flamme", "flame nebula"),
    ("lunette", "refractor telescope"),
    ("télescope", "telescope"),
    ("telescope", "telescope"),
    ("oculaire", "eyepiece"),
    ("jumelles", "binoculars"),
    ("focale", "focal length"),
    ("ouverture", "aperture"),
    ("champ de vision", "field of view"),
    ("échantillonnage", "pixel scale sampling"),
    ("echantillonnage", "pixel scale sampling"),
    ("turbulence", "astronomical seeing"),
    ("transparence", "sky transparency"),
    ("crépuscule", "twilight"),
    ("crepuscule", "twilight"),
    ("lune", "moon"),
    ("étoile", "star"),
    ("etoile", "star"),
    ("magnitude", "magnitude"),
    ("constellation", "constellation"),
)


def strip_chunk_header(text: str) -> str:
    """Single Source of Truth to strip the `[DOC_ID | Title ...]` and `Section:` prefix from a chunk."""
    return _CHUNK_HEADER_RE.sub("", text, count=1).strip()


def translate_french_astro_query(query: str) -> str:
    """Expand common French astronomy terms to English equivalents for English-corpus retrieval."""
    raw = (query or "").strip()
    if not raw:
        return raw
    low = raw.lower()
    tokens = set(re.findall(r"[a-zàâäçéèêëîïôöùûüÿœæ'-]+", low))
    if not (_FR_ACCENT_RE.search(low) or (tokens & _FR_INDICATOR_WORDS)):
        return raw

    translated = _FR_ELISION_RE.sub(" ", low)
    matched_en: list[str] = []
    for fr_term, en_term in _FR_TO_EN_ASTRO:
        if fr_term in translated:
            matched_en.append(en_term)
            translated = translated.replace(fr_term, f" {en_term} ")

    kept_words = [
        w for w in re.findall(r"[a-z0-9-]+", translated) if w not in _FR_STOPWORDS and len(w) > 1
    ]
    if not matched_en:
        return raw
    return " ".join(dict.fromkeys(kept_words + " ".join(matched_en).split()))


@dataclass
class MetadataFilter:
    """Optional structured filters applied during catalog search."""

    catalog: CatalogName | None = None
    object_type: str | None = None
    constellation: str | None = None
    max_magnitude: float | None = None
    narrowband_only: bool = False
    exclude_catalog: CatalogName | None = None

    def matches(self, meta: ChunkMetadata) -> bool:
        """Return True iff `meta` satisfies all active filter criteria."""
        if self.exclude_catalog and meta.catalog == self.exclude_catalog:
            return False
        if self.catalog and meta.catalog != self.catalog:
            return False
        if self.object_type:
            if self.object_type == "galaxy":
                if meta.object_type not in _GALAXY_OBJECT_TYPES:
                    return False
            elif meta.object_type != self.object_type:
                return False
        if self.constellation and meta.constellation.upper() != self.constellation.upper():
            return False
        if self.max_magnitude is not None:
            if meta.magnitude is None or meta.magnitude > self.max_magnitude:
                return False
        if self.narrowband_only and not meta.narrowband_friendly:
            return False
        return True

    def is_empty(self) -> bool:
        return not any(
            [
                self.catalog,
                self.object_type,
                self.constellation,
                self.max_magnitude is not None,
                self.narrowband_only,
                self.exclude_catalog,
            ]
        )


def reciprocal_rank_fusion(
    ranked_lists: list[list[Chunk]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[Chunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion: `score = sum(1 / (k + rank))`."""
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for rlist in ranked_lists:
        for rank, ch in enumerate(rlist, start=1):
            scores[ch.chunk_id] = scores.get(ch.chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            if ch.chunk_id not in chunks_by_id:
                chunks_by_id[ch.chunk_id] = ch

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    fused: list[Chunk] = []
    for cid, score in ordered:
        ch = chunks_by_id[cid].model_copy(update={"score": round(score, 6)})
        fused.append(ch)
    return fused


def _fallback_bm25_scores(query: str, chunks: list[Chunk]) -> list[tuple[int, float]]:
    """Pure-Python BM25 fallback when `bm25s` index files are absent."""
    q_terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1]
    if not q_terms or not chunks:
        return []
    docs_tokens = [re.findall(r"[a-z0-9]+", c.text.lower()) for c in chunks]
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for d in docs_tokens:
        for term in set(d):
            df[term] += 1

    k1, b = 1.5, 0.75
    scored: list[tuple[int, float]] = []
    for idx, d in enumerate(docs_tokens):
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for t in q_terms:
            if tf[t] == 0:
                continue
            idf = math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            score += (
                idf * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
            )
        if score > 0:
            scored.append((idx, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def _fts5_query_string(query: str) -> str:
    """Convert a free-text query into a safe SQLite FTS5 `OR` query string."""
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", query) if len(t) >= 2]
    if not tokens:
        return ""
    # Deduplicate while preserving order, quote each token safely for FTS5
    seen = list(dict.fromkeys(tokens))[:16]
    return " OR ".join(f'"{tok}"' for tok in seen)


class HybridRetriever:
    """Lock-free retrieval combining SQLite FTS5, BM25 (`bm25s`), and optional ONNX NumPy vectors."""

    def __init__(
        self,
        bm25_dir: Path | None = None,
        sqlite_path: Path | None = None,
        vectors_path: Path | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.bm25_dir = bm25_dir or settings.bm25_path
        self.sqlite_path = sqlite_path or settings.sqlite_index_path
        self.vectors_path = vectors_path or settings.vectors_path
        self.embedding_model = embedding_model or settings.embedding_model

        self._bm25_lock = threading.Lock()
        self._bm25_retriever: Any = None
        self._chunks: list[Chunk] = []
        self._chunks_by_id: dict[str, Chunk] = {}

        self._dense_lock = threading.Lock()
        self._dense_loaded = False
        self._dense_embeddings: np.ndarray | None = None
        self._dense_chunk_ids: list[str] = []
        self._fastembed_model: Any = None

    def _ensure_bm25_loaded(self) -> None:
        if self._chunks:
            return
        with self._bm25_lock:
            if self._chunks:
                return
            meta_path = self.bm25_dir / "chunks.jsonl"
            if not meta_path.exists():
                processed_chunks = settings.data_dir / "processed" / "chunks.jsonl"
                if not processed_chunks.exists():
                    from astropilote.ingest.run_ingest import run_pipeline

                    run_pipeline(offline_fallback=True)
                if processed_chunks.exists():
                    from astropilote.index.build_index import (
                        build_bm25_index,
                        build_sqlite_index,
                        load_chunks,
                    )

                    loaded = load_chunks(processed_chunks)
                    build_bm25_index(loaded, self.bm25_dir)
                    if not self.sqlite_path.exists():
                        build_sqlite_index(
                            loaded, self.sqlite_path, raw_dir=settings.data_dir / "raw"
                        )
            if meta_path.exists():
                with meta_path.open("r", encoding="utf-8") as f:
                    self._chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
                self._chunks_by_id = {c.chunk_id: c for c in self._chunks}
            if bm25s is not None and (self.bm25_dir / "vocab.index.json").exists():
                try:
                    self._bm25_retriever = bm25s.BM25.load(str(self.bm25_dir), load_corpus=False)
                except Exception:
                    self._bm25_retriever = None

    def _ensure_dense_loaded(self) -> bool:
        """Lazily load optional `fastembed` ONNX model + `float16` NumPy matrix if available."""
        if self._dense_loaded:
            return self._dense_embeddings is not None and self._fastembed_model is not None
        with self._dense_lock:
            if self._dense_loaded:
                return self._dense_embeddings is not None and self._fastembed_model is not None
            self._dense_loaded = True
            if not self.vectors_path.exists():
                return False
            try:
                from fastembed import TextEmbedding

                data = np.load(self.vectors_path, allow_pickle=True)
                self._dense_embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                self._dense_chunk_ids = [str(x) for x in data["chunk_ids"].tolist()]
                model_name = (
                    str(data["model_name"][0])
                    if "model_name" in data and len(data["model_name"]) > 0
                    else self.embedding_model
                )
                self._fastembed_model = TextEmbedding(model_name=model_name)
                return True
            except Exception:
                self._dense_embeddings = None
                self._fastembed_model = None
                return False

    def search_fts5(
        self,
        query: str,
        top_k: int = 20,
        filters: MetadataFilter | None = None,
    ) -> list[Chunk]:
        """Fast multi-process SQLite FTS5 BM25 search with SQL metadata pushdown."""
        if not self.sqlite_path.exists():
            return []
        fts_q = _fts5_query_string(query)
        if not fts_q:
            return []

        where_clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_q]
        if filters:
            if filters.exclude_catalog:
                where_clauses.append("c.catalog != ?")
                params.append(filters.exclude_catalog)
            if filters.catalog:
                where_clauses.append("c.catalog = ?")
                params.append(filters.catalog)
            if filters.object_type:
                if filters.object_type == "galaxy":
                    where_clauses.append(
                        "c.object_type IN ('galaxy', 'galaxy_pair', 'galaxy_triplet')"
                    )
                else:
                    where_clauses.append("c.object_type = ?")
                    params.append(filters.object_type)
            if filters.constellation:
                where_clauses.append("UPPER(c.constellation) = ?")
                params.append(filters.constellation.upper())
            if filters.max_magnitude is not None:
                where_clauses.append("c.magnitude IS NOT NULL AND c.magnitude <= ?")
                params.append(filters.max_magnitude)
            if filters.narrowband_only:
                where_clauses.append("c.narrowband_friendly = 1")

        sql = (
            "SELECT c.chunk_json, bm25(chunks_fts) AS rank_score "
            "FROM chunks_fts JOIN chunks c ON c.rowid_id = chunks_fts.rowid "
            f"WHERE {' AND '.join(where_clauses)} "
            "ORDER BY rank_score ASC LIMIT ?"
        )
        params.append(top_k)

        try:
            with closing(sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True)) as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error:
            return []

        results: list[Chunk] = []
        for chunk_json, rank_score in rows:
            ch = Chunk.model_validate_json(chunk_json)
            # FTS5 bm25() returns negative scores (more negative = better match)
            pos_score = round(abs(float(rank_score or 0.0)), 6)
            results.append(ch.model_copy(update={"score": pos_score}))
        return results

    def search_bm25(
        self,
        query: str,
        top_k: int = 20,
        filters: MetadataFilter | None = None,
    ) -> list[Chunk]:
        """Lexical BM25 retrieval (`bm25s` or pure-Python fallback) with metadata filtering."""
        self._ensure_bm25_loaded()
        if not self._chunks:
            return []

        has_filters = filters is not None and not filters.is_empty()
        candidate_k = min(len(self._chunks), top_k * 8 if has_filters else top_k * 2)

        ranked_pairs: list[tuple[int, float]] = []
        if self._bm25_retriever is not None and bm25s is not None:
            q_tokens = bm25s.tokenize([query], stopwords="en")
            results, scores = self._bm25_retriever.retrieve(q_tokens, k=max(1, candidate_k))
            for idx, sc in zip(results[0], scores[0], strict=True):
                if float(sc) > 0:
                    ranked_pairs.append((int(idx), float(sc)))
        else:
            ranked_pairs = _fallback_bm25_scores(query, self._chunks)[:candidate_k]

        hits: list[Chunk] = []
        for idx, score in ranked_pairs:
            if idx < 0 or idx >= len(self._chunks):
                continue
            ch = self._chunks[idx]
            if filters and not filters.matches(ch.metadata):
                continue
            hits.append(ch.model_copy(update={"score": round(score, 6)}))
            if len(hits) >= top_k:
                break

        # If metadata filters are set and lexical query had no direct hits, surface matching catalog chunks
        if not hits and has_filters:
            for ch in self._chunks:
                if filters and filters.matches(ch.metadata):
                    hits.append(ch.model_copy(update={"score": 0.01}))
                    if len(hits) >= top_k:
                        break
        return hits

    def search_dense(
        self,
        query: str,
        top_k: int = 20,
        filters: MetadataFilter | None = None,
    ) -> list[Chunk]:
        """Optional lock-free ONNX + NumPy cosine similarity search (requires `[semantic]` extra)."""
        self._ensure_bm25_loaded()
        if not self._ensure_dense_loaded() or self._dense_embeddings is None:
            return []

        q_vec = np.asarray(next(iter(self._fastembed_model.embed([query]))), dtype=np.float32)
        norm = float(np.linalg.norm(q_vec))
        if norm > 0:
            q_vec = q_vec / norm

        sims = self._dense_embeddings @ q_vec
        has_filters = filters is not None and not filters.is_empty()
        k_scan = min(len(sims), top_k * 8 if has_filters else top_k)
        top_indices = np.argsort(sims)[::-1][:k_scan]

        hits: list[Chunk] = []
        for idx in top_indices:
            cid = self._dense_chunk_ids[int(idx)]
            ch = self._chunks_by_id.get(cid)
            if ch is None:
                continue
            if filters and not filters.matches(ch.metadata):
                continue
            hits.append(ch.model_copy(update={"score": round(float(sims[int(idx)]), 6)}))
            if len(hits) >= top_k:
                break
        return hits

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: Literal["hybrid", "bm25", "dense", "fts5"] = "hybrid",
        filters: MetadataFilter | None = None,
        use_reranker: bool | None = None,
    ) -> list[Chunk]:
        """Search the astronomy corpus with SQLite FTS5, BM25, and optional ONNX dense RRF fusion."""
        _ = use_reranker  # Cross-encoder removed (benchmarks showed BM25 beats it in MRR & 348x faster)
        k = top_k or settings.final_top_k
        effective_query = translate_french_astro_query(query)

        if mode == "bm25":
            return self.search_bm25(effective_query, top_k=k, filters=filters)
        if mode == "fts5":
            return self.search_fts5(effective_query, top_k=k, filters=filters)
        if mode == "dense":
            dense_hits = self.search_dense(effective_query, top_k=k, filters=filters)
            return dense_hits or self.search_bm25(effective_query, top_k=k, filters=filters)

        lists_to_fuse: list[list[Chunk]] = []
        fts_hits = self.search_fts5(effective_query, top_k=settings.bm25_top_k, filters=filters)
        if fts_hits:
            lists_to_fuse.append(fts_hits)

        bm25_hits = self.search_bm25(effective_query, top_k=settings.bm25_top_k, filters=filters)
        if bm25_hits:
            lists_to_fuse.append(bm25_hits)

        if settings.use_semantic_search and self.vectors_path.exists():
            dense_hits = self.search_dense(
                effective_query, top_k=settings.dense_top_k, filters=filters
            )
            if dense_hits:
                lists_to_fuse.append(dense_hits)

        if not lists_to_fuse:
            return []
        if len(lists_to_fuse) == 1:
            return lists_to_fuse[0][:k]
        return reciprocal_rank_fusion(lists_to_fuse, rrf_k=settings.rrf_k, top_k=k)
