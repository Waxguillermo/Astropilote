"""Build lightweight local search indexes: SQLite WAL + FTS5, BM25 (`bm25s`), and optional ONNX NumPy vectors.

Zero PyTorch and zero Qdrant required.

Usage:
    uv run python -m astropilote.index.build_index
    uv run python -m astropilote.index.build_index --with-semantic
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

try:
    import bm25s
except ImportError:  # pragma: no cover
    bm25s = None  # type: ignore[assignment]

from astropilote.agent.schemas import Chunk
from astropilote.config import settings
from astropilote.ingest.catalog import build_full_openngc_records


def load_chunks(chunks_path: Path) -> list[Chunk]:
    """Load validated `Chunk` objects from `data/processed/chunks.jsonl`."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found at {chunks_path}. Run `uv run python -m astropilote.ingest.run_ingest` first."
        )
    chunks: list[Chunk] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(Chunk.model_validate_json(line))
    return chunks


def build_bm25_index(chunks: list[Chunk], bm25_dir: Path) -> None:
    """Build and persist a `bm25s` lexical index over `chunks` (with pure-Python fallback if bm25s is absent)."""
    t0 = time.perf_counter()
    if bm25_dir.exists():
        shutil.rmtree(bm25_dir)
    bm25_dir.mkdir(parents=True, exist_ok=True)

    if bm25s is not None and chunks:
        corpus_texts = [c.text for c in chunks]
        corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en")
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens)
        retriever.save(str(bm25_dir))

    meta_path = bm25_dir / "chunks.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(ch.model_dump_json() + "\n")

    elapsed = time.perf_counter() - t0
    print(f"[BM25] Indexed {len(chunks)} chunks into {bm25_dir}/ in {elapsed:.2f}s.")


def build_sqlite_index(
    chunks: list[Chunk],
    sqlite_path: Path,
    raw_dir: Path | None = None,
) -> tuple[int, int]:
    """Build a multi-process-safe SQLite WAL database with FTS5 chunks and full OpenNGC catalog."""
    t0 = time.perf_counter()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_suffix(".sqlite3.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    openngc_records: list[dict] = []
    raw_root = raw_dir or (settings.data_dir / "raw")
    if (raw_root / "NGC.csv").exists():
        openngc_records = build_full_openngc_records(raw_root)

    with closing(sqlite3.connect(tmp_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(
            """
            CREATE TABLE chunks (
                rowid_id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                catalog TEXT NOT NULL,
                object_type TEXT NOT NULL,
                constellation TEXT NOT NULL,
                magnitude REAL,
                narrowband_friendly INTEGER NOT NULL DEFAULT 0,
                chunk_json TEXT NOT NULL
            );
            CREATE INDEX idx_chunks_doc_id ON chunks(doc_id);
            CREATE INDEX idx_chunks_catalog ON chunks(catalog);
            CREATE INDEX idx_chunks_constellation ON chunks(constellation);

            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                title,
                text,
                content='chunks',
                content_rowid='rowid_id',
                tokenize='porter unicode61'
            );

            CREATE TABLE catalog_objects (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                catalog TEXT NOT NULL,
                object_type TEXT NOT NULL,
                constellation TEXT NOT NULL,
                ra_deg REAL,
                dec_deg REAL,
                magnitude REAL,
                surface_brightness REAL,
                size_major_arcmin REAL,
                size_minor_arcmin REAL,
                narrowband_friendly INTEGER NOT NULL DEFAULT 0,
                aliases_text TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE INDEX idx_cat_const ON catalog_objects(constellation);
            CREATE INDEX idx_cat_type ON catalog_objects(object_type);
            CREATE INDEX idx_cat_mag ON catalog_objects(magnitude);

            CREATE TABLE catalog_aliases (
                alias_norm TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                PRIMARY KEY (alias_norm, doc_id)
            );
            CREATE INDEX idx_alias_norm ON catalog_aliases(alias_norm);
            """
        )

        chunk_rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.title,
                c.section,
                c.text,
                c.metadata.catalog,
                c.metadata.object_type,
                c.metadata.constellation or "",
                c.metadata.magnitude,
                1 if c.metadata.narrowband_friendly else 0,
                c.model_dump_json(),
            )
            for c in chunks
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id, doc_id, title, section, text, catalog, object_type,
                constellation, magnitude, narrowband_friendly, chunk_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            chunk_rows,
        )
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")

        obj_rows = []
        alias_rows = []
        for rec in openngc_records:
            meta = rec["metadata"]
            aliases = meta.get("aliases", [])
            obj_rows.append(
                (
                    rec["doc_id"],
                    rec["title"],
                    rec["catalog"],
                    meta.get("object_type", "deep_sky_object"),
                    meta.get("constellation", "UNK"),
                    meta.get("ra_deg"),
                    meta.get("dec_deg"),
                    meta.get("magnitude"),
                    meta.get("surface_brightness"),
                    meta.get("size_major_arcmin"),
                    meta.get("size_minor_arcmin"),
                    1 if meta.get("narrowband_friendly") else 0,
                    " | ".join(aliases),
                    json.dumps(rec, ensure_ascii=False),
                )
            )
            keys = {rec["doc_id"].upper(), rec["title"].upper()}
            for a in aliases:
                up = a.strip().upper()
                if up:
                    keys.add(up)
                    keys.add(up.replace(" ", ""))
            for k in keys:
                alias_rows.append((k, rec["doc_id"]))

        if obj_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO catalog_objects (
                    doc_id, title, catalog, object_type, constellation,
                    ra_deg, dec_deg, magnitude, surface_brightness,
                    size_major_arcmin, size_minor_arcmin, narrowband_friendly,
                    aliases_text, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                obj_rows,
            )
        if alias_rows:
            conn.executemany(
                "INSERT OR IGNORE INTO catalog_aliases (alias_norm, doc_id) VALUES (?, ?)",
                alias_rows,
            )
        conn.commit()

    tmp_path.replace(sqlite_path)
    elapsed = time.perf_counter() - t0
    print(
        f"[SQLite] Indexed {len(chunks)} FTS5 chunks + {len(openngc_records)} OpenNGC objects "
        f"into {sqlite_path} in {elapsed:.2f}s."
    )
    return len(chunks), len(openngc_records)


def build_dense_numpy_index(
    chunks: list[Chunk],
    vectors_path: Path,
    embedding_model_name: str,
) -> None:
    """Optional: encode chunks via `fastembed` ONNX and persist lock-free `float16` NumPy embeddings."""
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError(
            "Optional semantic search requires `fastembed`. Install with: uv sync --extra semantic"
        ) from exc

    t0 = time.perf_counter()
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = TextEmbedding(model_name=embedding_model_name)
    texts = [c.text for c in chunks]
    raw_vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in encoder.embed(texts)])
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    normalized = (raw_vecs / norms).astype(np.float16)
    chunk_ids = np.array([c.chunk_id for c in chunks], dtype=object)

    np.savez_compressed(
        vectors_path,
        embeddings=normalized,
        chunk_ids=chunk_ids,
        model_name=np.array([embedding_model_name], dtype=object),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[Semantic] Indexed {len(chunks)} float16 ONNX vectors (dim={normalized.shape[1]}) "
        f"into {vectors_path} in {elapsed:.2f}s."
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for index construction."""
    parser = argparse.ArgumentParser(
        description="Build lightweight SQLite FTS5, BM25, and optional ONNX semantic indexes."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=settings.data_dir / "processed" / "chunks.jsonl",
        help="Path to input chunks.jsonl",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=settings.embedding_model,
        help=f"ONNX embedding model ID (default: {settings.embedding_model})",
    )
    parser.add_argument(
        "--with-semantic",
        action="store_true",
        help="Also build optional float16 ONNX vector index (requires `uv sync --extra semantic`).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    chunks = load_chunks(args.chunks)
    build_bm25_index(chunks, settings.bm25_path)
    build_sqlite_index(chunks, settings.sqlite_index_path, raw_dir=settings.data_dir / "raw")
    if args.with_semantic:
        build_dense_numpy_index(
            chunks=chunks,
            vectors_path=settings.vectors_path,
            embedding_model_name=args.embedding_model,
        )


if __name__ == "__main__":
    main()
