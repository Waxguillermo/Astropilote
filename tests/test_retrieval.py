"""Unit tests for Reciprocal Rank Fusion (RRF), MetadataFilter, BM25, and SQLite WAL FTS5 retrieval."""

from __future__ import annotations

from pathlib import Path

from astropilote.agent.schemas import Chunk, ChunkMetadata
from astropilote.index.build_index import build_bm25_index, build_sqlite_index
from astropilote.retrieval.hybrid import (
    HybridRetriever,
    MetadataFilter,
    reciprocal_rank_fusion,
    strip_chunk_header,
)


def _make_chunk(cid: str, doc_id: str, text: str, const: str = "AND", nb: bool = False) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=f"Object {doc_id}",
        section="Overview",
        text=text,
        metadata=ChunkMetadata(
            doc_id=doc_id,
            catalog="Messier",
            object_type="galaxy" if not nb else "planetary_nebula",
            constellation=const,
            magnitude=5.0,
            size_major_arcmin=30.0,
            narrowband_friendly=nb,
        ),
    )


def test_strip_chunk_header_single_source_of_truth() -> None:
    raw = "[M031 | Andromeda Galaxy | Type: galaxy]\nSection: Observation\nBright spiral galaxy."
    assert strip_chunk_header(raw) == "Bright spiral galaxy."


def test_reciprocal_rank_fusion() -> None:
    """Verify that RRF boosts chunks appearing near the top of both ranked lists."""
    c1 = _make_chunk("M031#0", "M031", "Andromeda Galaxy spiral in Andromeda")
    c2 = _make_chunk("M027#0", "M027", "Dumbbell Nebula planetary nebula in Vulpecula", "VUL", True)
    c3 = _make_chunk("M013#0", "M013", "Hercules Globular Cluster in Hercules", "HER")

    fused = reciprocal_rank_fusion([[c1, c2], [c2, c3]], rrf_k=60, top_k=3)
    assert fused[0].chunk_id == "M027#0"
    assert len(fused) == 3


def test_bm25_and_sqlite_fts5_with_metadata_filters(tmp_path: Path) -> None:
    """Verify lock-free SQLite FTS5 + BM25 indexing and querying with metadata filters."""
    chunks = [
        _make_chunk(
            "M031#0",
            "M031",
            "[M031 | Andromeda Galaxy]\nBright spiral galaxy in Andromeda visible to the naked eye.",
            const="AND",
            nb=False,
        ),
        _make_chunk(
            "M027#0",
            "M027",
            "[M027 | Dumbbell Nebula]\nPlanetary nebula in Vulpecula ideal for narrowband OIII filter.",
            const="VUL",
            nb=True,
        ),
    ]
    bm25_dir = tmp_path / "bm25"
    sqlite_path = tmp_path / "astropilote.sqlite3"
    build_bm25_index(chunks, bm25_dir)
    n_chunks, _ = build_sqlite_index(chunks, sqlite_path, raw_dir=tmp_path)
    assert n_chunks == 2

    retriever = HybridRetriever(bm25_dir=bm25_dir, sqlite_path=sqlite_path)
    hits_fts = retriever.search("narrowband OIII planetary nebula", top_k=2, mode="fts5")
    assert len(hits_fts) >= 1
    assert hits_fts[0].doc_id == "M027"

    hits_hybrid = retriever.search("narrowband OIII planetary nebula", top_k=2, mode="hybrid")
    assert len(hits_hybrid) >= 1
    assert hits_hybrid[0].doc_id == "M027"

    nb_filter = MetadataFilter(narrowband_only=True)
    filtered = retriever.search("galaxy or nebula", top_k=2, mode="hybrid", filters=nb_filter)
    assert all(c.metadata.narrowband_friendly for c in filtered)
