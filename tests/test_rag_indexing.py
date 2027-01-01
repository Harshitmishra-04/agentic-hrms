import numpy as np
import pytest

from app.services.rag_service import (
    POLICIES_DIR,
    RAGService,
    chunk_text,
    extract_policy_chunks,
    index_policy_documents,
)


class _DeterministicFakeEmbedder:
    """Fast deterministic bag-of-characters embedder for offline unit tests."""

    def __init__(self, dim: int = 8):
        self.dim = dim
        self.encode_calls = 0

    def encode(self, texts):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=float)
            for idx, ch in enumerate(text.lower()):
                vec[idx % self.dim] += (ord(ch) % 13) + 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.array(vectors)


class _FakeReranker:
    def predict(self, pairs):
        # Prefer pairs with higher token overlap with the query
        scores = []
        for query, doc in pairs:
            q_tokens = set(query.lower().split())
            d_tokens = set(doc.lower().split())
            scores.append(float(len(q_tokens & d_tokens)))
        return np.array(scores)


def test_chunk_text_creates_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # Overlap check: trailing chars of chunk 0 should appear near start of chunk 1
    assert chunks[0][-15:] in chunks[1]


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, chunk_overlap=50)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, chunk_overlap=-1)


def test_extract_policy_chunks_has_consistent_metadata():
    records = extract_policy_chunks(policies_dir=POLICIES_DIR, chunk_size=500, chunk_overlap=50)
    assert len(records) >= 4
    seen_ids = set()
    seen_files = set()
    for rec in records:
        assert rec["id"] not in seen_ids
        seen_ids.add(rec["id"])
        meta = rec["metadata"]
        assert "source_file" in meta and meta["source_file"].endswith(".pdf")
        assert isinstance(meta["chunk_id"], int) and meta["chunk_id"] >= 0
        assert isinstance(meta["document_id"], str) and meta["document_id"]
        assert meta["chunk_size"] == 500
        assert meta["chunk_overlap"] == 50
        seen_files.add(meta["source_file"])
    assert {"leave_policy.pdf", "payroll_policy.pdf", "remote_work_policy.pdf", "learning_policy.pdf"}.issubset(
        seen_files
    )


def test_fresh_empty_collection_initializes_and_retrieves(tmp_path):
    chroma_dir = str(tmp_path / "fresh_chroma")
    embedder = _DeterministicFakeEmbedder()
    reranker = _FakeReranker()

    service = RAGService(
        chroma_dir=chroma_dir,
        policies_dir=POLICIES_DIR,
        collection_name="test_hr_policies",
        embedding_model=embedder,
        reranker=reranker,
        openai_client=None,
    )

    count_after_init = service.collection.count()
    assert count_after_init >= 4
    assert len(service.documents) == count_after_init

    result = service.ask("What is the leave policy?", top_k=3)
    assert result["sources"]
    for src in result["sources"]:
        meta = src["metadata"]
        assert meta["source_file"].endswith(".pdf")
        assert "chunk_id" in meta
        assert "document_id" in meta


def test_repeated_initialization_is_idempotent_without_duplicates(tmp_path):
    chroma_dir = str(tmp_path / "idempotent_chroma")
    embedder = _DeterministicFakeEmbedder()
    reranker = _FakeReranker()

    first = RAGService(
        chroma_dir=chroma_dir,
        policies_dir=POLICIES_DIR,
        collection_name="test_hr_policies",
        embedding_model=embedder,
        reranker=reranker,
        openai_client=None,
    )
    first_count = first.collection.count()
    encode_calls_after_first = embedder.encode_calls

    # Second initialization should detect existing collection and skip re-embedding
    second = RAGService(
        chroma_dir=chroma_dir,
        policies_dir=POLICIES_DIR,
        collection_name="test_hr_policies",
        embedding_model=embedder,
        reranker=reranker,
        openai_client=None,
    )
    assert second.collection.count() == first_count
    assert embedder.encode_calls == encode_calls_after_first

    # Explicit non-forced call returns 0 and preserves count
    added = index_policy_documents(second.collection, embedder, policies_dir=POLICIES_DIR)
    assert added == 0
    assert second.collection.count() == first_count


def test_empty_policies_directory_handled_gracefully(tmp_path):
    empty_policies = tmp_path / "empty_policies"
    empty_policies.mkdir()
    chroma_dir = str(tmp_path / "empty_chroma")

    service = RAGService(
        chroma_dir=chroma_dir,
        policies_dir=str(empty_policies),
        collection_name="empty_test",
        embedding_model=_DeterministicFakeEmbedder(),
        reranker=_FakeReranker(),
        openai_client=None,
    )
    assert service.collection.count() == 0
    assert service.documents == []

    result = service.ask("What is the leave policy?", top_k=3)
    assert result["sources"] == []
    assert "no hr policy documents" in result["answer"].lower()
