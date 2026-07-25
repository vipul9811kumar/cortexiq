"""Unit test for the embedder/vector-store version guard (spec 5.3:
query-time and ingest-time embeddings MUST match)."""
import pytest

from src.cortexiq.providers import HashedEmbedder, verify_embedder_manifest


def test_first_call_writes_manifest_and_succeeds(tmp_path):
    embedder = HashedEmbedder(dims=64)
    verify_embedder_manifest(embedder, path=str(tmp_path))
    assert (tmp_path / "embedder_manifest.json").exists()


def test_matching_embedder_on_second_call_is_a_no_op(tmp_path):
    embedder = HashedEmbedder(dims=64)
    verify_embedder_manifest(embedder, path=str(tmp_path))
    verify_embedder_manifest(embedder, path=str(tmp_path))  # should not raise


def test_mismatched_embedder_raises(tmp_path):
    verify_embedder_manifest(HashedEmbedder(dims=64), path=str(tmp_path))

    class _OtherEmbedder(HashedEmbedder):
        pass

    with pytest.raises(RuntimeError, match="Embedder mismatch"):
        verify_embedder_manifest(_OtherEmbedder(dims=64), path=str(tmp_path))


def test_mismatched_dimensions_raises(tmp_path):
    verify_embedder_manifest(HashedEmbedder(dims=64), path=str(tmp_path))
    with pytest.raises(RuntimeError, match="Embedder mismatch"):
        verify_embedder_manifest(HashedEmbedder(dims=32), path=str(tmp_path))
