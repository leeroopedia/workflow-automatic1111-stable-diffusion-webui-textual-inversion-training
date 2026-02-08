"""Tests for the Embedding model and creation functions."""

import os
import tempfile

import torch

from src.models.embedding import Embedding, create_embedding


def test_embedding_creation():
    """Test creating a new embedding with default parameters."""
    with tempfile.TemporaryDirectory() as tmpdir:
        emb = create_embedding(
            name="test-concept",
            num_vectors_per_token=2,
            embedding_dir=tmpdir,
            embedding_dim=768,
        )

        assert emb.name == "test-concept"
        assert emb.num_vectors == 2
        assert emb.embedding_dim == 768
        assert emb.step == 0
        assert emb.vec.shape == (2, 768)
        assert os.path.exists(emb.filename)


def test_embedding_save_load():
    """Test round-trip save and load of an embedding."""
    with tempfile.TemporaryDirectory() as tmpdir:
        vec = torch.randn(3, 768)
        emb = Embedding(vec=vec, name="roundtrip-test", step=42)
        emb.sd_checkpoint = "abc123"
        emb.sd_checkpoint_name = "test-model"

        path = os.path.join(tmpdir, "roundtrip-test.pt")
        emb.save(path)

        loaded = Embedding.load(path)
        assert loaded.name == "roundtrip-test"
        assert loaded.step == 42
        assert loaded.num_vectors == 3
        assert loaded.embedding_dim == 768
        assert loaded.sd_checkpoint == "abc123"
        assert torch.allclose(loaded.vec, vec)


def test_embedding_checksum():
    """Test that checksum is deterministic."""
    vec = torch.tensor([[1.0, 2.0, 3.0]])
    emb = Embedding(vec=vec, name="checksum-test")

    h1 = emb.checksum()
    h2 = emb.checksum()
    assert h1 == h2
    assert len(h1) == 8


def test_embedding_overwrite_protection():
    """Test that overwrite protection works."""
    with tempfile.TemporaryDirectory() as tmpdir:
        create_embedding(name="protected", num_vectors_per_token=1, embedding_dir=tmpdir)

        try:
            create_embedding(
                name="protected",
                num_vectors_per_token=1,
                overwrite_old=False,
                embedding_dir=tmpdir,
            )
            assert False, "Should have raised FileExistsError"
        except FileExistsError:
            pass

        # Should succeed with overwrite_old=True
        create_embedding(
            name="protected",
            num_vectors_per_token=1,
            overwrite_old=True,
            embedding_dir=tmpdir,
        )
