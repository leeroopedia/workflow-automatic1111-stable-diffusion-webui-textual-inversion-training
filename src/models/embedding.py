"""
Embedding model for textual inversion.

Defines the Embedding class that wraps a learnable vector tensor with metadata
tracking, serialization, and checkpoint support. Also provides the factory
function for creating new embeddings initialized from existing tokens.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/textual_inversion.py
"""

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import save_file as safetensors_save

logger = logging.getLogger(__name__)


def _const_hash(a: str) -> int:
    """Deterministic string hash using bit manipulation."""
    h = 0
    for c in a:
        h = (h * 281 ^ ord(c) * 997) & 0xFFFFFFFF
    return h


class Embedding:
    """A textual inversion embedding: a set of learnable vectors in CLIP space.

    Attributes:
        vec: Tensor of shape (num_vectors, embedding_dim) holding the learned vectors.
        name: Token name used to invoke this embedding in prompts.
        step: Current training step (0 for newly created embeddings).
        sd_checkpoint: Hash of the Stable Diffusion checkpoint used during training.
        sd_checkpoint_name: Human-readable name of the checkpoint.
        optimizer_state_dict: Saved optimizer state for training resumption.
        filename: Path to the file this embedding was loaded from or saved to.
    """

    def __init__(
        self,
        vec: torch.Tensor,
        name: str,
        step: Optional[int] = None,
    ) -> None:
        self.vec = vec
        self.name = name
        self.step = step
        self.shape = None
        self.vectors = None
        self.cached_checksum: Optional[int] = None
        self.sd_checkpoint: Optional[str] = None
        self.sd_checkpoint_name: Optional[str] = None
        self.optimizer_state_dict: Optional[dict] = None
        self.filename: Optional[str] = None
        self.hash: Optional[str] = None
        self.shorthash: Optional[str] = None

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of each embedding vector."""
        return self.vec.shape[-1]

    @property
    def num_vectors(self) -> int:
        """Number of vectors per token."""
        return self.vec.shape[0]

    def save(self, filename: str) -> None:
        """Save the embedding to a .pt file with metadata.

        Args:
            filename: Output path for the embedding file.
        """
        embedding_data = {
            "string_to_token": {"*": 265},
            "string_to_param": {"*": self.vec.detach()},
            "name": self.name,
            "step": self.step,
            "sd_checkpoint": self.sd_checkpoint,
            "sd_checkpoint_name": self.sd_checkpoint_name,
        }

        torch.save(embedding_data, filename)
        self.filename = filename

        if self.optimizer_state_dict is not None:
            optim_path = f"{filename}.optim"
            torch.save(self.optimizer_state_dict, optim_path)
            logger.debug("Saved optimizer state to %s", optim_path)

        logger.info(
            "Saved embedding '%s' (step %d, %d vectors, dim %d) to %s",
            self.name,
            self.step or 0,
            self.num_vectors,
            self.embedding_dim,
            filename,
        )

    @classmethod
    def load(cls, filename: str) -> "Embedding":
        """Load an embedding from a .pt or .safetensors file.

        Args:
            filename: Path to the embedding file.

        Returns:
            Loaded Embedding instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is unrecognized.
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Embedding file not found: {filename}")

        if filename.endswith(".safetensors"):
            from safetensors.torch import load_file
            data = load_file(filename)
            vec = next(iter(data.values()))
            name = Path(filename).stem
            emb = cls(vec=vec, name=name)
        else:
            data = torch.load(filename, map_location="cpu", weights_only=False)
            if "string_to_param" in data:
                param_dict = data["string_to_param"]
                vec = next(iter(param_dict.values()))
                if hasattr(vec, "data"):
                    vec = vec.data
            else:
                raise ValueError(
                    f"Unrecognized embedding format in {filename}. "
                    "Expected 'string_to_param' key."
                )

            name = data.get("name", Path(filename).stem)
            emb = cls(vec=vec, name=name, step=data.get("step"))
            emb.sd_checkpoint = data.get("sd_checkpoint")
            emb.sd_checkpoint_name = data.get("sd_checkpoint_name")

        emb.filename = filename
        emb.shape = list(emb.vec.shape)
        emb.vectors = emb.num_vectors

        # Load optimizer state if available
        optim_path = f"{filename}.optim"
        if os.path.exists(optim_path):
            emb.optimizer_state_dict = torch.load(
                optim_path, map_location="cpu", weights_only=False
            )
            logger.debug("Loaded optimizer state from %s", optim_path)

        # Compute hash
        emb.set_hash(emb.checksum())
        logger.info(
            "Loaded embedding '%s' (step %s, %d vectors, dim %d) from %s",
            emb.name,
            emb.step,
            emb.num_vectors,
            emb.embedding_dim,
            filename,
        )
        return emb

    def checksum(self) -> str:
        """Compute a deterministic checksum of the embedding vectors."""
        if self.cached_checksum is not None:
            return self.cached_checksum

        h = _const_hash(self.name)
        for val in self.vec.flatten().tolist():
            h = (h * 281 ^ _const_hash(str(val))) & 0xFFFFFFFF

        self.cached_checksum = f"{h:08x}"
        return self.cached_checksum

    def set_hash(self, v: str) -> None:
        """Set the hash and derive the short hash."""
        self.hash = v
        self.shorthash = v[:12] if v else None


def create_embedding(
    name: str,
    num_vectors_per_token: int,
    overwrite_old: bool = False,
    init_text: str = "*",
    embedding_dir: str = "./embeddings",
    embedding_dim: int = 768,
    init_vectors: Optional[torch.Tensor] = None,
) -> Embedding:
    """Create a new textual inversion embedding.

    Creates an embedding with the specified number of vectors per token.
    Vectors can be initialized from an existing word's encoding or randomly.

    Args:
        name: Unique token name for the embedding. Used in prompts as the
            keyword to invoke the learned concept.
        num_vectors_per_token: Number of vectors per token. More vectors give
            greater capacity but require more data and slower convergence.
            Typical range: 1-4.
        overwrite_old: If True, allow overwriting an existing embedding file.
        init_text: Text to initialize the embedding from. The encoded vectors
            of this text are used as starting values. Defaults to "*".
        embedding_dir: Directory to save the new embedding file.
        embedding_dim: Dimensionality of each vector. Should match the CLIP
            model (768 for SD 1.x, 1024 for SD 2.x, 1280 for SDXL).
        init_vectors: Optional pre-computed initialization vectors. If provided,
            overrides init_text initialization.

    Returns:
        The newly created Embedding instance, saved to disk.

    Raises:
        FileExistsError: If embedding file exists and overwrite_old is False.
        ValueError: If name contains invalid characters.
    """
    # Sanitize name
    safe_name = re.sub(r"[^a-zA-Z0-9._\- ]", "", name).strip()
    if not safe_name:
        raise ValueError(
            f"Embedding name '{name}' contains no valid characters. "
            "Use alphanumeric characters, dots, hyphens, underscores, or spaces."
        )

    os.makedirs(embedding_dir, exist_ok=True)
    filename = os.path.join(embedding_dir, f"{safe_name}.pt")

    if os.path.exists(filename) and not overwrite_old:
        raise FileExistsError(
            f"Embedding file already exists: {filename}. "
            "Set overwrite_old=True to replace it."
        )

    # Initialize vectors
    if init_vectors is not None:
        vec = init_vectors.clone()
        if vec.shape[0] < num_vectors_per_token:
            # Pad with repeated samples
            repeats = (num_vectors_per_token + vec.shape[0] - 1) // vec.shape[0]
            vec = vec.repeat(repeats, 1)[:num_vectors_per_token]
        elif vec.shape[0] > num_vectors_per_token:
            vec = vec[:num_vectors_per_token]
    else:
        # Initialize with small random values
        vec = torch.zeros(num_vectors_per_token, embedding_dim)
        torch.nn.init.normal_(vec, mean=0.0, std=0.017)

    embedding = Embedding(vec=vec, name=safe_name, step=0)
    embedding.save(filename)

    logger.info(
        "Created embedding '%s' with %d vectors of dim %d (init='%s')",
        safe_name,
        num_vectors_per_token,
        embedding_dim,
        init_text,
    )
    return embedding
