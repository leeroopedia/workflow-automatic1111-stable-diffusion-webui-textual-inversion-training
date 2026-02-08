#!/usr/bin/env python3
"""
Create a new textual inversion embedding.

Standalone script for Step 1 of the textual inversion workflow.
Creates an embedding file initialized with random vectors or from
an existing token's encoding.

Usage:
    python scripts/create_embedding.py --name "my-concept" --vectors 2
    python scripts/create_embedding.py --name "art-style" --vectors 4 --init-text "art"
    python scripts/create_embedding.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.embedding import create_embedding

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Unique token name for the embedding (used in prompts).",
    )
    parser.add_argument(
        "--vectors",
        type=int,
        default=1,
        help="Number of vectors per token (1-4 typical). Default: 1.",
    )
    parser.add_argument(
        "--init-text",
        type=str,
        default="*",
        help="Text to initialize vectors from. Default: '*' (random).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./embeddings",
        help="Directory to save the embedding file. Default: ./embeddings",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=768,
        help="Vector dimensionality (768 for SD 1.x, 1024 for SD 2.x). Default: 768.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing embedding file.",
    )
    args = parser.parse_args()

    embedding = create_embedding(
        name=args.name,
        num_vectors_per_token=args.vectors,
        overwrite_old=args.overwrite,
        init_text=args.init_text,
        embedding_dir=args.output_dir,
        embedding_dim=args.embedding_dim,
    )

    logger.info(
        "Created embedding '%s' (%d vectors, dim %d) at %s",
        embedding.name,
        embedding.num_vectors,
        embedding.embedding_dim,
        embedding.filename,
    )


if __name__ == "__main__":
    main()
