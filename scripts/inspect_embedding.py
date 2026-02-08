#!/usr/bin/env python3
"""
Inspect a trained textual inversion embedding.

Loads an embedding file and displays its metadata, dimensions,
and vector statistics. Useful for evaluating training results
and debugging.

Usage:
    python scripts/inspect_embedding.py path/to/embedding.pt
    python scripts/inspect_embedding.py path/to/embedding.pt --verbose
    python scripts/inspect_embedding.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from src.models.embedding import Embedding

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
        "embedding_path",
        type=str,
        help="Path to the embedding .pt or .safetensors file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed vector statistics.",
    )
    args = parser.parse_args()

    embedding = Embedding.load(args.embedding_path)

    print(f"\n{'='*50}")
    print(f"Embedding: {embedding.name}")
    print(f"{'='*50}")
    print(f"  File:            {embedding.filename}")
    print(f"  Training step:   {embedding.step}")
    print(f"  Num vectors:     {embedding.num_vectors}")
    print(f"  Embedding dim:   {embedding.embedding_dim}")
    print(f"  Tensor shape:    {list(embedding.vec.shape)}")
    print(f"  Checkpoint:      {embedding.sd_checkpoint_name or 'N/A'}")
    print(f"  Hash:            {embedding.hash or 'N/A'}")

    if args.verbose:
        vec = embedding.vec.float()
        print(f"\n  Vector Statistics:")
        print(f"    Mean:          {vec.mean().item():.6f}")
        print(f"    Std:           {vec.std().item():.6f}")
        print(f"    Min:           {vec.min().item():.6f}")
        print(f"    Max:           {vec.max().item():.6f}")
        print(f"    L2 norm:       {vec.norm().item():.6f}")

        for i in range(embedding.num_vectors):
            v = vec[i]
            print(f"    Vector {i}: mean={v.mean():.4f}, std={v.std():.4f}, norm={v.norm():.4f}")

    has_optim = embedding.optimizer_state_dict is not None
    print(f"  Optimizer state: {'Yes' if has_optim else 'No'}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
