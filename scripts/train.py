#!/usr/bin/env python3
"""
Train a textual inversion embedding.

Main entry point for the textual inversion training workflow. Creates or loads
an embedding, prepares the training dataset, and runs the optimization loop.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --experiment config/experiments/style_training.yaml
    python scripts/train.py --help

Requires a running Stable Diffusion model for full training. Without one,
this script demonstrates the complete workflow structure with a mock loss
function.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from src.models.embedding import Embedding, create_embedding
from src.data.dataset import TextualInversionDataset, create_dataloader
from src.training.trainer import TextualInversionTrainer
from src.utils.config import resolve_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the base configuration YAML file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Path to an experiment-specific YAML that overrides the base config.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override the embedding name from config.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override the training data directory from config.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override total training steps from config.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to an embedding checkpoint to resume training from.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Training device: 'cuda', 'cpu', or 'mps'. Auto-detected if not set.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and dataset without running training.",
    )
    return parser


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mock_loss_fn(
    latent_sample: torch.Tensor,
    cond_text: list,
    weight: torch.Tensor = None,
) -> torch.Tensor:
    """Mock loss function for demonstration when no SD model is available.

    In a full implementation, this would:
    1. Encode cond_text through CLIP with the embedding injected
    2. Sample noise and timestep
    3. Add noise to latent_sample
    4. Predict noise with the UNet conditioned on the text encoding
    5. Compute MSE between predicted and actual noise

    This mock returns a simple L2 norm of the latents for demonstration.
    """
    loss = latent_sample.pow(2).mean()
    if weight is not None:
        loss = loss * weight.mean()
    return loss


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Load and resolve configuration
    overrides = {}
    if args.name:
        overrides.setdefault("embedding", {})["name"] = args.name
    if args.data_root:
        overrides.setdefault("dataset", {})["data_root"] = args.data_root
    if args.steps:
        overrides.setdefault("training", {})["steps"] = args.steps

    config = resolve_config(
        args.config,
        experiment_path=args.experiment,
        overrides=overrides if overrides else None,
    )

    emb_cfg = config.get("embedding", {})
    ds_cfg = config.get("dataset", {})
    train_cfg = config.get("training", {})
    ckpt_cfg = config.get("checkpointing", {})
    log_cfg = config.get("logging", {})

    device = args.device or detect_device()
    logger.info("Using device: %s", device)

    # --- Step 1: Create or resume embedding ---
    if args.resume:
        logger.info("Resuming from checkpoint: %s", args.resume)
        embedding = Embedding.load(args.resume)
    else:
        logger.info(
            "Creating new embedding: name='%s', vectors=%d, init='%s'",
            emb_cfg.get("name", "my-concept"),
            emb_cfg.get("num_vectors_per_token", 1),
            emb_cfg.get("init_text", "*"),
        )
        embedding = create_embedding(
            name=emb_cfg.get("name", "my-concept"),
            num_vectors_per_token=emb_cfg.get("num_vectors_per_token", 1),
            overwrite_old=emb_cfg.get("overwrite_old", False),
            init_text=emb_cfg.get("init_text", "*"),
            embedding_dir=os.path.join(
                log_cfg.get("log_directory", "./logs"), "embeddings"
            ),
            embedding_dim=768,  # SD 1.x default
        )

    # --- Step 2: Prepare dataset ---
    template_file = ds_cfg.get("template_file", "templates/subject.txt")
    logger.info("Loading dataset from: %s", ds_cfg.get("data_root", "./data/train"))

    dataset = TextualInversionDataset(
        data_root=ds_cfg.get("data_root", "./data/train"),
        width=ds_cfg.get("width", 512),
        height=ds_cfg.get("height", 512),
        placeholder_token=embedding.name,
        template_file=template_file,
        flip_p=ds_cfg.get("flip_p", 0.5),
        shuffle_tags=ds_cfg.get("shuffle_tags", False),
        tag_drop_out=ds_cfg.get("tag_drop_out", 0.0),
        varsize=ds_cfg.get("varsize", False),
        use_weight=ds_cfg.get("use_weight", False),
        latent_sampling_method=ds_cfg.get("latent_sampling_method", "once"),
    )

    dataloader = create_dataloader(
        dataset,
        batch_size=train_cfg.get("batch_size", 1),
    )

    logger.info(
        "Dataset: %d images, %d size groups, %d batches per epoch",
        len(dataset),
        len(dataset.groups),
        len(dataloader.batch_sampler),
    )

    if args.dry_run:
        logger.info("Dry run complete. Configuration and dataset validated.")
        logger.info("Embedding: %s (%d vectors, dim %d)", embedding.name, embedding.num_vectors, embedding.embedding_dim)
        return

    # --- Steps 3-4: Configure and run training ---
    trainer = TextualInversionTrainer(
        embedding=embedding,
        learn_rate=train_cfg.get("learn_rate", "0.005:100, 0.001:1000, 0.0001"),
        steps=train_cfg.get("steps", 5000),
        batch_size=train_cfg.get("batch_size", 1),
        gradient_step=train_cfg.get("gradient_step", 1),
        clip_grad_mode=train_cfg.get("clip_grad_mode", "disabled"),
        clip_grad_value=train_cfg.get("clip_grad_value", 1.0),
        save_embedding_every=ckpt_cfg.get("save_embedding_every", 500),
        log_directory=log_cfg.get("log_directory", "./logs"),
        device=device,
    )

    logger.info("Starting training with mock loss function.")
    logger.info(
        "NOTE: For real training, replace mock_loss_fn with a function that "
        "uses your Stable Diffusion model's UNet and CLIP encoder."
    )

    trained_embedding = trainer.train(
        compute_loss_fn=mock_loss_fn,
        dataloader=dataloader,
    )

    # --- Step 5: Final save ---
    logger.info(
        "Training complete! Embedding '%s' trained for %d steps.",
        trained_embedding.name,
        trained_embedding.step,
    )
    logger.info(
        "Place the .pt file in your WebUI's embeddings/ directory "
        "and use '%s' in your prompts.",
        trained_embedding.name,
    )


if __name__ == "__main__":
    main()
