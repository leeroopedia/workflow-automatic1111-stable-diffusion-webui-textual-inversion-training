"""
PyTorch dataset for textual inversion training.

Loads training images from a directory, pairs them with prompt templates,
pre-encodes them to VAE latent space, and supports grouped batching by
image resolution.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/dataset.py
"""

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}


@dataclass
class DatasetEntry:
    """Container for a single training example.

    Attributes:
        filename: Path to the original image file.
        filename_text: Caption text extracted from sidecar .txt or filename.
        latent_sample: Pre-encoded VAE latent tensor.
        cond_text: Final prompt text with template substitutions applied.
        weight: Per-pixel loss weight from alpha channel (optional).
    """

    filename: Optional[str] = None
    filename_text: Optional[str] = None
    latent_sample: Optional[torch.Tensor] = None
    cond_text: Optional[str] = None
    weight: Optional[torch.Tensor] = None


class TextualInversionDataset(Dataset):
    """Dataset for textual inversion training images.

    Loads images from a directory, optionally reads per-image captions from
    sidecar .txt files, applies prompt templates, and pre-encodes images
    to latent tensors suitable for diffusion model training.

    Args:
        data_root: Path to directory containing training images.
        width: Target image width for training.
        height: Target image height for training.
        placeholder_token: The token name being trained (substituted into templates).
        template_file: Path to a prompt template file.
        flip_p: Probability of horizontal flip augmentation.
        shuffle_tags: If True, randomly shuffle comma-separated tags in captions.
        tag_drop_out: Probability of dropping each individual tag.
        varsize: If True, allow variable-size images grouped by resolution.
        use_weight: If True, extract alpha channel as per-pixel loss weight.
        latent_sampling_method: Strategy for VAE encoding: 'once', 'deterministic', 'random'.
        encode_fn: Optional function to encode PIL images to latent tensors.
            Signature: (PIL.Image) -> torch.Tensor
    """

    def __init__(
        self,
        data_root: str,
        width: int = 512,
        height: int = 512,
        placeholder_token: str = "*",
        template_file: Optional[str] = None,
        flip_p: float = 0.5,
        shuffle_tags: bool = False,
        tag_drop_out: float = 0.0,
        varsize: bool = False,
        use_weight: bool = False,
        latent_sampling_method: str = "once",
        encode_fn: Optional[Callable] = None,
    ) -> None:
        self.data_root = data_root
        self.width = width
        self.height = height
        self.placeholder_token = placeholder_token
        self.flip_p = flip_p
        self.shuffle_tags = shuffle_tags
        self.tag_drop_out = tag_drop_out
        self.varsize = varsize
        self.use_weight = use_weight
        self.latent_sampling_method = latent_sampling_method
        self.encode_fn = encode_fn

        # Load template lines
        self.lines = self._load_template(template_file)

        # Load and preprocess all images
        self.dataset: List[DatasetEntry] = []
        self.groups: Dict[Tuple[int, int], List[int]] = {}
        self._load_images()

    def _load_template(self, template_file: Optional[str]) -> List[str]:
        """Load prompt template lines from a file."""
        if template_file is None or not os.path.exists(template_file):
            logger.warning(
                "No template file found at '%s'. Using default: 'a photo of [name]'",
                template_file,
            )
            return ["a photo of [name]"]

        with open(template_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        logger.info("Loaded %d prompt templates from %s", len(lines), template_file)
        return lines

    def _load_images(self) -> None:
        """Scan data_root for images, load captions, and preprocess."""
        if not os.path.isdir(self.data_root):
            raise FileNotFoundError(
                f"Training data directory not found: {self.data_root}"
            )

        image_files = sorted(
            p
            for p in Path(self.data_root).iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_files:
            raise ValueError(
                f"No images found in {self.data_root}. "
                f"Supported formats: {', '.join(IMAGE_EXTENSIONS)}"
            )

        logger.info("Found %d images in %s", len(image_files), self.data_root)

        to_tensor = transforms.ToTensor()

        for img_path in tqdm(image_files, desc="Loading training images"):
            try:
                img = Image.open(img_path)

                # Extract caption from sidecar .txt file or filename
                caption_text = self._read_caption(img_path)

                # Extract alpha channel weight if requested
                weight = None
                if self.use_weight and img.mode == "RGBA":
                    alpha = np.array(img.split()[-1]).astype(np.float32) / 255.0
                    alpha_min = alpha.min()
                    alpha_mean = alpha.mean()
                    if alpha_mean > 0:
                        weight = torch.tensor(
                            (alpha - alpha_min) / alpha_mean, dtype=torch.float32
                        )

                # Convert to RGB and resize
                img = img.convert("RGB")
                if not self.varsize:
                    img = img.resize(
                        (self.width, self.height), Image.Resampling.LANCZOS
                    )

                # Random horizontal flip
                if random.random() < self.flip_p:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    if weight is not None:
                        weight = weight.flip(-1)

                # Encode to latent or store as tensor
                if self.encode_fn is not None:
                    latent = self.encode_fn(img)
                else:
                    # Store as normalized tensor [-1, 1] for later encoding
                    tensor = to_tensor(img) * 2.0 - 1.0
                    latent = tensor.unsqueeze(0)

                # Build prompt text
                cond_text = self._create_text(caption_text)

                entry = DatasetEntry(
                    filename=str(img_path),
                    filename_text=caption_text,
                    latent_sample=latent,
                    cond_text=cond_text,
                    weight=weight,
                )
                idx = len(self.dataset)
                self.dataset.append(entry)

                # Group by image size for batching
                size_key = (latent.shape[-2], latent.shape[-1])
                if size_key not in self.groups:
                    self.groups[size_key] = []
                self.groups[size_key].append(idx)

            except Exception as e:
                logger.warning("Failed to load image %s: %s", img_path, e)
                continue

        logger.info(
            "Loaded %d images in %d size group(s)",
            len(self.dataset),
            len(self.groups),
        )

    def _read_caption(self, img_path: Path) -> str:
        """Read caption from sidecar .txt file or derive from filename."""
        txt_path = img_path.with_suffix(".txt")
        if txt_path.exists():
            with open(txt_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                return text

        # Fall back to sanitized filename
        return img_path.stem.replace("_", " ").replace("-", " ")

    def _create_text(self, filename_text: str) -> str:
        """Generate a training prompt by substituting into a random template.

        Applies optional tag shuffling and dropout before substitution.

        Args:
            filename_text: Caption text for template variable substitution.

        Returns:
            Complete prompt string with placeholders filled in.
        """
        template = random.choice(self.lines)
        text = filename_text

        # Apply tag shuffling
        if self.shuffle_tags:
            tags = [t.strip() for t in text.split(",")]
            random.shuffle(tags)
            text = ", ".join(tags)

        # Apply tag dropout
        if self.tag_drop_out > 0:
            tags = [t.strip() for t in text.split(",")]
            tags = [t for t in tags if random.random() > self.tag_drop_out]
            if not tags:
                tags = [filename_text.split(",")[0].strip()]
            text = ", ".join(tags)

        prompt = template.replace("[name]", self.placeholder_token)
        prompt = prompt.replace("[filewords]", text)
        return prompt

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> DatasetEntry:
        entry = self.dataset[idx]

        # Regenerate text if using dropout or shuffling (for variation)
        if self.shuffle_tags or self.tag_drop_out > 0:
            entry.cond_text = self._create_text(entry.filename_text)

        return entry


class GroupedBatchSampler:
    """Batch sampler that groups samples by image size.

    Ensures all images in a batch have the same resolution, which is
    required for stacking into tensors.

    Args:
        dataset: TextualInversionDataset with group information.
        batch_size: Number of samples per batch.
    """

    def __init__(self, dataset: TextualInversionDataset, batch_size: int) -> None:
        self.groups = dataset.groups
        self.batch_size = batch_size

    def __iter__(self):
        all_batches = []
        for _, indices in self.groups.items():
            shuffled = indices.copy()
            random.shuffle(shuffled)
            for i in range(0, len(shuffled) - self.batch_size + 1, self.batch_size):
                all_batches.append(shuffled[i : i + self.batch_size])

        random.shuffle(all_batches)
        yield from all_batches

    def __len__(self) -> int:
        total = 0
        for indices in self.groups.values():
            total += len(indices) // self.batch_size
        return total


def collate_entries(batch: List[DatasetEntry]) -> dict:
    """Collate a list of DatasetEntry objects into a training batch.

    Returns:
        Dictionary with keys:
            - latent_sample: Stacked latent tensors (B, C, H, W).
            - cond_text: List of prompt strings.
            - weight: Stacked weight tensors or None.
    """
    latents = torch.stack([e.latent_sample.squeeze(0) for e in batch])
    texts = [e.cond_text for e in batch]

    weights = None
    if all(e.weight is not None for e in batch):
        weights = torch.stack([e.weight for e in batch])

    return {
        "latent_sample": latents,
        "cond_text": texts,
        "weight": weights,
    }


def create_dataloader(
    dataset: TextualInversionDataset,
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader with grouped batch sampling.

    Args:
        dataset: TextualInversionDataset to load from.
        batch_size: Number of samples per batch.
        num_workers: Number of data loading workers.
        pin_memory: If True, pin memory for GPU transfer.

    Returns:
        Configured DataLoader.
    """
    sampler = GroupedBatchSampler(dataset, batch_size)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_entries,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
