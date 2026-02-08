"""
Image transforms and augmentation for textual inversion training.

Provides configurable preprocessing and augmentation pipelines for
training images, including resizing, normalization, and horizontal flips.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/dataset.py
"""

from typing import Tuple

import torch
from PIL import Image
from torchvision import transforms


class TrainingTransforms:
    """Configurable image transform pipeline for training.

    Handles resizing, normalization to [-1, 1], and optional augmentation.

    Args:
        width: Target width in pixels.
        height: Target height in pixels.
        flip_p: Probability of random horizontal flip (0.0 to disable).
        center_crop: If True, center-crop to target size after resize.
    """

    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        flip_p: float = 0.5,
        center_crop: bool = False,
    ) -> None:
        self.width = width
        self.height = height

        transform_list = [
            transforms.Resize(
                (height, width), interpolation=transforms.InterpolationMode.LANCZOS
            ),
        ]

        if center_crop:
            transform_list.append(transforms.CenterCrop((height, width)))

        if flip_p > 0:
            transform_list.append(transforms.RandomHorizontalFlip(p=flip_p))

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # Map [0,1] -> [-1,1]
        ])

        self.transform = transforms.Compose(transform_list)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Apply transforms to a PIL Image.

        Args:
            image: Input PIL Image (any mode, converted to RGB).

        Returns:
            Normalized tensor of shape (3, height, width) in range [-1, 1].
        """
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)

    @property
    def size(self) -> Tuple[int, int]:
        """Return (width, height) tuple."""
        return (self.width, self.height)
