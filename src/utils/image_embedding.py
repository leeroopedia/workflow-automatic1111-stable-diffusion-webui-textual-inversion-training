"""
Image-based embedding storage and visualization utilities.

Provides functions for:
- Encoding/decoding embeddings as base64 JSON
- Embedding data steganographically into PNG images
- Creating captioned overlay images for training previews

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/image_embedding.py
"""

import base64
import json
import logging
import zlib
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


class _EmbeddingEncoder(json.JSONEncoder):
    """JSON encoder that handles torch.Tensor objects."""

    def default(self, obj):
        if isinstance(obj, torch.Tensor):
            return {"TORCHTENSOR": obj.cpu().detach().numpy().tolist()}
        return super().default(obj)


class _EmbeddingDecoder(json.JSONDecoder):
    """JSON decoder that reconstructs torch.Tensor objects."""

    def __init__(self, *args, **kwargs):
        super().__init__(object_hook=self._object_hook, *args, **kwargs)

    @staticmethod
    def _object_hook(obj):
        if "TORCHTENSOR" in obj:
            return torch.tensor(obj["TORCHTENSOR"])
        return obj


def embedding_to_b64(data: dict) -> bytes:
    """Encode embedding data dictionary to base64 bytes.

    Torch tensors in the dictionary are automatically converted to
    nested lists for JSON serialization.

    Args:
        data: Embedding data dictionary (may contain torch.Tensor values).

    Returns:
        Base64-encoded bytes of the JSON representation.
    """
    json_str = json.dumps(data, cls=_EmbeddingEncoder)
    return base64.b64encode(json_str.encode("utf-8"))


def embedding_from_b64(b64_data: bytes) -> dict:
    """Decode base64 bytes back to an embedding data dictionary.

    Torch tensors are reconstructed from their nested list representations.

    Args:
        b64_data: Base64-encoded bytes from embedding_to_b64.

    Returns:
        Reconstructed embedding data dictionary.
    """
    json_str = base64.b64decode(b64_data).decode("utf-8")
    return json.loads(json_str, cls=_EmbeddingDecoder)


def caption_image_overlay(
    src_image: Image.Image,
    title: str,
    footer_left: str = "",
    footer_mid: str = "",
    footer_right: str = "",
    font_path: Optional[str] = None,
) -> Image.Image:
    """Create a captioned overlay on an image for training previews.

    Adds a semi-transparent gradient at the top and bottom of the image,
    then draws title text at the top and footer text at the bottom.

    Args:
        src_image: Source image to overlay text on.
        title: Title text displayed at the top.
        footer_left: Left-aligned footer text.
        footer_mid: Center-aligned footer text.
        footer_right: Right-aligned footer text.
        font_path: Optional path to a .ttf font file. Falls back to
            PIL default font if not available.

    Returns:
        New image with text overlays.
    """
    image = src_image.copy().convert("RGBA")
    width, height = image.size

    # Create gradient overlay
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top gradient (for title)
    gradient_height = min(height // 4, 80)
    for y in range(gradient_height):
        alpha = int(160 * (1 - y / gradient_height))
        draw.rectangle([(0, y), (width, y + 1)], fill=(0, 0, 0, alpha))

    # Bottom gradient (for footer)
    for y in range(gradient_height):
        alpha = int(160 * (1 - y / gradient_height))
        draw.rectangle(
            [(0, height - y - 1), (width, height - y)],
            fill=(0, 0, 0, alpha),
        )

    image = Image.alpha_composite(image, overlay)

    # Draw text
    draw = ImageDraw.Draw(image)

    # Try to load font
    font = None
    font_size = max(12, width // 30)
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
        except (IOError, OSError):
            pass
    if font is None:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except (IOError, OSError):
            font = ImageFont.load_default()

    # Title
    if title:
        draw.text((10, 5), title, fill=(255, 255, 255, 230), font=font)

    # Footer
    footer_y = height - font_size - 10
    small_font_size = max(10, width // 40)
    small_font = font  # Reuse same font for simplicity

    if footer_left:
        draw.text((10, footer_y), footer_left, fill=(255, 255, 255, 200), font=small_font)
    if footer_mid:
        bbox = draw.textbbox((0, 0), footer_mid, font=small_font)
        text_width = bbox[2] - bbox[0]
        draw.text(
            ((width - text_width) // 2, footer_y),
            footer_mid,
            fill=(255, 255, 255, 200),
            font=small_font,
        )
    if footer_right:
        bbox = draw.textbbox((0, 0), footer_right, font=small_font)
        text_width = bbox[2] - bbox[0]
        draw.text(
            (width - text_width - 10, footer_y),
            footer_right,
            fill=(255, 255, 255, 200),
            font=small_font,
        )

    return image.convert("RGB")
