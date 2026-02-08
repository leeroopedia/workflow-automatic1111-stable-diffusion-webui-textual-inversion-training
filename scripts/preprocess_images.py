#!/usr/bin/env python3
"""
Preprocess training images for textual inversion.

Resizes, crops (with intelligent focal-point detection), and optionally
augments training images. Useful for preparing a dataset directory
before training.

Usage:
    python scripts/preprocess_images.py --input ./raw_images --output ./data/train --size 512
    python scripts/preprocess_images.py --input ./raw_images --output ./data/train --size 512 --autocrop
    python scripts/preprocess_images.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PIL import Image
from tqdm import tqdm

from src.data.autocrop import CropSettings, crop_image
from src.data.dataset import IMAGE_EXTENSIONS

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
        "--input",
        type=str,
        required=True,
        help="Input directory containing raw images.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for preprocessed images.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Target size (images are resized/cropped to size x size). Default: 512.",
    )
    parser.add_argument(
        "--autocrop",
        action="store_true",
        help="Use intelligent focal-point cropping instead of center crop.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "jpg", "webp"],
        help="Output image format. Default: png.",
    )
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    image_files = sorted(
        p for p in Path(args.input).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_files:
        logger.error("No images found in %s", args.input)
        sys.exit(1)

    logger.info(
        "Processing %d images: %s -> %s (%dx%d, %s crop)",
        len(image_files),
        args.input,
        args.output,
        args.size,
        args.size,
        "auto" if args.autocrop else "center",
    )

    settings = CropSettings(crop_width=args.size, crop_height=args.size)
    processed = 0

    for img_path in tqdm(image_files, desc="Preprocessing"):
        try:
            img = Image.open(img_path).convert("RGB")

            if args.autocrop:
                results = crop_image(img, settings)
                img = results[0]
            else:
                # Center crop after resize
                w, h = img.size
                ratio = max(args.size / w, args.size / h)
                img = img.resize(
                    (int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS
                )
                w, h = img.size
                left = (w - args.size) // 2
                top = (h - args.size) // 2
                img = img.crop((left, top, left + args.size, top + args.size))

            out_name = f"{img_path.stem}.{args.format}"
            out_path = os.path.join(args.output, out_name)
            img.save(out_path)

            # Copy sidecar caption file if it exists
            caption_src = img_path.with_suffix(".txt")
            if caption_src.exists():
                caption_dst = Path(args.output) / f"{img_path.stem}.txt"
                caption_dst.write_text(caption_src.read_text())

            processed += 1

        except Exception as e:
            logger.warning("Failed to process %s: %s", img_path, e)

    logger.info("Preprocessed %d/%d images to %s", processed, len(image_files), args.output)


if __name__ == "__main__":
    main()
