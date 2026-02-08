"""
Intelligent image cropping for training dataset preparation.

Detects focal points using corner detection, entropy analysis, and face
detection, then crops images around the area of interest.

Reference: AUTOMATIC1111/stable-diffusion-webui modules/textual_inversion/autocrop.py
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    logger.warning("OpenCV not available; autocrop will use center cropping fallback.")


@dataclass
class PointOfInterest:
    """A detected point of interest in an image.

    Attributes:
        x: Horizontal coordinate.
        y: Vertical coordinate.
        weight: Importance weight of this point.
        size: Display size for annotation.
    """

    x: float
    y: float
    weight: float = 1.0
    size: float = 10.0


@dataclass
class CropSettings:
    """Configuration for intelligent cropping.

    Attributes:
        crop_width: Target crop width in pixels.
        crop_height: Target crop height in pixels.
        corner_weight: Weight for corner-detected interest points.
        entropy_weight: Weight for entropy-detected interest points.
        face_weight: Weight for face-detected interest points.
        annotate_image: If True, return annotated debug image.
    """

    crop_width: int = 512
    crop_height: int = 512
    corner_weight: float = 1.0
    entropy_weight: float = 1.0
    face_weight: float = 3.0
    annotate_image: bool = False


def crop_image(
    im: Image.Image,
    settings: Optional[CropSettings] = None,
) -> List[Image.Image]:
    """Crop an image around its focal point.

    Detects the most interesting region of the image using corner detection,
    entropy analysis, and face detection, then crops around it.

    Args:
        im: Input PIL Image.
        settings: Crop configuration. Uses defaults if None.

    Returns:
        List containing [cropped_image] or [cropped_image, annotated_image]
        if settings.annotate_image is True.
    """
    if settings is None:
        settings = CropSettings()

    im_width, im_height = im.size

    # If image is already the target size, return as-is
    if im_width == settings.crop_width and im_height == settings.crop_height:
        return [im]

    # Scale image so the smaller dimension matches the target
    width_ratio = settings.crop_width / im_width
    height_ratio = settings.crop_height / im_height
    scale = max(width_ratio, height_ratio)

    if scale != 1.0:
        new_w = int(im_width * scale)
        new_h = int(im_height * scale)
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        im_width, im_height = im.size

    # Find focal point
    focus = focal_point(im, settings)

    # Center crop on focal point, clamped to image bounds
    x1 = max(0, int(focus.x - settings.crop_width / 2))
    y1 = max(0, int(focus.y - settings.crop_height / 2))

    x1 = min(x1, im_width - settings.crop_width)
    y1 = min(y1, im_height - settings.crop_height)

    x2 = x1 + settings.crop_width
    y2 = y1 + settings.crop_height

    cropped = im.crop((x1, y1, x2, y2))
    return [cropped]


def focal_point(
    im: Image.Image,
    settings: Optional[CropSettings] = None,
) -> PointOfInterest:
    """Detect the focal point of an image.

    Combines corner detection, entropy analysis, and face detection
    to find the most interesting region.

    Args:
        im: Input PIL Image.
        settings: Crop configuration with detection weights.

    Returns:
        PointOfInterest at the weighted center of detected interest points.
    """
    if settings is None:
        settings = CropSettings()

    im_width, im_height = im.size
    points: List[PointOfInterest] = []
    total_weight = 0.0

    if not HAS_CV2:
        # Fallback: center of image
        return PointOfInterest(x=im_width / 2, y=im_height / 2, weight=1.0)

    img_array = np.array(im)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Corner detection
    if settings.corner_weight > 0:
        corner_points = _detect_corners(gray)
        if corner_points:
            cx = np.mean([p.x for p in corner_points])
            cy = np.mean([p.y for p in corner_points])
            points.append(
                PointOfInterest(x=cx, y=cy, weight=settings.corner_weight)
            )
            total_weight += settings.corner_weight

    # Entropy detection
    if settings.entropy_weight > 0:
        entropy_point = _detect_entropy(gray)
        if entropy_point is not None:
            entropy_point.weight = settings.entropy_weight
            points.append(entropy_point)
            total_weight += settings.entropy_weight

    # Face detection
    if settings.face_weight > 0:
        face_points = _detect_faces(gray)
        if face_points:
            fx = np.mean([p.x for p in face_points])
            fy = np.mean([p.y for p in face_points])
            points.append(
                PointOfInterest(x=fx, y=fy, weight=settings.face_weight)
            )
            total_weight += settings.face_weight

    if not points or total_weight == 0:
        return PointOfInterest(x=im_width / 2, y=im_height / 2, weight=1.0)

    # Weighted average
    avg_x = sum(p.x * p.weight for p in points) / total_weight
    avg_y = sum(p.y * p.weight for p in points) / total_weight

    return PointOfInterest(x=avg_x, y=avg_y, weight=total_weight)


def _detect_corners(gray: np.ndarray) -> List[PointOfInterest]:
    """Detect corners using Shi-Tomasi corner detection."""
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.04, minDistance=10)
    if corners is None:
        return []
    return [
        PointOfInterest(x=float(c[0][0]), y=float(c[0][1]))
        for c in corners
    ]


def _detect_entropy(gray: np.ndarray) -> Optional[PointOfInterest]:
    """Find the region of highest entropy using a sliding window."""
    h, w = gray.shape
    window = max(64, min(h, w) // 6)
    step = window // 2

    best_entropy = -1.0
    best_x, best_y = w / 2, h / 2

    for y in range(0, h - window, step):
        for x in range(0, w - window, step):
            patch = gray[y : y + window, x : x + window]
            hist = cv2.calcHist([patch], [0], None, [256], [0, 256])
            hist = hist / hist.sum()
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist))

            if entropy > best_entropy:
                best_entropy = entropy
                best_x = x + window / 2
                best_y = y + window / 2

    return PointOfInterest(x=best_x, y=best_y)


def _detect_faces(gray: np.ndarray) -> List[PointOfInterest]:
    """Detect faces using OpenCV Haar cascades."""
    cascade_names = [
        "haarcascade_frontalface_default",
        "haarcascade_frontalface_alt2",
        "haarcascade_profileface",
    ]

    for name in cascade_names:
        cascade_path = cv2.data.haarcascades + name + ".xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(int(gray.shape[1] * 0.05), int(gray.shape[0] * 0.05)),
        )
        if len(faces) > 0:
            return [
                PointOfInterest(
                    x=float(x + w / 2),
                    y=float(y + h / 3),  # Bias toward eyes
                    weight=float(w * h),
                )
                for (x, y, w, h) in faces
            ]

    return []
