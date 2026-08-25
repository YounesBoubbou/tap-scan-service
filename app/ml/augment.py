"""Augmentations that imitate the ways a real sticker photo goes wrong in the field.

Each one is a plain function so a caller can pick and compose them explicitly,
and so a reviewer can see exactly what was done to the training data.
"""

from __future__ import annotations

from PIL import Image, ImageEnhance, ImageFilter


def blur(image: Image.Image, radius: float = 2.0) -> Image.Image:
    """Soften the image the way a camera that never found focus would."""
    return image.filter(ImageFilter.GaussianBlur(radius))


def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
    """Change exposure. Above 1.0 is a sunlit sticker, below 1.0 is a dim car park."""
    return ImageEnhance.Brightness(image).enhance(factor)


def fade(image: Image.Image, factor: float = 0.45) -> Image.Image:
    """Drop contrast the way a sun bleached or grimy sticker loses its printed edges."""
    return ImageEnhance.Contrast(image).enhance(factor)


def perspective_warp(image: Image.Image, strength: float = 0.06) -> Image.Image:
    """Tilt the sticker, as if photographed off axis rather than square on."""
    width, height = image.size
    dx = width * strength
    dy = height * strength
    # Source quadrilateral, corners ordered upper left, lower left, lower right,
    # upper right. Pillow stretches this quad back out to the full output size,
    # which is what produces the tilt.
    quad = (dx, 0.0, 0.0, height - dy, width - dx, float(height), float(width), dy)
    return image.transform(
        (width, height),
        Image.Transform.QUAD,
        quad,
        resample=Image.Resampling.BICUBIC,
    )
