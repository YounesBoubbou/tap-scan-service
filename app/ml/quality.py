"""Image quality scoring, computed once on ingest so it can be filtered on later."""

from __future__ import annotations

import io

from PIL import Image, ImageFilter

# A Laplacian edge kernel. The offset of 128 keeps negative edge responses inside
# the 0 to 255 range instead of clamping them to zero, which would throw away
# half of the edge signal we are trying to measure.
_LAPLACIAN = ImageFilter.Kernel(
    size=(3, 3),
    kernel=[0, 1, 0, 1, -4, 1, 0, 1, 0],
    scale=1,
    offset=128,
)

# Sharpness rises with resolution, so normalise width before measuring. Without
# this a 12 megapixel phone always looks sharper than an older one.
_SCORE_WIDTH = 512


def load_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes into a Pillow image, raising ValueError if they are not one."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as error:
        raise ValueError("uploaded bytes are not a readable image") from error
    return image


def blur_score(image: Image.Image) -> float:
    """Variance of the Laplacian. Low means blurry, high means sharp."""
    grey = image.convert("L")
    if grey.width > _SCORE_WIDTH:
        height = max(1, round(grey.height * _SCORE_WIDTH / grey.width))
        grey = grey.resize((_SCORE_WIDTH, height))
    histogram = grey.filter(_LAPLACIAN).histogram()
    total = sum(histogram)
    mean = sum(value * count for value, count in enumerate(histogram)) / total
    return sum(count * (value - mean) ** 2 for value, count in enumerate(histogram)) / total
