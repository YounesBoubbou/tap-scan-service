"""Augmentation tests. Each one asserts the effect it claims, not just that it ran."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageStat

from app.ml import augment
from app.ml.quality import blur_score


def sharp_image() -> Image.Image:
    """Build a striped image standing in for printed text on a sticker.

    The stripes are dark grey on light grey rather than black on white, so that
    brightening or darkening has headroom to move instead of clipping at 0 or 255.
    """
    image = Image.new("RGB", (120, 60), (200, 200, 200))
    draw = ImageDraw.Draw(image)
    for x in range(0, 120, 6):
        draw.rectangle([x, 0, x + 2, 60], fill=(60, 60, 60))
    return image


def mean_brightness(image: Image.Image) -> float:
    """Average pixel value, used to check exposure moved the way we expect."""
    return ImageStat.Stat(image.convert("L")).mean[0]


def contrast(image: Image.Image) -> float:
    """Spread of pixel values, used to check fade actually flattened the image."""
    return ImageStat.Stat(image.convert("L")).stddev[0]


def test_blur_lowers_the_sharpness_score() -> None:
    """Blur is the augmentation the OCR model most needs to survive, so prove it bites."""
    original = sharp_image()
    assert blur_score(augment.blur(original, radius=3.0)) < blur_score(original)


def test_brightness_moves_exposure_in_both_directions() -> None:
    """One function covers sunlit and dim scans, so both directions must work."""
    original = sharp_image()
    assert mean_brightness(augment.adjust_brightness(original, 1.6)) > mean_brightness(original)
    assert mean_brightness(augment.adjust_brightness(original, 0.4)) < mean_brightness(original)


def test_fade_flattens_contrast() -> None:
    """A faded sticker keeps its shape but loses the edges the model reads."""
    original = sharp_image()
    assert contrast(augment.fade(original, 0.3)) < contrast(original)


def test_perspective_warp_changes_pixels_but_not_the_frame() -> None:
    """The tilt must alter the image while keeping the size the model expects."""
    original = sharp_image()
    warped = augment.perspective_warp(original, strength=0.12)
    assert warped.size == original.size
    assert warped.tobytes() != original.tobytes()


def test_every_augmentation_preserves_size_and_mode() -> None:
    """Augmented images feed straight into the processor, so the shape contract holds."""
    original = sharp_image()
    outputs = [
        augment.blur(original),
        augment.adjust_brightness(original, 1.3),
        augment.fade(original),
        augment.perspective_warp(original),
    ]
    for output in outputs:
        assert output.size == original.size
        assert output.mode == original.mode
