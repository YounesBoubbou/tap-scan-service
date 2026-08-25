"""Seed a running service with synthetic sticker scans, so the demo has something to train on.

Real scans cannot ship in a take home repo, so these stand in for them. Easy scans arrive with
a successful QR decode and label themselves on ingest. Hard scans arrive with the decode failed
and are labelled a second later through the resolution route, which is the exact path this
model exists to replace. Run it with python -m scripts.make_synthetic from the repo root.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from datetime import datetime, timedelta, timezone

import httpx
from PIL import Image, ImageDraw, ImageFont

from app.ml import augment

# No I, O, 0 or 1. A sticker alphabet that avoids its own lookalikes is a real design
# choice, and it keeps the label noise in this data from being the printing's fault.
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
SITES = ["AMS", "RTM", "UTR", "EIN", "GRN"]
DEVICES = ["pixel-7a", "iphone-13", "galaxy-s21", "iphone-15", "moto-g54"]
BASE_TIME = datetime(2026, 8, 24, 9, 0, tzinfo=timezone.utc)
# Wide enough that a 0.15 warp bites into blank margin instead of into the first character.
MARGIN = 72
FONT_CANDIDATES = [
    "C:/Windows/Fonts/consolab.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def load_font(size: int = 38) -> Font:
    """Find a bold monospace face, falling back to Pillow's own so this runs on any machine."""
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def sticker_id(rng: random.Random) -> str:
    """Invent one ID in the site and code shape the chargers are labelled with."""
    code = "".join(rng.choice(ALPHABET) for _ in range(4))
    return f"TAP-{rng.choice(SITES)}-{code}"


def render(text: str, hard: bool, font: Font) -> Image.Image:
    """Render the ID as a text line crop, degraded when this is meant to be a hard case."""
    image = Image.new("RGB", (448, 64), (245, 245, 242))
    # MARGIN, not a token inset. A warp at 0.15 pulls the top left corner in by 15 percent
    # of the width, which clipped the first character clean off a crop that started at x=12.
    # A truncated ID is unreadable in principle, and training on one teaches hallucination.
    ImageDraw.Draw(image).text((MARGIN, 12), text, font=font, fill=(15, 15, 15))
    if not hard:
        return image
    # Only the augmentations already in app/ml/augment.py, and warp at 0.15 rather than its
    # 0.06 default. Base TrOCR reads a clean crop almost perfectly, so without real damage
    # the promotion gate has no headroom and every candidate looks the same.
    return augment.blur(augment.perspective_warp(image, 0.15), 1.2)


def png(image: Image.Image) -> bytes:
    """Encode an image as PNG bytes, which is what the upload route expects."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def meta(index: int, device: str, hard: bool, text: str) -> str:
    """Build the JSON metadata the phone sends beside the photo."""
    return json.dumps(
        {
            "device_id": device,
            "app_version": "3.4.1",
            "captured_at": (BASE_TIME + timedelta(minutes=index)).isoformat(),
            "lat": 52.37 + index * 0.001,
            "lon": 4.89 + index * 0.001,
            "gps_accuracy_m": 8.0,
            "qr_decode_success": not hard,
            "qr_payload": None if hard else text,
            "client_focus_score": 0.31 if hard else 0.88,
        }
    )


def send(client: httpx.Client, index: int, hard: bool, font: Font, rng: random.Random) -> str:
    """Upload one scan, resolving its label afterwards when the QR decode failed."""
    text = sticker_id(rng)
    device = DEVICES[index % len(DEVICES)]
    response = client.post(
        "/scans",
        data={"meta": meta(index, device, hard, text)},
        files={"image": ("scan.png", png(render(text, hard, font)), "image/png")},
    )
    response.raise_for_status()
    scan_id = str(response.json()["id"])
    if hard:
        # The driver plugged in anyway, so the charger tells us which sticker it really was.
        client.post(f"/scans/{scan_id}/resolution", json={"sticker_id": text}).raise_for_status()
    return scan_id


def main() -> None:
    """Parse the arguments, seed the service, and say what it now holds."""
    parser = argparse.ArgumentParser(description="Seed a running tap-scan-service with scans.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of the service")
    parser.add_argument("--count", type=int, default=40, help="how many scans to send")
    parser.add_argument("--hard-fraction", type=float, default=0.5, help="share that fail QR")
    parser.add_argument("--seed", type=int, default=5, help="RNG seed, so runs are repeatable")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    font = load_font()
    # Shuffle rather than alternate, so hard cases are not tied to a device or a time of day.
    hard_flags = [index < round(args.count * args.hard_fraction) for index in range(args.count)]
    rng.shuffle(hard_flags)
    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        for index, hard in enumerate(hard_flags):
            send(client, index, hard, font, rng)
    print(f"seeded {args.count} scans at {args.url}, {sum(hard_flags)} of them hard cases")


if __name__ == "__main__":
    main()
