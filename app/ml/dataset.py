"""Turn stored scans into training data, and split it so the metrics stay honest.

A random split would leak: the same sticker photographed twice by the same phone
seconds apart would land on both sides and the model would look better than it is.
So the holdout is made of devices the model has never seen, captured later in time.
"""

from __future__ import annotations

from PIL import Image

from app.ml.quality import load_image
from app.schemas import ScanOut
from app.storage.interfaces import ImageStore


def labelled_pairs(scans: list[ScanOut], images: ImageStore) -> list[tuple[Image.Image, str]]:
    """Load each labelled scan's image out of the store and pair it with its label."""
    pairs: list[tuple[Image.Image, str]] = []
    for scan in scans:
        if scan.label is None:
            continue
        pairs.append((load_image(images.get(scan.image_key)), scan.label))
    return pairs


def split_by_device_and_time(
    scans: list[ScanOut],
    holdout_fraction: float = 0.25,
) -> tuple[list[ScanOut], list[ScanOut]]:
    """Hold out the most recently seen devices, so evaluation is on unseen hardware."""
    if not scans:
        return [], []
    by_device: dict[str, list[ScanOut]] = {}
    for scan in scans:
        by_device.setdefault(scan.device_id, []).append(scan)
    if len(by_device) == 1:
        return split_by_time(scans, holdout_fraction)

    # Order devices by when each was first seen, so the newest device is popped first.
    # The device id breaks ties, otherwise devices that first appeared in the same
    # second would order by dict insertion and the split would shift run to run.
    devices = sorted(
        by_device,
        key=lambda device: (min(s.captured_at for s in by_device[device]), device),
    )
    target = max(1, round(len(scans) * holdout_fraction))
    holdout_devices: set[str] = set()
    held = 0
    # Stop while at least one device is still left to train on.
    while len(devices) > 1 and held < target:
        device = devices.pop()
        holdout_devices.add(device)
        held += len(by_device[device])

    train = [s for s in scans if s.device_id not in holdout_devices]
    holdout = [s for s in scans if s.device_id in holdout_devices]
    return by_capture_time(train), by_capture_time(holdout)


def split_by_time(
    scans: list[ScanOut],
    holdout_fraction: float = 0.25,
) -> tuple[list[ScanOut], list[ScanOut]]:
    """Fall back for a single device: train on the older scans, hold out the newer ones."""
    ordered = by_capture_time(scans)
    held = max(1, round(len(ordered) * holdout_fraction))
    cut = max(1, len(ordered) - held)
    return ordered[:cut], ordered[cut:]


def by_capture_time(scans: list[ScanOut]) -> list[ScanOut]:
    """Sort scans oldest first so every split is reproducible run to run."""
    return sorted(scans, key=lambda scan: (scan.captured_at, scan.id))
