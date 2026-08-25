"""Split tests. These exist because a leaky split is the easiest way to fake good metrics."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

from PIL import Image

from app.ml.dataset import labelled_pairs, split_by_device_and_time
from app.schemas import LabelSource, ScanOut
from app.storage.memory import InMemoryImageStore

BASE_TIME = datetime(2026, 8, 24, 9, 0, tzinfo=timezone.utc)


def make_scan(device_id: str, minute: int, label: str | None = "NL-AMS-0001") -> ScanOut:
    """Build one scan for a given device at a given offset in time."""
    captured = BASE_TIME + timedelta(minutes=minute)
    return ScanOut(
        device_id=device_id,
        app_version="1.0.0",
        captured_at=captured,
        lat=52.37,
        lon=4.89,
        gps_accuracy_m=5.0,
        qr_decode_success=label is not None,
        qr_payload=label,
        id=f"{device_id}-{minute}",
        image_key=f"scans/{device_id}-{minute}.png",
        blur_score=100.0,
        label=label,
        label_source=LabelSource.QR_DECODE if label else None,
        received_at=captured,
    )


def png_bytes() -> bytes:
    """Encode a tiny valid PNG so the image store has something real to hand back."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_no_device_appears_on_both_sides() -> None:
    """This is the whole point of the split: the holdout must be unseen hardware."""
    scans = [make_scan(f"device-{d}", minute) for d in range(4) for minute in range(5)]
    train, holdout = split_by_device_and_time(scans)
    train_devices = {scan.device_id for scan in train}
    holdout_devices = {scan.device_id for scan in holdout}
    assert train_devices and holdout_devices
    assert train_devices.isdisjoint(holdout_devices)


def test_split_keeps_every_scan_exactly_once() -> None:
    """A split that quietly drops rows would inflate the metrics without anyone noticing."""
    scans = [make_scan(f"device-{d}", minute) for d in range(3) for minute in range(4)]
    train, holdout = split_by_device_and_time(scans)
    assert sorted(s.id for s in train + holdout) == sorted(s.id for s in scans)


def test_holdout_devices_are_the_most_recently_seen() -> None:
    """Newer devices are the realistic unknown, so they are what we evaluate on."""
    scans = [make_scan("old-device", 0), make_scan("old-device", 1), make_scan("new-device", 90)]
    train, holdout = split_by_device_and_time(scans, holdout_fraction=0.3)
    assert {s.device_id for s in holdout} == {"new-device"}
    assert {s.device_id for s in train} == {"old-device"}


def test_single_device_falls_back_to_a_time_split() -> None:
    """With one device we cannot split by hardware, so train on the past only."""
    scans = [make_scan("device-1", minute) for minute in range(8)]
    train, holdout = split_by_device_and_time(scans, holdout_fraction=0.25)
    assert train and holdout
    assert max(s.captured_at for s in train) < min(s.captured_at for s in holdout)


def test_split_is_deterministic() -> None:
    """The same scans must produce the same split, or metrics are not comparable."""
    scans = [make_scan(f"device-{d}", minute) for d in range(4) for minute in range(3)]
    first = split_by_device_and_time(scans)
    second = split_by_device_and_time(list(reversed(scans)))
    assert [s.id for s in first[0]] == [s.id for s in second[0]]
    assert [s.id for s in first[1]] == [s.id for s in second[1]]


def test_empty_input_gives_two_empty_splits() -> None:
    """Training before any scans arrive should be a no-op, not a crash."""
    assert split_by_device_and_time([]) == ([], [])


def test_labelled_pairs_skips_unlabelled_scans() -> None:
    """Unlabelled scans are still stored, but they are not training data."""
    images = InMemoryImageStore()
    labelled = make_scan("device-1", 0, label="NL-AMS-0001")
    unlabelled = make_scan("device-1", 1, label=None)
    for scan in (labelled, unlabelled):
        images.put(scan.image_key, png_bytes())
    pairs = labelled_pairs([labelled, unlabelled], images)
    assert len(pairs) == 1
    image, label = pairs[0]
    assert label == "NL-AMS-0001"
    assert image.size == (8, 8)
