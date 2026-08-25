"""Route level tests. Every request goes through the real app with in-memory storage."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import create_app
from app.ml import model, train


@pytest.fixture()
def client() -> TestClient:
    """Give each test a fresh app so scans never leak between tests."""
    return TestClient(create_app())


def png_bytes() -> bytes:
    """Encode a small high contrast image, so ingest has a real photo to score."""
    image = Image.new("RGB", (64, 32), "white")
    ImageDraw.Draw(image).text((4, 10), "NL-AMS-0042", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def default_meta(**overrides: object) -> dict:
    """Valid scan metadata, with any field replaced by the test that cares about it."""
    meta = {
        "device_id": "device-1",
        "app_version": "1.2.0",
        "captured_at": "2026-08-24T10:00:00Z",
        "lat": 52.37,
        "lon": 4.89,
        "gps_accuracy_m": 5.0,
        "qr_decode_success": True,
        "qr_payload": "NL-AMS-0042",
        "client_focus_score": 0.8,
    }
    meta.update(overrides)
    return meta


def post_scan(client: TestClient, **overrides: object) -> dict:
    """Post one scan with sensible defaults and return the response body."""
    meta = default_meta(**overrides)
    response = client.post(
        "/scans",
        data={"meta": json.dumps(meta)},
        files={"image": ("scan.png", io.BytesIO(png_bytes()), "image/png")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_decoded_scan_is_labelled_from_its_qr_payload(client: TestClient) -> None:
    """A scan whose QR decoded needs no human input to become training data."""
    body = post_scan(client)
    assert body["label"] == "NL-AMS-0042"
    assert body["label_source"] == "qr_decode"
    assert body["image_key"] == f"scans/{body['id']}.png"
    assert body["blur_score"] > 0.0


def test_failed_scan_starts_unlabelled(client: TestClient) -> None:
    """A scan the client could not decode is stored, but with no label yet."""
    body = post_scan(client, qr_decode_success=False, qr_payload=None)
    assert body["label"] is None
    assert body["label_source"] is None


def test_resolution_labels_a_failed_scan(client: TestClient) -> None:
    """Plugging in later tells us what the sticker said, which labels the hard case."""
    scan = post_scan(client, qr_decode_success=False, qr_payload=None)
    response = client.post(
        f"/scans/{scan['id']}/resolution", json={"sticker_id": "NL-RTM-0007"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "NL-RTM-0007"
    assert body["label_source"] == "resolution"


def test_resolution_of_unknown_scan_is_404(client: TestClient) -> None:
    """A resolution for a scan we never received is a client error, not a new row."""
    response = client.post(
        "/scans/does-not-exist/resolution", json={"sticker_id": "NL-RTM-0007"}
    )
    assert response.status_code == 404


def test_invalid_meta_is_rejected(client: TestClient) -> None:
    """Bad metadata must fail loudly rather than store a half valid scan."""
    response = client.post(
        "/scans",
        data={"meta": '{"device_id": "device-1"}'},
        files={"image": ("scan.png", io.BytesIO(b"x"), "image/png")},
    )
    assert response.status_code == 422


def test_upload_that_is_not_an_image_is_rejected(client: TestClient) -> None:
    """We score every upload on ingest, so undecodable bytes must never be stored."""
    response = client.post(
        "/scans",
        data={"meta": json.dumps(default_meta())},
        files={"image": ("scan.png", io.BytesIO(b"not-a-png"), "image/png")},
    )
    assert response.status_code == 422


def test_train_runs_and_records_a_version(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /train trains, scores the holdout and records the promotion decision."""
    # Everything that would touch real weights is replaced, so this never downloads.
    monkeypatch.setattr(model, "load", lambda version=None: "fake-model")
    monkeypatch.setattr(model, "save", lambda loaded, version: None)
    monkeypatch.setattr(train, "freeze_for_finetune", lambda loaded: [])
    monkeypatch.setattr(train, "make_optimizer", lambda trainable, learning_rate: None)
    monkeypatch.setattr(train, "train_one_epoch", lambda *args, **kwargs: 0.42)
    # A perfect fake predictor, so the holdout scores 1.0 and the gate has to promote.
    monkeypatch.setattr(model, "predict", lambda loaded, images: ["NL-AMS-0002"])

    post_scan(client, device_id="device-1", captured_at="2026-08-24T10:00:00Z")
    post_scan(client, device_id="device-2", captured_at="2026-08-24T11:00:00Z",
              qr_payload="NL-AMS-0002")

    response = client.post("/train", json={"epochs": 1})
    assert response.status_code == 200, response.text
    version = response.json()
    assert version["n_train"] == 1
    assert version["n_holdout"] == 1
    assert version["exact_match"] == 1.0
    assert version["promoted"] is True

    listed = client.get("/models").json()
    assert [v["version"] for v in listed] == [version["version"]]


def test_models_is_empty_before_any_training(client: TestClient) -> None:
    """GET /models is a list, empty until a training run records a version."""
    response = client.get("/models")
    assert response.status_code == 200
    assert response.json() == []
