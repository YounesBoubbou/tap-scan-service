"""Pydantic v2 schemas: the contract between the app, the API and storage."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel


class LabelSource(str, Enum):
    """Where the ground truth label on a scan came from."""

    QR_DECODE = "qr_decode"
    RESOLUTION = "resolution"
    SYNTHETIC = "synthetic"


class ScanIn(BaseModel):
    """Metadata the mobile app sends alongside one sticker photo."""

    device_id: str
    app_version: str
    captured_at: datetime
    lat: float
    lon: float
    gps_accuracy_m: float
    qr_decode_success: bool
    qr_payload: str | None = None
    client_focus_score: float | None = None


class ScanOut(ScanIn):
    """A stored scan: what the client sent plus what the server derived."""

    id: str
    image_key: str
    blur_score: float
    label: str | None = None
    label_source: LabelSource | None = None
    received_at: datetime


class ResolutionIn(BaseModel):
    """The sticker ID learned once the driver plugged in, used as a late label."""

    sticker_id: str


class TrainRequest(BaseModel):
    """Hyperparameters for one fine-tuning run."""

    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 5e-5
    base_version: str | None = None


class EvalReport(BaseModel):
    """Holdout metrics for one model, overall and on the hard cases."""

    n_samples: int
    n_hard_cases: int
    cer: float
    exact_match: float
    hard_case_cer: float
    hard_case_exact_match: float


class ModelVersion(BaseModel):
    """A trained checkpoint plus the metrics that decided whether to promote it."""

    version: str
    created_at: datetime
    base_version: str | None = None
    cer: float
    exact_match: float
    hard_case_exact_match: float
    promoted: bool
    n_train: int
    n_holdout: int
