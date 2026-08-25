"""Storage boundaries as Protocols so the app never imports a database driver."""

from __future__ import annotations

from typing import Protocol

from app.schemas import LabelSource, ModelVersion, ScanOut


class ScanRepository(Protocol):
    """Durable rows: scans, their labels, and the model versions we trained."""

    def add(self, scan: ScanOut) -> ScanOut:
        """Store a new scan and return it."""
        ...

    def get(self, scan_id: str) -> ScanOut | None:
        """Return one scan by id, or None when it does not exist."""
        ...

    def list_all(self) -> list[ScanOut]:
        """Return every stored scan."""
        ...

    def list_labelled(self) -> list[ScanOut]:
        """Return only the scans that carry a ground truth label."""
        ...

    def set_label(self, scan_id: str, label: str, source: LabelSource) -> ScanOut | None:
        """Attach a label to an existing scan, or return None when the id is unknown."""
        ...

    def add_model_version(self, version: ModelVersion) -> ModelVersion:
        """Record the outcome of one training run."""
        ...

    def list_model_versions(self) -> list[ModelVersion]:
        """Return every recorded model version, oldest first."""
        ...


class ImageStore(Protocol):
    """Blob storage for the scan images, S3 compatible in production."""

    def put(self, key: str, data: bytes) -> str:
        """Store image bytes under a key and return that key."""
        ...

    def get(self, key: str) -> bytes:
        """Return the bytes stored under a key."""
        ...


class JobQueue(Protocol):
    """Hand slow work off the request thread. Today that is only training."""

    def enqueue(self, name: str, payload: dict) -> str:
        """Queue a named job with its arguments and return the new job id."""
        ...

    def pending(self) -> list[tuple[str, str, dict]]:
        """Return queued jobs as (job_id, name, payload) tuples."""
        ...
