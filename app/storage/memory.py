"""In-memory implementations of the storage protocols, used by tests and the demo."""

from __future__ import annotations

import uuid

from app.schemas import LabelSource, ModelVersion, ScanOut


class InMemoryScanRepository:
    """Dict backed ScanRepository. Data lives only as long as the process."""

    def __init__(self) -> None:
        """Start empty."""
        self._scans: dict[str, ScanOut] = {}
        self._versions: list[ModelVersion] = []

    def add(self, scan: ScanOut) -> ScanOut:
        """Store a new scan and return it."""
        self._scans[scan.id] = scan
        return scan

    def get(self, scan_id: str) -> ScanOut | None:
        """Return one scan by id, or None when it does not exist."""
        return self._scans.get(scan_id)

    def list_all(self) -> list[ScanOut]:
        """Return every stored scan."""
        return list(self._scans.values())

    def list_labelled(self) -> list[ScanOut]:
        """Return only the scans that carry a ground truth label."""
        return [scan for scan in self._scans.values() if scan.label is not None]

    def set_label(self, scan_id: str, label: str, source: LabelSource) -> ScanOut | None:
        """Attach a label to an existing scan, or return None when the id is unknown."""
        scan = self._scans.get(scan_id)
        if scan is None:
            return None
        updated = scan.model_copy(update={"label": label, "label_source": source})
        self._scans[scan_id] = updated
        return updated

    def add_model_version(self, version: ModelVersion) -> ModelVersion:
        """Record the outcome of one training run."""
        self._versions.append(version)
        return version

    def list_model_versions(self) -> list[ModelVersion]:
        """Return every recorded model version, oldest first."""
        return list(self._versions)


class InMemoryImageStore:
    """Dict backed ImageStore standing in for an S3 bucket."""

    def __init__(self) -> None:
        """Start empty."""
        self._blobs: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> str:
        """Store image bytes under a key and return that key."""
        self._blobs[key] = data
        return key

    def get(self, key: str) -> bytes:
        """Return the bytes stored under a key."""
        return self._blobs[key]


class InMemoryJobQueue:
    """List backed JobQueue. Nothing consumes it yet, jobs just accumulate."""

    def __init__(self) -> None:
        """Start empty."""
        self._jobs: list[tuple[str, str, dict]] = []

    def enqueue(self, name: str, payload: dict) -> str:
        """Queue a named job with its arguments and return the new job id."""
        job_id = str(uuid.uuid4())
        self._jobs.append((job_id, name, payload))
        return job_id

    def pending(self) -> list[tuple[str, str, dict]]:
        """Return queued jobs as (job_id, name, payload) tuples."""
        return list(self._jobs)
