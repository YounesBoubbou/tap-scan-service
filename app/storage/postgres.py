"""Postgres implementation of ScanRepository, the shape the service runs in production.

Written as raw SQL rather than an ORM so the schema, indexes and constraints are all visible
here. psycopg is imported inside connect(), so this module needs no driver to import.
"""

from __future__ import annotations

from typing import Any

from app.schemas import LabelSource, ModelVersion, ScanOut

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id                 UUID PRIMARY KEY,
    device_id          TEXT NOT NULL,
    app_version        TEXT NOT NULL,
    captured_at        TIMESTAMPTZ NOT NULL,
    received_at        TIMESTAMPTZ NOT NULL,
    lat                DOUBLE PRECISION NOT NULL,
    lon                DOUBLE PRECISION NOT NULL,
    gps_accuracy_m     DOUBLE PRECISION NOT NULL,
    qr_decode_success  BOOLEAN NOT NULL,
    qr_payload         TEXT,
    client_focus_score DOUBLE PRECISION,
    image_key          TEXT NOT NULL,
    blur_score         DOUBLE PRECISION NOT NULL,
    label              TEXT,
    label_source       TEXT,
    CONSTRAINT label_and_source_agree CHECK ((label IS NULL) = (label_source IS NULL)),
    CONSTRAINT label_source_known CHECK (label_source IN ('qr_decode', 'resolution', 'synthetic'))
);
-- scans_device_captured serves split_by_device_and_time. scans_labelled is partial because
-- list_labelled builds the training set and never reads the unlabelled rows.
CREATE INDEX IF NOT EXISTS scans_device_captured ON scans (device_id, captured_at);
CREATE INDEX IF NOT EXISTS scans_labelled ON scans (captured_at) WHERE label IS NOT NULL;
CREATE TABLE IF NOT EXISTS model_versions (
    version               TEXT PRIMARY KEY,
    created_at            TIMESTAMPTZ NOT NULL,
    base_version          TEXT REFERENCES model_versions (version),
    cer                   DOUBLE PRECISION NOT NULL,
    exact_match           DOUBLE PRECISION NOT NULL,
    hard_case_exact_match DOUBLE PRECISION NOT NULL,
    promoted              BOOLEAN NOT NULL,
    n_train               INTEGER NOT NULL,
    n_holdout             INTEGER NOT NULL
);
"""


def connect(dsn: str) -> Any:
    """Open one connection with dict rows, importing psycopg only when we really connect."""
    import psycopg
    from psycopg.rows import dict_row
    return psycopg.connect(dsn, row_factory=dict_row)


def create_schema(connection: Any) -> None:
    """Apply SCHEMA once at startup. A real deployment would run migrations instead."""
    with connection.cursor() as cursor:
        cursor.execute(SCHEMA)
    connection.commit()


def to_scan(row: dict[str, Any]) -> ScanOut:
    """Rebuild a ScanOut from one row, which also validates every SELECT * this file runs."""
    return ScanOut(**{**row, "id": str(row["id"])})


class PostgresScanRepository:
    """ScanRepository backed by Postgres. It conforms structurally and subclasses nothing."""

    def __init__(self, connection: Any) -> None:
        """Hold an open connection, typed Any so this module never imports the driver."""
        self._connection = connection

    def _run(self, sql: str, params: tuple) -> list[dict[str, Any]]:
        """Run one statement, commit it, and return whatever rows it produced."""
        with self._connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall() if cursor.description else []
        self._connection.commit()
        return rows

    def add(self, scan: ScanOut) -> ScanOut:
        """Store a new scan and return it."""
        self._run(
            """
            INSERT INTO scans (
                id, device_id, app_version, captured_at, received_at, lat, lon,
                gps_accuracy_m, qr_decode_success, qr_payload, client_focus_score,
                image_key, blur_score, label, label_source
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                scan.id, scan.device_id, scan.app_version, scan.captured_at,
                scan.received_at, scan.lat, scan.lon, scan.gps_accuracy_m,
                scan.qr_decode_success, scan.qr_payload, scan.client_focus_score,
                scan.image_key, scan.blur_score, scan.label,
                None if scan.label_source is None else scan.label_source.value,
            ),
        )
        return scan

    def get(self, scan_id: str) -> ScanOut | None:
        """Return one scan by id, or None when it does not exist."""
        rows = self._run("SELECT * FROM scans WHERE id = %s", (scan_id,))
        return to_scan(rows[0]) if rows else None

    def list_all(self) -> list[ScanOut]:
        """Return every stored scan, oldest first so callers see a stable order."""
        sql = "SELECT * FROM scans ORDER BY captured_at, id"
        return [to_scan(row) for row in self._run(sql, ())]

    def list_labelled(self) -> list[ScanOut]:
        """Return only the scans that carry a ground truth label."""
        sql = "SELECT * FROM scans WHERE label IS NOT NULL ORDER BY captured_at, id"
        return [to_scan(row) for row in self._run(sql, ())]

    def set_label(self, scan_id: str, label: str, source: LabelSource) -> ScanOut | None:
        """Attach a label to an existing scan, or return None when the id is unknown."""
        # RETURNING gives the updated row in one round trip, and an unknown id gives none.
        rows = self._run(
            "UPDATE scans SET label = %s, label_source = %s WHERE id = %s RETURNING *",
            (label, source.value, scan_id),
        )
        return to_scan(rows[0]) if rows else None

    def add_model_version(self, version: ModelVersion) -> ModelVersion:
        """Record the outcome of one training run."""
        self._run(
            """
            INSERT INTO model_versions (
                version, created_at, base_version, cer, exact_match,
                hard_case_exact_match, promoted, n_train, n_holdout
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                version.version, version.created_at, version.base_version, version.cer,
                version.exact_match, version.hard_case_exact_match, version.promoted,
                version.n_train, version.n_holdout,
            ),
        )
        return version

    def list_model_versions(self) -> list[ModelVersion]:
        """Return every recorded model version, oldest first."""
        sql = "SELECT * FROM model_versions ORDER BY created_at, version"
        return [ModelVersion(**row) for row in self._run(sql, ())]
