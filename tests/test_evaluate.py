"""Metric and promotion gate tests. Pure functions, so no model is ever loaded here."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.ml.evaluate import (
    build_report,
    cer,
    exact_match,
    hard_case_split,
    should_promote,
)
from app.schemas import EvalReport, LabelSource, ModelVersion, ScanOut

CAPTURED = datetime(2026, 8, 24, 9, 0, tzinfo=timezone.utc)


def make_scan(scan_id: str, label: str, qr_decode_success: bool) -> ScanOut:
    """Build one labelled scan, where qr_decode_success decides if it is a hard case."""
    return ScanOut(
        device_id="device-1",
        app_version="1.0.0",
        captured_at=CAPTURED,
        lat=52.37,
        lon=4.89,
        gps_accuracy_m=5.0,
        qr_decode_success=qr_decode_success,
        qr_payload=label if qr_decode_success else None,
        id=scan_id,
        image_key=f"scans/{scan_id}.png",
        blur_score=100.0,
        label=label,
        label_source=LabelSource.QR_DECODE if qr_decode_success else LabelSource.RESOLUTION,
        received_at=CAPTURED,
    )


def make_report(cer_value: float, hard_exact: float) -> EvalReport:
    """Build a candidate report, varying only the two fields the gate reads."""
    return EvalReport(
        n_samples=10,
        n_hard_cases=4,
        cer=cer_value,
        exact_match=0.5,
        hard_case_cer=0.2,
        hard_case_exact_match=hard_exact,
    )


def make_version(cer_value: float, hard_exact: float) -> ModelVersion:
    """Build the promoted version a candidate has to beat."""
    return ModelVersion(
        version="v20260824-090000",
        created_at=CAPTURED,
        cer=cer_value,
        exact_match=0.5,
        hard_case_exact_match=hard_exact,
        promoted=True,
        n_train=30,
        n_holdout=10,
    )


def test_cer_is_zero_when_every_read_is_perfect() -> None:
    """The floor of the metric, worth pinning so a broken wiring shows up immediately."""
    assert cer(["NL-AMS-0001"], ["NL-AMS-0001"]) == 0.0


def test_cer_counts_characters_not_whole_strings() -> None:
    """One wrong character out of eleven is a small CER but a total exact match failure."""
    score = cer(["NL-AMS-0001"], ["NL-AMS-0002"])
    assert 0.0 < score < 0.2
    assert exact_match(["NL-AMS-0001"], ["NL-AMS-0002"]) == 0.0


def test_exact_match_is_the_fraction_read_perfectly() -> None:
    """Two of four right is 0.5, no partial credit anywhere."""
    references = ["A1", "B2", "C3", "D4"]
    predictions = ["A1", "B2", "C9", "XX"]
    assert exact_match(references, predictions) == 0.5


def test_empty_input_scores_zero_rather_than_crashing() -> None:
    """Training before any holdout exists must not blow up the whole run."""
    assert cer([], []) == 0.0
    assert exact_match([], []) == 0.0


def test_mismatched_lengths_are_an_error() -> None:
    """Silently zipping away a missing prediction would quietly inflate the score."""
    with pytest.raises(ValueError):
        exact_match(["A1", "B2"], ["A1"])


def test_hard_case_split_keeps_only_failed_decodes() -> None:
    """The hard cases are the scans that needed OCR, which is what the gate is built on."""
    scans = [
        make_scan("s1", "A1", qr_decode_success=True),
        make_scan("s2", "B2", qr_decode_success=False),
        make_scan("s3", "C3", qr_decode_success=False),
    ]
    references, predictions = hard_case_split(scans, ["A1", "XX", "C3"])
    assert references == ["B2", "C3"]
    assert predictions == ["XX", "C3"]


def test_build_report_scores_hard_cases_separately() -> None:
    """Overall numbers hide the failure mode, so the report carries both."""
    scans = [
        make_scan("s1", "A1", qr_decode_success=True),
        make_scan("s2", "B2", qr_decode_success=False),
    ]
    report = build_report(scans, ["A1", "XX"])
    assert report.n_samples == 2
    assert report.n_hard_cases == 1
    assert report.exact_match == 0.5
    assert report.hard_case_exact_match == 0.0


def test_first_model_is_always_promoted() -> None:
    """With nothing to compare against, the first trained model becomes the baseline."""
    assert should_promote(None, make_report(cer_value=0.4, hard_exact=0.1)) is True


def test_promoted_when_hard_cases_improve_and_cer_holds() -> None:
    """This is the case the gate exists to allow."""
    current = make_version(cer_value=0.20, hard_exact=0.50)
    candidate = make_report(cer_value=0.18, hard_exact=0.60)
    assert should_promote(current, candidate) is True


def test_blocked_when_hard_cases_do_not_improve() -> None:
    """A model that is better on easy scans and no better on hard ones is not progress."""
    current = make_version(cer_value=0.20, hard_exact=0.50)
    candidate = make_report(cer_value=0.05, hard_exact=0.50)
    assert should_promote(current, candidate) is False


def test_blocked_when_overall_cer_regresses() -> None:
    """Winning the hard cases by breaking everything else is the trade we refuse."""
    current = make_version(cer_value=0.20, hard_exact=0.50)
    candidate = make_report(cer_value=0.35, hard_exact=0.90)
    assert should_promote(current, candidate) is False
