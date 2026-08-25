"""Scoring a model, and the rule that decides whether it is allowed to replace the old one.

Two metrics, because they answer different questions. CER says how close the read
was. Exact match says whether the driver actually got plugged in, and a sticker ID
that is one character wrong is just as useless as one that is entirely wrong.
"""

from __future__ import annotations

import jiwer

from app.schemas import EvalReport, ModelVersion, ScanOut


def cer(references: list[str], predictions: list[str]) -> float:
    """Character error rate over the whole set, where 0.0 is perfect."""
    if not references:
        return 0.0
    return float(jiwer.cer(references, predictions))


def exact_match(references: list[str], predictions: list[str]) -> float:
    """Fraction of IDs read exactly right, which is the only read that unblocks a driver."""
    if not references:
        return 0.0
    hits = sum(1 for ref, pred in zip(references, predictions, strict=True) if ref == pred)
    return hits / len(references)


def hard_case_split(
    scans: list[ScanOut],
    predictions: list[str],
) -> tuple[list[str], list[str]]:
    """Keep only the pairs whose QR decode failed on the phone, which is why OCR ran at all."""
    references: list[str] = []
    hard_predictions: list[str] = []
    for scan, prediction in zip(scans, predictions, strict=True):
        if not scan.qr_decode_success and scan.label is not None:
            references.append(scan.label)
            hard_predictions.append(prediction)
    return references, hard_predictions


def build_report(scans: list[ScanOut], predictions: list[str]) -> EvalReport:
    """Score one model on a holdout, overall and on the hard cases separately."""
    references = [scan.label for scan in scans if scan.label is not None]
    hard_references, hard_predictions = hard_case_split(scans, predictions)
    return EvalReport(
        n_samples=len(references),
        n_hard_cases=len(hard_references),
        cer=cer(references, predictions),
        exact_match=exact_match(references, predictions),
        hard_case_cer=cer(hard_references, hard_predictions),
        hard_case_exact_match=exact_match(hard_references, hard_predictions),
    )


def should_promote(current: ModelVersion | None, candidate: EvalReport) -> bool:
    """Promote only if the hard cases improve and overall CER has not regressed."""
    if current is None:
        return True
    improves_hard_cases = candidate.hard_case_exact_match > current.hard_case_exact_match
    holds_overall = candidate.cer <= current.cer
    return improves_hard_cases and holds_overall
