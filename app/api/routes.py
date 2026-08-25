"""The four HTTP routes: ingest a scan, resolve its label, train, list models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from app.ml import quality
from app.ml.train import run_training
from app.schemas import (
    LabelSource,
    ModelVersion,
    ResolutionIn,
    ScanIn,
    ScanOut,
    TrainRequest,
)
from app.storage.interfaces import ImageStore, JobQueue, ScanRepository

router = APIRouter()


def get_scans(request: Request) -> ScanRepository:
    """Hand the route the scan repository wired up in the app factory."""
    return request.app.state.scans


def get_images(request: Request) -> ImageStore:
    """Hand the route the image store wired up in the app factory."""
    return request.app.state.images


def get_jobs(request: Request) -> JobQueue:
    """Hand the route the job queue wired up in the app factory."""
    return request.app.state.jobs


@router.post("/scans", response_model=ScanOut, status_code=201)
async def create_scan(
    meta: str = Form(...),
    image: UploadFile = File(...),
    scans: ScanRepository = Depends(get_scans),
    images: ImageStore = Depends(get_images),
) -> ScanOut:
    """Ingest one scan: store the image, score it, and self label it if the QR decoded."""
    try:
        payload = ScanIn.model_validate_json(meta)
    except ValidationError as error:
        # The meta field is a JSON string, so FastAPI cannot validate it for us.
        raise HTTPException(status_code=422, detail=error.errors(include_url=False))
    data = await image.read()
    try:
        picture = quality.load_image(data)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    scan_id = str(uuid.uuid4())
    image_key = images.put(f"scans/{scan_id}.png", data)
    label = payload.qr_payload if payload.qr_decode_success else None
    scan = ScanOut(
        **payload.model_dump(),
        id=scan_id,
        image_key=image_key,
        blur_score=quality.blur_score(picture),
        label=label,
        label_source=LabelSource.QR_DECODE if label is not None else None,
        received_at=datetime.now(timezone.utc),
    )
    return scans.add(scan)


@router.post("/scans/{scan_id}/resolution", response_model=ScanOut)
def resolve_scan(
    scan_id: str,
    body: ResolutionIn,
    scans: ScanRepository = Depends(get_scans),
) -> ScanOut:
    """Label a failed scan after the fact with the sticker ID of the charger used."""
    updated = scans.set_label(scan_id, body.sticker_id, LabelSource.RESOLUTION)
    if updated is None:
        raise HTTPException(status_code=404, detail="scan not found")
    return updated


@router.post("/train", response_model=ModelVersion)
def start_training(
    body: TrainRequest,
    scans: ScanRepository = Depends(get_scans),
    images: ImageStore = Depends(get_images),
    jobs: JobQueue = Depends(get_jobs),
) -> ModelVersion:
    """Fine-tune on the labelled scans and return the version that run produced."""
    # The queue records the run so the production seam is real. A deployment would
    # have a worker pop it, but here we run inline so the demo stays one command.
    jobs.enqueue("train", body.model_dump())
    return run_training(scans, images, body)


@router.get("/models", response_model=list[ModelVersion])
def list_models(scans: ScanRepository = Depends(get_scans)) -> list[ModelVersion]:
    """List every model version we trained, with its metrics and promotion decision."""
    return scans.list_model_versions()
