"""One fine-tuning run: build the data, train, score the holdout, decide, record.

The loop is written out by hand rather than handed to Seq2SeqTrainer. It is a few
more lines, but every step of it is visible and can be defended in review.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from PIL import Image

from app.ml import evaluate, model
from app.ml.dataset import labelled_pairs, split_by_device_and_time
from app.schemas import ModelVersion, TrainRequest
from app.storage.interfaces import ImageStore, ScanRepository


def new_version_name(now: datetime) -> str:
    """Name a checkpoint after the second it was trained, so versions sort by age."""
    return now.strftime("v%Y%m%d-%H%M%S")


# Only the tail of the decoder is trained. Three reasons point the same way: with a
# few dozen labelled scans, updating 334M parameters is overfitting, the failure this
# model actually has is the receipt language prior it learned from SROIE and that
# lives in the decoder, and full AdamW state for 334M parameters does not fit in RAM.
TRAINABLE_DECODER_LAYERS = 2


def freeze_for_finetune(loaded: model.LoadedModel) -> list[Any]:
    """Freeze everything but the last decoder layers and the output head, and list what is left."""
    for parameter in loaded.model.parameters():
        parameter.requires_grad = False
    layers = loaded.model.decoder.model.decoder.layers
    tail = list(layers[-TRAINABLE_DECODER_LAYERS:]) + [loaded.model.decoder.output_projection]
    for module in tail:
        for parameter in module.parameters():
            parameter.requires_grad = True
    return [parameter for parameter in loaded.model.parameters() if parameter.requires_grad]


def make_optimizer(trainable: list[Any], learning_rate: float) -> Any:
    """Build the optimizer, kept separate so a test can swap it out without torch."""
    import torch

    return torch.optim.AdamW(trainable, lr=learning_rate)


def make_batch(loaded: model.LoadedModel, pairs: list[tuple[Image.Image, str]]) -> tuple[Any, Any]:
    """Turn (image, label) pairs into pixel values and label token ids for one step."""
    images = [image.convert("RGB") for image, _ in pairs]
    labels = [label for _, label in pairs]
    pixel_values = loaded.processor(images=images, return_tensors="pt").pixel_values
    tokens = loaded.processor.tokenizer(labels, padding=True, return_tensors="pt").input_ids
    # -100 tells cross entropy to ignore padding. Without it the model is rewarded
    # for predicting pad tokens, which is most of a short sticker ID.
    tokens[tokens == loaded.processor.tokenizer.pad_token_id] = -100
    return pixel_values, tokens


def train_one_epoch(
    loaded: model.LoadedModel,
    pairs: list[tuple[Image.Image, str]],
    batch_size: int,
    optimizer: Any,
) -> float:
    """Run one pass over the training pairs and return the mean loss."""
    loaded.model.train()
    total = 0.0
    steps = 0
    for start in range(0, len(pairs), batch_size):
        pixel_values, labels = make_batch(loaded, pairs[start : start + batch_size])
        loss = loaded.model(pixel_values=pixel_values, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total += float(loss)
        steps += 1
    return total / max(steps, 1)


def current_promoted(scans: ScanRepository) -> ModelVersion | None:
    """Return the model currently in production, which is the one a candidate must beat."""
    promoted = [version for version in scans.list_model_versions() if version.promoted]
    return promoted[-1] if promoted else None


def run_training(
    scans: ScanRepository,
    images: ImageStore,
    request: TrainRequest,
) -> ModelVersion:
    """Fine-tune on the labelled scans, score the holdout, and record the decision."""
    labelled = scans.list_labelled()
    train_scans, holdout_scans = split_by_device_and_time(labelled)
    loaded = model.load(request.base_version)

    train_pairs = labelled_pairs(train_scans, images)
    optimizer = make_optimizer(freeze_for_finetune(loaded), request.learning_rate)
    for _ in range(request.epochs):
        train_one_epoch(loaded, train_pairs, request.batch_size, optimizer)

    holdout_pairs = labelled_pairs(holdout_scans, images)
    predictions = model.predict(loaded, [image for image, _ in holdout_pairs])
    report = evaluate.build_report(holdout_scans, predictions)

    promoted = evaluate.should_promote(current_promoted(scans), report)
    now = datetime.now(timezone.utc)
    version = ModelVersion(
        version=new_version_name(now),
        created_at=now,
        base_version=request.base_version,
        cer=report.cer,
        exact_match=report.exact_match,
        hard_case_exact_match=report.hard_case_exact_match,
        promoted=promoted,
        n_train=len(train_scans),
        n_holdout=len(holdout_scans),
    )
    # Only a promoted model is worth the disk. A rejected candidate leaves a row
    # with its metrics so the next run can see what was already tried.
    if promoted:
        model.save(loaded, version.version)
    return scans.add_model_version(version)
