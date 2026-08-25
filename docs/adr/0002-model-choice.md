# 0002 Model choice

## Context

When QR decoding fails on the phone, the printed ID on the sticker is the only way to
identify the charger. That is a printed text recognition problem, not a detection one.

## Decision

Fine-tune microsoft/trocr-base-printed through TrOCRProcessor and VisionEncoderDecoderModel.
It receives a cropped text line, not the whole sticker. Training is a short manual PyTorch
loop rather than Seq2SeqTrainer, so every step stays visible and defensible in review.

## Alternatives considered

Tesseract needs no training but cannot be improved from our labels. Training from scratch is
hopeless at this data volume. A text detector would add a second model and bounding box labels
we do not have. trocr-large-printed triples inference cost where the base model is not the limit.

## Consequences

The phone crops the ID region from the QR finder pattern geometry it already computed, so no
detector is needed here. Base TrOCR reads clean crops perfectly, so synthetic data must be degraded
to leave headroom, and past that point it falls back on its SROIE prior and emits SALES or ITEM.
