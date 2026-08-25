"""Loading, running and saving the OCR model.

The heavy imports live inside the functions on purpose. Importing this module
must stay cheap, so the API and the non-model tests never pay for torch.

predict receives text line crops, not whole stickers. Finding the printed ID
inside a photo happens on the phone, which already knows where the QR block is.
See docs/adr/0002-model-choice.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from PIL import Image

if TYPE_CHECKING:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

BASE_MODEL = "microsoft/trocr-base-printed"
MODELS_DIR = Path("models")

# Sticker IDs are short. Capping generation keeps a confused model from rambling.
MAX_NEW_TOKENS = 24


class LoadedModel(NamedTuple):
    """A processor and its model, which are only ever useful together."""

    processor: TrOCRProcessor
    model: VisionEncoderDecoderModel


def model_path(version: str) -> Path:
    """Return the directory one fine-tuned version is stored under."""
    return MODELS_DIR / version


def align_special_tokens(loaded: LoadedModel) -> LoadedModel:
    """Copy the decoder start and pad ids onto config, where the training pass reads them."""
    generation = loaded.model.generation_config
    tokenizer = loaded.processor.tokenizer
    start, pad = generation.decoder_start_token_id, generation.pad_token_id
    loaded.model.config.decoder_start_token_id = tokenizer.cls_token_id if start is None else start
    loaded.model.config.pad_token_id = tokenizer.pad_token_id if pad is None else pad
    return loaded


def load(version: str | None = None) -> LoadedModel:
    """Load a saved version by name, or the pretrained base when version is None."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    source = BASE_MODEL if version is None else str(model_path(version))
    processor = TrOCRProcessor.from_pretrained(source)
    # Stated explicitly because TrOCRForCausalLM has no SDPA support in transformers.
    # Loading without this works, but only because it quietly falls back to eager.
    model = VisionEncoderDecoderModel.from_pretrained(source, attn_implementation="eager")
    model.eval()
    return align_special_tokens(LoadedModel(processor=processor, model=model))


def predict(loaded: LoadedModel, images: list[Image.Image]) -> list[str]:
    """Read the printed ID out of each text line crop."""
    import torch

    if not images:
        return []
    rgb = [image.convert("RGB") for image in images]
    pixel_values = loaded.processor(images=rgb, return_tensors="pt").pixel_values
    with torch.no_grad():
        tokens = loaded.model.generate(pixel_values, max_new_tokens=MAX_NEW_TOKENS)
    decoded = loaded.processor.batch_decode(tokens, skip_special_tokens=True)
    return [text.strip() for text in decoded]


def save(loaded: LoadedModel, version: str) -> Path:
    """Write the processor and weights under models/<version> so load can find them."""
    path = model_path(version)
    path.mkdir(parents=True, exist_ok=True)
    loaded.processor.save_pretrained(path)
    loaded.model.save_pretrained(path)
    return path
