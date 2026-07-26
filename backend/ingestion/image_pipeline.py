"""
Image ingestion -> records for BOTH channels, with STRONG OCR.

Per image we produce:
  1. CLIP image vector  -> IMAGE collection   (visual / text->image search)
  2. OCR text, CHUNKED  -> TEXT collection    (each chunk separately citable)
  3. BLIP caption       -> TEXT collection    (semantic "what is this about")

OCR engine (config.OCR_ENGINE):
  * "easyocr"   : deep-learning OCR, far more accurate on screenshots/photos,
                  multilingual, GPU-accelerated. Falls back to Tesseract if it
                  can't load.
  * "tesseract" : classic engine with heavy image preprocessing.

Large/text-heavy images are split into several OCR chunks so the answer can
cite the exact part it used, and each chunk shows up (with the image) when you
open its citation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageOps, ImageFilter

import config
from ingestion.chunker import chunk_text

# Lazy singletons
_blip_processor = None
_blip_model = None
_easyocr_reader = None


# ------------------------------------------------------------------ captioning
def _load_blip():
    global _blip_processor, _blip_model
    if _blip_model is None:
        from transformers import BlipForConditionalGeneration, BlipProcessor
        print(f"[image] loading BLIP {config.BLIP_CAPTION_MODEL} on {config.DEVICE} ...")
        _blip_processor = BlipProcessor.from_pretrained(config.BLIP_CAPTION_MODEL)
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            config.BLIP_CAPTION_MODEL).to(config.DEVICE)
    return _blip_processor, _blip_model


def caption_image(image: Image.Image) -> str:
    processor, model = _load_blip()
    inputs = processor(image.convert("RGB"), return_tensors="pt").to(config.DEVICE)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True).strip()


# ------------------------------------------------------------------ OCR
def _upscale(image: Image.Image) -> Image.Image:
    """Upscale small images — the single biggest OCR accuracy win."""
    if image.width < config.OCR_MIN_WIDTH:
        scale = config.OCR_MIN_WIDTH / max(1, image.width)
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
    return image


def _load_easyocr():
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr
        print(f"[image] loading EasyOCR {config.EASYOCR_LANGS} gpu={config.DEVICE == 'cuda'} ...")
        _easyocr_reader = easyocr.Reader(config.EASYOCR_LANGS, gpu=(config.DEVICE == "cuda"))
    return _easyocr_reader


def _ocr_easyocr(image: Image.Image) -> str:
    reader = _load_easyocr()
    img = _upscale(image.convert("RGB"))
    # paragraph=True groups words into readable blocks; detail=0 -> just text.
    lines = reader.readtext(np.array(img), detail=0, paragraph=True)
    return "\n".join(lines).strip()


def _ocr_tesseract(image: Image.Image) -> str:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    img = _upscale(image.convert("L"))
    img = ImageOps.autocontrast(img).filter(ImageFilter.SHARPEN)
    text = pytesseract.image_to_string(img, lang=config.OCR_LANG, config=config.OCR_CONFIG)
    return " ".join(text.split()).strip()


def ocr_image(image: Image.Image) -> str:
    """Extract text using the configured engine, with a safe fallback."""
    engine = config.OCR_ENGINE.lower()
    if engine == "easyocr":
        try:
            return _ocr_easyocr(image)
        except Exception as exc:
            print(f"[image] EasyOCR failed ({exc}); falling back to Tesseract.")
    try:
        return _ocr_tesseract(image)
    except Exception as exc:
        print(f"[image] OCR failed ({exc}). See SETUP_GUIDE.md")
        return ""


# ------------------------------------------------------------------ ingest
def parse_image(path: str) -> List[Dict[str, Any]]:
    file = Path(path).name
    image = Image.open(path).convert("RGB")

    caption = caption_image(image)
    ocr_text = ocr_image(image)
    records: List[Dict[str, Any]] = []

    # 1) CLIP visual vector (documents=caption preview)
    records.append({
        "target": "image", "text": caption, "image": image,
        "metadata": {"file": file, "modality": "image", "source_type": "image",
                     "caption": caption},
    })

    # 2) OCR text -> CHUNKS (each independently citable)
    ocr_chunks = chunk_text(ocr_text, size=config.OCR_CHUNK_WORDS, overlap=20) if ocr_text else []
    for i, ch in enumerate(ocr_chunks):
        if len(ch.strip()) < 3:
            continue
        records.append({
            "target": "text", "text": ch,
            "metadata": {"file": file, "modality": "image", "source_type": "ocr",
                         "chunk": i, "chunk_total": len(ocr_chunks)},
        })

    # 3) Caption as searchable text
    records.append({
        "target": "text", "text": caption,
        "metadata": {"file": file, "modality": "image", "source_type": "caption"},
    })
    return records
