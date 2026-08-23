"""
Document parsing -> text + image records with citation metadata.

  * PDF  : PyMuPDF (fitz) gives us text PER PAGE, so every chunk keeps its
           page number -> "[1] report.pdf, p.3". If a page has no text
           layer (scanned), we fall back to OCR on a rendered image.
           Embedded images are extracted, saved to image_dir, and pushed
           through the image pipeline (CLIP + BLIP + OCR).
  * DOCX : python-docx reads paragraphs + table cells in document order.
           Embedded images are extracted via document relationships.

Each returned record is a dict the ingest orchestrator knows how to store:
  {"target": "text",  "text": <chunk>, "metadata": {...}}
  {"target": "image", "text": <caption>, "image": <PIL>, "metadata": {...}}
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from ingestion.chunker import chunk_text

# Ignore tiny decorative images (icons, bullets, dividers).
_MIN_W = int(getattr(config, "EMBED_IMAGE_MIN_WIDTH", 80))
_MIN_H = int(getattr(config, "EMBED_IMAGE_MIN_HEIGHT", 80))
_MAX_IMGS = int(getattr(config, "EMBED_IMAGE_MAX_PER_DOC", 40))


def _record(text: str, file: str, page, source_type: str = "text") -> Dict[str, Any]:
    return {
        "target": "text",
        "text": text,
        "metadata": {
            "file": file,
            "modality": "document",
            "source_type": source_type,
            "page": page,
        },
    }


def _safe_stem(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "_"
                   for c in Path(name).stem) or "doc"


def _image_records(pil_img, file: str, image_dir: Optional[Path],
                   page: Optional[int], seq: int) -> List[Dict[str, Any]]:
    """Save an extracted PIL image and build its 3-part ingest records."""
    from ingestion.image_pipeline import build_image_records

    media_file: Optional[str] = None
    if image_dir is not None:
        try:
            image_dir.mkdir(parents=True, exist_ok=True)
            media_file = f"{_safe_stem(file)}__p{page or 0}_img{seq}.png"
            pil_img.save(image_dir / media_file, format="PNG")
        except Exception as exc:
            print(f"[doc-image] save failed: {exc}")
            media_file = None

    return build_image_records(pil_img, file, media_file=media_file, page=page)


# ------------------------------------------------------------------
# PDF
# ------------------------------------------------------------------
def parse_pdf(path: str, image_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    import fitz  # PyMuPDF
    from PIL import Image

    file = Path(path).name
    records: List[Dict[str, Any]] = []
    doc = fitz.open(path)
    seen_xrefs: set = set()
    extracted = 0
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_no = page_index + 1
            text = page.get_text("text").strip()

            if len(text) < 10:
                text = _ocr_pdf_page(page)

            for chunk in chunk_text(text):
                records.append(_record(chunk, file, page_no))

            records.extend(_table_records(page, page_no, file))

            if extracted >= _MAX_IMGS:
                continue
            try:
                for img_info in page.get_images(full=True):
                    if extracted >= _MAX_IMGS:
                        break
                    xref = img_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        base = doc.extract_image(xref)
                        pil = Image.open(io.BytesIO(base["image"])).convert("RGB")
                    except Exception:
                        continue
                    if pil.width < _MIN_W or pil.height < _MIN_H:
                        continue
                    extracted += 1
                    records.extend(_image_records(pil, file, image_dir, page_no, extracted))
            except Exception as exc:
                print(f"[pdf] image extraction p.{page_no}: {exc}")
    finally:
        doc.close()
    return records


def _table_records(page, page_no: int, file: str) -> List[Dict[str, Any]]:
    """Extract tables from a PDF page via PyMuPDF find_tables()."""
    records: List[Dict[str, Any]] = []
    try:
        tabs = page.find_tables()
        for tbl in (tabs.tables if hasattr(tabs, "tables") else []):
            rows = tbl.extract()
            if not rows:
                continue
            lines = []
            for row in rows:
                cells = [str(c).strip() if c is not None else "" for c in row]
                lines.append(" | ".join(cells))
            text = "\n".join(lines).strip()
            if not text:
                continue
            records.append({
                "target": "text",
                "text": text,
                "metadata": {
                    "file": file,
                    "modality": "document",
                    "source_type": "table",
                    "page": page_no,
                },
            })
    except Exception as exc:
        print(f"[pdf] table extraction p.{page_no}: {exc}")
    return records


def _ocr_pdf_page(page) -> str:
    """OCR a scanned PDF page using PaddleOCR first, Tesseract as fallback."""
    try:
        from PIL import Image
        from ingestion.image_pipeline import ocr_image

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

        return ocr_image(img).strip()

    except Exception:
        return ""

# ------------------------------------------------------------------
# DOCX
# ------------------------------------------------------------------
def parse_docx(path: str, image_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    import docx  # python-docx
    from PIL import Image

    file = Path(path).name
    document = docx.Document(path)

    parts: List[str] = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = "\n".join(parts)
    records: List[Dict[str, Any]] = []
    for chunk in chunk_text(full_text):
        records.append(_record(chunk, file, None))

    extracted = 0
    try:
        for rel in document.part.rels.values():
            if extracted >= _MAX_IMGS:
                break
            if "image" not in rel.reltype:
                continue
            try:
                pil = Image.open(io.BytesIO(rel.target_part.blob)).convert("RGB")
            except Exception:
                continue
            if pil.width < _MIN_W or pil.height < _MIN_H:
                continue
            extracted += 1
            records.extend(_image_records(pil, file, image_dir, None, extracted))
    except Exception as exc:
        print(f"[docx] image extraction: {exc}")

    return records


# ------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------
def parse_document(path: str, image_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path, image_dir=image_dir)
    if ext in (".docx", ".doc"):
        return parse_docx(path, image_dir=image_dir)
    raise ValueError(f"Unsupported document type: {ext}")
