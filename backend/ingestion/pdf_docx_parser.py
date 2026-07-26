"""
Document parsing -> text records with citation metadata.

  * PDF  : PyMuPDF (fitz) gives us text PER PAGE, so every chunk keeps its
           page number -> "[1] report.pdf, p.3". If a page has no text
           layer (scanned), we fall back to OCR on a rendered image.
  * DOCX : python-docx reads paragraphs in order (no real page numbers).

Each returned record is a dict the ingest orchestrator knows how to store:
  {"target": "text", "text": <chunk>, "metadata": {...}}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import config
from ingestion.chunker import chunk_text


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


# ------------------------------------------------------------------
# PDF
# ------------------------------------------------------------------
def parse_pdf(path: str) -> List[Dict[str, Any]]:
    import fitz  # PyMuPDF

    file = Path(path).name
    records: List[Dict[str, Any]] = []
    doc = fitz.open(path)
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_no = page_index + 1
            text = page.get_text("text").strip()

            # Fallback: scanned page with no text layer -> OCR the render.
            if len(text) < 10:
                text = _ocr_pdf_page(page)

            for chunk in chunk_text(text):
                records.append(_record(chunk, file, page_no))
    finally:
        doc.close()
    return records


def _ocr_pdf_page(page) -> str:
    """Render a PDF page to an image and OCR it (for scanned PDFs)."""
    try:
        import io

        import pytesseract
        from PIL import Image

        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img).strip()
    except Exception as exc:  # OCR is best-effort
        print(f"[pdf] OCR fallback failed: {exc}")
        return ""


# ------------------------------------------------------------------
# DOCX
# ------------------------------------------------------------------
def parse_docx(path: str) -> List[Dict[str, Any]]:
    import docx  # python-docx

    file = Path(path).name
    document = docx.Document(path)

    # Paragraph text + table cell text, in document order.
    parts: List[str] = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = "\n".join(parts)
    records: List[Dict[str, Any]] = []
    for chunk in chunk_text(full_text):
        # DOCX has no reliable page numbers; page stays None.
        records.append(_record(chunk, file, None))
    return records


# ------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------
def parse_document(path: str) -> List[Dict[str, Any]]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext in (".docx", ".doc"):
        return parse_docx(path)
    raise ValueError(f"Unsupported document type: {ext}")
