# ---- Backend (FastAPI + ML pipelines) ----
FROM python:3.11-slim

# System deps: Tesseract OCR (+ Hindi), FFmpeg (audio), Poppler (pdf2image)
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-hin ffmpeg poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU PyTorch (Docker image is CPU by default; see DEPLOYMENT.md for GPU).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ .

# Tesseract lives on PATH inside the container.
ENV TESSERACT_CMD=tesseract
ENV OLLAMA_HOST=http://ollama:11434
ENV WARMUP_ON_STARTUP=1

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
