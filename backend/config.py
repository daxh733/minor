"""
Central configuration for the Multimodal Offline RAG backend.

Tune this ONE file (or set the matching env vars). All models are open-source
and run fully OFFLINE after the first download.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

# ------------------------------------------------------------------ Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STORE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORE_DIR / "chroma"
SESSIONS_DIR = STORE_DIR / "sessions"
USERS_FILE = STORE_DIR / "users.json"          # registered accounts
SECRET_FILE = STORE_DIR / "secret.key"         # HMAC signing key for tokens
STATIC_DIR = BASE_DIR.parent / "frontend" / "dist"

for _p in (DATA_DIR, STORE_DIR, CHROMA_DIR, SESSIONS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------ Embeddings
TEXT_EMBED_MODEL = os.getenv(
    "TEXT_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
TEXT_EMBED_DIM = 384
CLIP_MODEL = "clip-ViT-B-32"
CLIP_EMBED_DIM = 512
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))
WARMUP_ON_STARTUP = os.getenv("WARMUP_ON_STARTUP", "1") == "1"

# ------------------------------------------------------------------ Image / OCR
BLIP_CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
# OCR engine: "easyocr" (deep-learning, accurate) or "tesseract".
OCR_ENGINE = os.getenv("OCR_ENGINE", "easyocr")
# EasyOCR languages. "en" default; add "hi" for Hindi -> ["en","hi"] via "en,hi".
EASYOCR_LANGS = [s for s in os.getenv("EASYOCR_LANGS", "en").split(",") if s]
# Tesseract (fallback) settings.
TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe" if os.name == "nt" else "tesseract")
OCR_LANG = os.getenv("OCR_LANG", "eng")
OCR_CONFIG = os.getenv("OCR_CONFIG", "--oem 1 --psm 6")
# Upscale small images before OCR (helps low-res screenshots a lot).
OCR_MIN_WIDTH = 1400
# Chunk long OCR text so big images become several precise, citable chunks.
OCR_CHUNK_WORDS = 120

# ------------------------------------------------------------------ Audio
# ------------------------------------------------------------------ Audio
# Use "medium.en" if you mostly speak English.
# Use "medium" if you want multilingual speech.
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
WHISPER_COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "en")  # change to hi, etc. if needed
WHISPER_TASK = os.getenv("WHISPER_TASK", "transcribe")
WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "8"))
WHISPER_VAD_FILTER = os.getenv("WHISPER_VAD_FILTER", "1") == "1"
WHISPER_CONDITION_ON_PREVIOUS_TEXT = os.getenv("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "0") == "1"
WHISPER_INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "")
# Smaller windows = more precise "play from HH:MM:SS" timecodes.
AUDIO_CHUNK_SECONDS = int(os.getenv("AUDIO_CHUNK_SECONDS", "12"))

# ------------------------------------------------------------------ Chunking
CHUNK_SIZE_WORDS = 220
CHUNK_OVERLAP_WORDS = 40
# ------------------------------------------------------------------ Chunking strategy
CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "semantic")  # semantic | word
SEMANTIC_MIN_WORDS = int(os.getenv("SEMANTIC_MIN_WORDS", "80"))
SEMANTIC_SIM_THRESHOLD = float(os.getenv("SEMANTIC_SIM_THRESHOLD", "0.58"))
# ------------------------------------------------------------------ Retrieval
# ------------------------------------------------------------------ Retrieval fusion
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
DENSE_CANDIDATES = int(os.getenv("DENSE_CANDIDATES", "40"))
BM25_CANDIDATES = int(os.getenv("BM25_CANDIDATES", "40"))
FUSION_RRF_K = int(os.getenv("FUSION_RRF_K", "60"))
TEXT_WEIGHT = 1.0
CLIP_WEIGHT = 1.0
# ------------------------------------------------------------------ Reranking
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "1") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
# Use BAAI/bge-reranker-large for higher quality, slower throughput:
# RERANK_MODEL = "BAAI/bge-reranker-large"
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "16"))

# ------------------------------------------------------------------ LLM (Ollama)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
LLM_TEMPERATURE = 0.1
LLM_NUM_CTX = 8192
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "4"))

# ------------------------------------------------------------------ Redis cache
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "600"))
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
# ------------------------------------------------------------------ Auth
TOKEN_TTL_HOURS = int(os.getenv("TOKEN_TTL_HOURS", str(24 * 7)))  # 1 week

# ------------------------------------------------------------------ Chroma
TEXT_COLLECTION = "rag_text"
IMAGE_COLLECTION = "rag_image"
