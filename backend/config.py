"""
Central configuration for the Multimodal Offline RAG backend.

Tune this ONE file (or set the matching env vars). All models are open-source
and run fully OFFLINE after the first download.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

# ------------------------------------------------------------------ Paths
BASE_DIR = Path(__file__).resolve().parent

# Where writable data lives. In normal (source) runs this stays inside the
# backend folder, so nothing changes for developers. When packaged as a
# PyInstaller exe (sys.frozen), the bundle is read-only, so we redirect writable
# data to a per-user folder. Either case can be overridden with RAG_DATA_HOME.
_FROZEN = getattr(sys, "frozen", False)
_data_home_env = os.getenv("RAG_DATA_HOME")
if _data_home_env:
    DATA_HOME = Path(_data_home_env).expanduser().resolve()
elif _FROZEN:
    _appdata = os.getenv("LOCALAPPDATA") or os.getenv("XDG_DATA_HOME") or str(Path.home())
    DATA_HOME = Path(_appdata) / "MultimodalRag"
else:
    DATA_HOME = BASE_DIR

DATA_DIR = DATA_HOME / "data"
STORE_DIR = DATA_HOME / "storage"
CHROMA_DIR = STORE_DIR / "chroma"
SESSIONS_DIR = STORE_DIR / "sessions"
USERS_FILE = STORE_DIR / "users.json"          # registered accounts
SECRET_FILE = STORE_DIR / "secret.key"         # HMAC signing key for tokens

# Bundled frontend. When frozen, PyInstaller unpacks data files under _MEIPASS;
# in source runs it's the sibling frontend/dist build.
if _FROZEN:
    _bundle_root = Path(getattr(sys, "_MEIPASS", BASE_DIR))
    STATIC_DIR = _bundle_root / "frontend_dist"
else:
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

# OCR Engine
OCR_ENGINE = os.getenv("OCR_ENGINE", "paddleocr")

# PaddleOCR Configuration
PADDLEOCR_LANG = os.getenv("PADDLEOCR_LANG", "en")  # en, ch, latin, etc.
PADDLEOCR_USE_GPU = DEVICE == "cuda"

# Optional future settings
PADDLEOCR_ENABLE_MKLDNN = DEVICE == "cpu"
PADDLEOCR_CPU_THREADS = int(os.getenv("PADDLEOCR_CPU_THREADS", "8"))

# Tesseract fallback (optional)
TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt"
    else "tesseract",
)

OCR_LANG = os.getenv("OCR_LANG", "eng")
OCR_CONFIG = os.getenv("OCR_CONFIG", "--oem 1 --psm 6")

# OCR preprocessing
OCR_MIN_WIDTH = 1400

# OCR chunking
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
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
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

# ------------------------------------------------------------------ LLM providers (hybrid local + cloud)
# The RETRIEVAL pipeline never changes with the provider — only the final
# answer-generation model does. "ollama" is the default, fully-offline local
# model (Qwen). Cloud providers require a per-user API key (encrypted at rest).
DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "ollama")

# Per-user encrypted API keys live here; the Fernet key that encrypts them
# lives in KEYS_SECRET_FILE. Both stay on the local machine.
PROVIDER_KEYS_FILE = STORE_DIR / "provider_keys.json"
KEYS_SECRET_FILE = STORE_DIR / "keys.secret"

# Default cloud model per provider (each is overridable per request/env).
# gemini-2.0-flash is current and broadly available; gemini-1.5-flash is
# retired for newer projects, so it is a poor default.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Shared generation knobs for cloud providers (local Ollama keeps its own).
CLOUD_TEMPERATURE = float(os.getenv("CLOUD_TEMPERATURE", "0.1"))
CLOUD_MAX_TOKENS = int(os.getenv("CLOUD_MAX_TOKENS", "2048"))
# Network timeout (seconds) for a cloud generation / validation call.
CLOUD_TIMEOUT = int(os.getenv("CLOUD_TIMEOUT", "60"))
# On cloud failure, automatically fall back to the local Ollama model.
PROVIDER_FAILOVER_TO_LOCAL = os.getenv("PROVIDER_FAILOVER_TO_LOCAL", "1") == "1"

# ------------------------------------------------------------------ Phase 3 (advanced retrieval / reasoning)
# Every flag below defaults OFF so the existing retrieval + answer path is
# unchanged. Turn them on per-request (API flags) or globally (env vars).
#
# Query rewriting: use the LLM to turn a context-dependent question
# ("and its price?") into a standalone search query before retrieval.
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "0") == "1"
# HyDE: generate a short hypothetical answer and embed THAT for dense search.
HYDE_ENABLED = os.getenv("HYDE_ENABLED", "0") == "1"
# Multi-hop: decompose a complex question into sub-questions, retrieve per
# sub-question, then synthesize one cited answer.
MULTIHOP_ENABLED = os.getenv("MULTIHOP_ENABLED", "0") == "1"
MULTIHOP_MAX_SUBQUESTIONS = int(os.getenv("MULTIHOP_MAX_SUBQUESTIONS", "4"))
# ColBERT / late-interaction rerank: optional post-retrieval reranker applied
# AFTER the existing cross-encoder. Requires an extra model download; if the
# model or deps are unavailable it no-ops (returns hits unchanged).
COLBERT_ENABLED = os.getenv("COLBERT_ENABLED", "0") == "1"
COLBERT_MODEL = os.getenv("COLBERT_MODEL", "colbert-ir/colbertv2.0")
COLBERT_TOP_N = int(os.getenv("COLBERT_TOP_N", "5"))

# ------------------------------------------------------------------ Async ingestion
# When enabled the /api/ingest/async endpoint accepts files and processes them
# on a background worker pool; poll /api/ingest/status/{job_id} for progress.
# The original synchronous /api/ingest is unaffected.
INGEST_ASYNC_WORKERS = int(os.getenv("INGEST_ASYNC_WORKERS", "2"))
