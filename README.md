# Multimodal Offline RAG System

An **offline** Retrieval-Augmented Generation system that ingests, indexes, and
queries **documents, images, and audio** in one shared semantic space — with a
chat UI, cross-modal search, and clickable citations back to the source.

Built for SIH Problem Statement **25231**. Everything runs locally: no cloud,
no API keys.

## Stack

- **LLM (offline):** Ollama + Qwen2.5-7B-Instruct
- **Text embeddings:** BGE-small (sentence-transformers)
- **Cross-modal embeddings:** CLIP ViT-B/32 (images ↔ text)
- **Image:** Tesseract OCR + BLIP captioning
- **Audio:** faster-whisper (speech-to-text with timecodes)
- **Documents:** PyMuPDF (PDF) + python-docx
- **Vector DB:** ChromaDB (embedded, no server)
- **Backend:** FastAPI
- **Frontend:** React + TypeScript + Tailwind (Vite)

## Quick start

Full step-by-step (with every install) is in **[SETUP_GUIDE.md](SETUP_GUIDE.md)**.
Short version:

```powershell
# 1. Local LLM
ollama pull qwen2.5:7b-instruct

# 2. Backend
cd backend
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev        # open http://localhost:5173
```

Also requires **Tesseract OCR** installed (see the guide).

## Folder layout

```
Minor Project/
├── README.md                 ← you are here
├── SETUP_GUIDE.md            ← full install + usage + troubleshooting
│
├── backend/
│   ├── config.py             ← ALL settings (models, paths, chunking, LLM)
│   ├── main.py               ← FastAPI app + all routes
│   ├── requirements.txt
│   ├── ingestion/
│   │   ├── pdf_docx_parser.py    ← PDF/DOCX → text chunks (+ page numbers)
│   │   ├── image_pipeline.py     ← OCR + BLIP caption + CLIP embed
│   │   ├── audio_pipeline.py     ← faster-whisper → transcript + timecodes
│   │   ├── chunker.py            ← overlapping word-window chunking
│   │   └── ingest.py             ← orchestrator + CLI (test without UI)
│   ├── retrieval/
│   │   ├── embeddings.py         ← BGE text + CLIP encoders (lazy singletons)
│   │   ├── vector_store.py       ← ChromaDB wrapper (2 collections)
│   │   └── search.py             ← multimodal fusion + image/audio query
│   ├── generation/
│   │   ├── llm_client.py         ← talks to Ollama
│   │   ├── prompt_templates.py   ← citation-enforcing prompts
│   │   └── answer.py             ← RAG chain → answer + citations
│   ├── data/                 ← (auto) original uploaded files
│   └── storage/chroma/       ← (auto) vector index persistence
│
└── frontend/
    ├── vite.config.ts        ← proxies /api → localhost:8000
    └── src/
        ├── api.ts            ← typed backend client
        ├── types.ts          ← shared types (mirror the API)
        ├── App.tsx           ← state + orchestration
        └── components/       ← Header, ChatPanel, Composer, SourcesPanel,
                                 LibraryPanel, LlmBanner, Toast, AnswerText
```

## Features

- **Chat sessions** (ChatGPT-style): New chat + saved history; each chat has its
  **own isolated library** and remembers its files + conversation context.
- **Scoped search**: restrict a query to specific files and/or a modality
  (All / Documents / Images / Audio) — "search only this image" really means it.
- Natural-language chat over your files, with grounded answers
- **Text → image** search (e.g. "email screenshot")
- **Image → everything** (upload a screenshot, find related docs/audio)
- **Audio → everything** (attach a clip, transcribe, retrieve)
- **Voice queries** (speak your question via the mic)
- **Multilingual**: Whisper transcribes 90+ languages; multilingual text
  embeddings; optional Hindi/other OCR (`OCR_LANG=eng+hin`)
- Numbered **citations** you can expand to open the exact page, transcript
  segment (with timecode), or image (with metadata) — now de-duplicated
- **Light / dark theme** toggle, **mobile-responsive** UI
- **Deployable**: Docker one-command or native scripts; share on your LAN
- Fully offline; faster via model warmup + LLM keep-alive; graceful LLM fallback

See **[WHATS_NEW.md](WHATS_NEW.md)** for how each of these maps to the code, and
**[DEPLOYMENT.md](DEPLOYMENT.md)** for sharing/deploying.

## Testing the backend alone

```powershell
cd backend
python -m ingestion.ingest "C:\path\to\file_or_folder"
# then explore http://localhost:8000/docs
```
