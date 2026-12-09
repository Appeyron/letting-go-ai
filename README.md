# Letting Go AI

An AI-guided self-reflection app built with **Python, FastAPI and LLMs**. Users answer guided questions about one of twelve life areas. The app classifies the emotional state behind the answers with an LLM, places it on a conceptual "map of consciousness" and returns personalised, practical suggestions grounded in a **Retrieval-Augmented Generation (RAG)** knowledge base.

Built as the capstone project of the AI/GenAI Engineering program at Masterschool (MSIT), 2026.

> **Disclaimer:** The framework is inspired by David R. Hawkins' *Letting Go: The Path of Surrender*. It is a conceptual model, not a scientifically validated psychological assessment, and the app is not a substitute for professional help.

## Features

- **Guided anamnesis** – 8 questions per life area across 12 life areas, with example answers
- **LLM-based assessment** – structured JSON output, validated before it is stored
- **Multi-model support** – OpenAI (GPT-4o mini, GPT-4.1 mini, GPT-5 mini), Anthropic Claude and Google Gemini, switchable per request
- **Model benchmarking** – token usage, latency and estimated API cost per run
- **RAG pipeline** – custom chunking, OpenAI embeddings, ChromaDB vector store, incremental ingestion via content hashes, emotion- and life-area-aware retrieval
- **REST API** with auto-generated OpenAPI docs, plus a server-rendered HTML interface

## Architecture

```
Browser / API client
        │
        ▼
FastAPI (backend/main.py)
  ├── routers/      anamnesis · conversations · assessments · life_areas · consciousness
  ├── services/     ai_assessment · rag · chroma_db · embeddings · chunking · recommendations
  ├── schemas/      Pydantic models
  └── database/     SQLite (data/letting_go.db)
        │
        ├── LLM APIs (OpenAI / Anthropic / Gemini)
        └── ChromaDB (local vector store, backend/data/chroma_db)
```

## Tech stack

Python 3.10+ · FastAPI · Pydantic · SQLite · ChromaDB · OpenAI API · Anthropic API · Google Gen AI SDK · python-dotenv

## Getting started

```bash
git clone https://github.com/Appeyron/letting-go-ai.git
cd letting-go-ai

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then add your API key(s)
```

### Knowledge base

The RAG knowledge base is **not included** in this repository, because the source texts are protected by copyright. To use retrieval, create `backend/data/knowledge_base.json` – a list of chunks with at least `id`, `title` and `content` (see the docstring in `backend/services/chroma_db.py` for optional fields) – and index it:

```bash
python -m scripts.ingest_knowledge_base
```

Without a knowledge base, retrieval returns no chunks and recommendations are generated from the assessment alone.

### Run

```bash
uvicorn backend.main:app --reload
```

- HTML interface: http://127.0.0.1:8000/api/anamnesis/
- API docs (Swagger): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/life-areas/` | List life areas |
| GET | `/api/consciousness-levels/` | Levels of the consciousness map |
| POST | `/api/conversations/{id}/answers` | Store answers for a conversation |
| GET | `/api/assessments/{id}` | Get an assessment |
| GET | `/api/assessments/{id}/recommendations` | Get recommendations |
| POST | `/api/anamnesis/assess` | Run the LLM assessment |

## Security & privacy

The app processes personal, emotionally sensitive answers, so it was designed with data protection in mind:

- API keys are read from `.env` only and never committed (`.env` is git-ignored)
- Data is stored locally in SQLite; no answers are sent anywhere except to the selected LLM provider
- LLM output is validated against a fixed JSON structure before it is stored or shown
- The repository contains no user data; the database ships with reference data only

Possible next steps toward production: authentication, encryption at rest, data retention and deletion rules, a data processing agreement with the LLM provider and an EU AI Act risk assessment.

## Project status

MVP, created for the Masterschool capstone presentation (2026).

## Author

**Jens George** – Junior AI Engineer with a background in information security and risk management (ISO 27001, BSI IT-Grundschutz).
[LinkedIn](https://www.linkedin.com/in/jensgeorge)
