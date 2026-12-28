# AtlasRAG — hybrid search for internal documentation

AtlasRAG is an end-to-end retrieval-augmented generation portfolio project with dense + sparse retrieval, configurable chunking, independent claim-level citation verification, and a reproducible evaluation harness. It ships with fictional Northstar Labs docs, not real company data.

**Two modes**
- **Offline baseline:** deterministic 512-dimensional hashed token vectors, lexical reranking, extractive answers and exact quote verification. No OpenAI key or Chroma service required. This is a functional baseline, not a semantic LLM.
- **Hosted AI:** OpenAI `text-embedding-3-small` embeddings, configurable GPT chat model, LLM-as-judge reranking, claim generation, citation entailment judgment, and completeness scoring. Costs API credits. Enable Chroma for a remote cosine vector index.

## What is implemented

| Layer | Implementation |
|---|---|
| Ingestion | Markdown, TXT, HTML, text-based PDF; raw bytes and normalized sections retained in SQLite |
| Chunking | Fixed character windows with overlap; LangChain recursive (section-aware, local fallback); sentence/topic similarity semantic boundaries |
| Indexing | OpenAI or local vectors; optional Chroma cosine collection; BM25 over same chunk set; near-duplicate threshold configurable |
| Retrieval | Dense, BM25, weighted Reciprocal Rank Fusion; top 20 candidate pool (default 10 per index); optional rerank to top 5 |
| Grounding | Numbered evidence, atomic claims, citation verifier, removal of unsupported claims, structured abstention |
| Confidence | Retrieval 40%, verified claim coverage 35%, completeness 25%; heuristic, not calibrated |
| API | FastAPI /health, /v1/ask, /v1/ingest, /v1/documents, /v1/reindex, /v1/duplicates; OpenAPI |
| UI | Streamlit query & source viewer, comparison mode, uploads, evaluation report |
| Evaluation | 60 hand-authored cases (51 lookup, 4 multi-hop, 3 unanswerable, 2 ambiguous), three strategies × two modes by default, CSV/JSON results |
| Deployment | Docker Compose with API, Chroma and Streamlit; local-only host ports; optional shared bearer token |

## Architecture

```mermaid
flowchart LR
    A[MD TXT HTML PDF] --> B[Parse + normalize]
    B --> C[Raw and normalized SQLite]
    C --> D[Fixed / recursive / semantic]
    D --> E[Embedding + dedup]
    E --> F[Dense vector index]
    E --> G[BM25 sparse index]
    Q[Question] --> F
    Q --> G
    F --> H[Weighted RRF]
    G --> H
    H --> I[Rerank top 20 to 5]
    I --> J[Grounded claim generation]
    J --> K[Independent citation verifier]
    K --> L[Supported answer / abstention]
    L --> M[FastAPI + Streamlit]
```

SQLite is the authoritative snapshot. A rebuild stages the Chroma generation, constructs BM25 from the identical retained chunks, then atomically publishes the new SQLite snapshot. The single API process swaps the retriever under a lock. An embedding-provider change requires reindexing. The original raw files and normalized sections remain in the database for reindexing without uploading again.

## 1. Windows setup (PowerShell)

Install Python 3.12 or 3.11 first. If `py --list` currently only shows 3.10, 3.9 and 3.14, install 3.12. The pinned Chroma package targets established Python versions; do not use 3.14 for this setup.

Extract the ZIP, enter the project directory (adjust the path), then run:

```powershell
cd "$HOME\Downloads\AtlasRAG"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r frontend/requirements.txt
Copy-Item .env.example .env
python -m scripts.seed
python -m unittest discover -s tests -v
```

If PowerShell prevents script activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in this shell only or invoke `.\.venv\Scripts\python.exe` directly. For 3.11, replace `py -3.12` with `py -3.11`.

Start the backend:

```powershell
python -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

Open another PowerShell in the same project and activate the same environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

- Dashboard: http://localhost:8501
- Interactive API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

If you need to seed an already-running API instead of seeding before startup, run `python -m scripts.seed --api http://127.0.0.1:8000`. Do not change the local SQLite database using a second process while the API is active.

## 2. Enable OpenAI (optional)

Edit the local `.env` file — not committed — with:

```dotenv
EMBEDDING_PROVIDER=openai
LLM_PROVIDER=openai
OPENAI_API_KEY=your_actual_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

You may change the model to an accessible GPT-4o model. Use a valid API key from your OpenAI developer project with billing/credits enabled. ChatGPT subscriptions do not include OpenAI API usage. Never paste a key into GitHub, screenshots, logs, or chat.

Restart the API after editing `.env`, then use the Documents > Reindex existing documents action with your chosen strategy. This regenerates embeddings in the correct vector space. Hosted providers receive document chunks and questions; **do not enable hosted mode on confidential or restricted company data without authorization**.

## 3. Docker Compose

Start Docker Desktop, then:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
docker compose exec api python -m scripts.seed --api http://localhost:8000
```

The compose stack uses Chroma for vectors (internal container port 8000) and the API uses host port 8000. The Streamlit frontend is available at localhost:8501. The local Chroma setting in `.env.example` is overridden by Compose. This runs a single API worker. Use `docker compose logs -f api` for troubleshooting; `docker compose down` stops services while preserving named volumes. Do not run `down -v` unless you intend to delete indexed data.

Configure an optional random `API_TOKEN` in `.env` for simple bearer protection. Both the Compose frontend and API receive this setting. This is not a replacement for identity-based document ACLs.

## 4. API usage

Example in PowerShell (without the optional API token):

```powershell
$body = @{
  question = "What does E_UPLOAD_413 mean and what is the gateway upload limit?"
  mode = "hybrid"
  dense_weight = 0.7
  rerank = $true
} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/v1/ask -Method Post -ContentType "application/json" -Body $body
Invoke-RestMethod -Uri http://localhost:8000/v1/documents
```

With token enabled, add `-Headers @{Authorization="Bearer $token"}` where `$token` is your configured token. Ingest with Swagger UI /docs or multipart POST to /v1/ingest; fields: `files` (repeat for multiple files) and optional `strategy` (`fixed`, `recursive`, `semantic`). Existing filenames are replaced on ingest. No file path is trusted as a filesystem destination.

## 5. Evaluation

```powershell
python -m evaluation.run
python -m evaluation.run --strategies recursive semantic --modes hybrid dense sparse
# With both OpenAI providers configured; API charges apply:
python -m evaluation.run --hosted --limit 5
python -m evaluation.run --hosted
```

The harness builds an isolated temporary index and does not modify the live corpus. Output: `evaluation/results/summary.csv`, `summary.json`, per-strategy/mode JSON results. CI runs tests and an offline evaluation on every push/PR.

The bundled `evaluation/baseline/` report was actually run in the build environment (native BM25 and recursive fallbacks because rank_bm25/LangChain were not installed there). Installing the full requirements can change the scores. The evaluation reports mean expected-term correctness in local mode, reference section recall and precision, exact extractive faithfulness proxy, and per-citation accuracy. Abstentions and undefined ratios are not silently counted as perfect citations. Hosted evaluation uses an LLM judge; it is still an approximate judge, not ground truth.

Read [CASE_STUDY.md](CASE_STUDY.md) for the measured results, limitations, and [DEMO.md](DEMO.md) for a 3–4 minute recording outline.

## 6. Repository structure

```
AtlasRAG/
  rag/
    config.py           environment settings
    models.py           typed requests, source/chunk models
    ingestion.py        loaders, chunking, deduplication
    providers.py        local & OpenAI adapters
    retrieval.py        BM25, dense, RRF, rerank
    generation.py       claims, citation verification, confidence
    store.py            synchronized persistent snapshots
    api.py              FastAPI endpoints
  frontend/app.py       Streamlit dashboard
  sample_docs/          fictional corpus in four formats
  evaluation/           golden questions, harness, actual baseline results
  scripts/              seed, PDF reproduction, verification simulation
  tests/                runnable unit/integration tests
  Dockerfile
  compose.yaml
  .github/workflows/ci.yml
```

## 7. GitHub

```powershell
git init
git add .
git commit -m "Build AtlasRAG hybrid retrieval and verified citation pipeline"
git branch -M main
git remote add origin https://github.com/thanyaramesh09/AtlasRAG.git
git push -u origin main
```

Create an empty repository named AtlasRAG on GitHub before running the remote and push commands. `.env`, private corpus/database data and generated evaluation results are ignored; baseline fictional corpus/reports are intentionally tracked.

## Engineering limitations & next steps

This is a production-oriented portfolio prototype, not a security-reviewed production SaaS. It has no multi-tenant document ACLs, SSO, encrypted-at-rest database, distributed worker locking, job queue, full audit trail, request quotas, or automatic document lifecycle deletion. Expose it only in a trusted local environment until those controls are implemented. Exact near-duplicate comparison and full corpus rebuilds are deliberately simple and become expensive at scale. Scanned PDFs require OCR; HTML parsing is intentionally lightweight; semantic chunking uses a configurable-size boundary heuristic rather than a trained segmenter. Confidence and citation judgments require calibration on real-world data. The pipeline's strict claim-level verifier can reject genuinely multi-source claims; the generator is asked to split them into independently verifiable claims. Offline reasoning has no semantic entailment and may select irrelevant but exact quotes.

Verified here: offline core, API integration, PDF extraction, simulated judge rejection, 10 tests, and 60-question evaluation. Docker, actual Chroma, hosted OpenAI requests, installed LangChain/rank_bm25 behavior and Streamlit browser rendering were not executed in this restricted build environment. The Docker and UI source are provided for local verification. The hosted evaluation must be run before claiming genuine LLM faithfulness or a measured hybrid-search advantage.
