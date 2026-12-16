# docpipe

[![CI](https://github.com/cristinamunteanu/docpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/cristinamunteanu/docpipe/actions/workflows/ci.yml)

LLM-powered ETL pipeline for unstructured financial documents.

Ingests PDFs and HTML pages containing financial statements or invoices, extracts structured data using an LLM, validates the results against business rules, and persists clean records to PostgreSQL. Low-confidence or rule-violating extractions are held in a quarantine queue for human review.

## Pipeline

```
Document (PDF / HTML)
    │
    ▼
Ingestion        SHA-256 deduplication · MIME detection
    │
    ▼
Extraction       pdfplumber (PDF) · BeautifulSoup (HTML)
    │
    ▼
Transformation   LLM call → Pydantic schema enforcement
    │
    ▼
Validation       Business-rule checks · confidence scoring
    │
    ├─ passed ──▶  financial_records  (PostgreSQL)
    └─ failed ──▶  quarantine         (human review)
```

## Supported schemas

| Schema | Key fields extracted |
|---|---|
| `income_statement` | revenue, COGS, gross profit, operating income, net income, EPS |
| `balance_sheet` | current/non-current assets, liabilities, equity, restricted cash, AOCI |
| `invoice` | vendor, line items, subtotal, tax, discount, total, payment status |

Supported formats: **PDF** and **HTML**. DOCX and XLSX are recognised but not yet implemented.

## Tech stack

| Concern | Library |
|---|---|
| LLM extraction | OpenAI (`gpt-4o-mini` default) |
| PDF text | `pdfplumber` |
| HTML text | `beautifulsoup4` + `lxml` |
| Schema enforcement | `pydantic` v2 |
| Database | PostgreSQL via SQLAlchemy Core + `psycopg2` |
| Migrations | `alembic` |
| Task queue | `celery` + Redis |
| REST API | `fastapi` + `uvicorn` |
| Review UI | FastAPI + Jinja2 templates |
| Config | `pydantic-settings` (env vars / `.env`) |

## Quick start (Docker, one command)

Requires Docker and an OpenAI API key.

```bash
git clone https://github.com/cristinamunteanu/docpipe.git
cd docpipe
cp .env.example .env          # then set OPENAI_API_KEY in .env
docker compose up --build
```

This starts PostgreSQL, Redis, runs the database migrations, then starts the API and the Celery worker.

- Review UI: http://localhost:8000/review
- API docs: http://localhost:8000/docs

Process one of the bundled sample documents:

```bash
curl -F file=@tests/fixtures/invoice_acorn.html -F schema_name=invoice \
  http://localhost:8000/api/runs/upload
# → {"task_id": "...", "task_status": "pending", "filename": "invoice_acorn.html", ...}

curl http://localhost:8000/api/runs/{task_id}
```

## Local development (without Docker for the app)

### Prerequisites

- Python 3.11+
- Docker (for PostgreSQL and Redis)
- An OpenAI API key

### Installation

```bash
git clone https://github.com/cristinamunteanu/docpipe.git
cd docpipe

python -m venv .venv
source .venv/bin/activate

pip install -e ".[openai,dev]"
```

### Configuration

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

Key settings in `.env`:

```
LLM__PROVIDER=openai
LLM__MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
DB__URL=postgresql+psycopg2://docpipe:docpipe@localhost:5432/docpipe
PIPELINE__CONFIDENCE_THRESHOLD=0.75
```

### Running locally

**Start infrastructure only:**
```bash
docker compose up -d postgres redis
```

**Apply database migrations:**
```bash
alembic upgrade head
```

**Start the API server:**
```bash
uvicorn docpipe.api:app --reload
```

**Start the Celery worker** (separate terminal):
```bash
celery -A docpipe.worker worker --loglevel=info
```

Review UI: http://localhost:8000/review  
API docs: http://localhost:8000/docs

## CLI

Process a single document directly (no Celery required):

```bash
docpipe run report.pdf --schema income_statement
docpipe run balance_sheet.html --schema balance_sheet
docpipe run invoice.pdf --schema invoice
```

Example output:

```
Status:     STORED
Hash:       43c0930c54130464...
Schema:     balance_sheet v1.0
Confidence: 0.92
```

Possible statuses: `STORED` · `QUARANTINED` · `DUPLICATE` · `FAILED`

## API

**Upload a document** (PDF or HTML, up to `PIPELINE__MAX_UPLOAD_MB`, default 20 MB):
```bash
curl -F file=@report.pdf -F schema_name=income_statement \
  http://localhost:8000/api/runs/upload
# → {"task_id": "...", "task_status": "pending", "filename": "report.pdf", "size_bytes": 48213}
```

**Submit a document by path** (the path must be readable by the worker; in Docker the
sample files are mounted at `/app/samples`):
```bash
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"source": "/app/samples/income_statement.pdf", "schema_name": "income_statement"}'
# → {"task_id": "...", "task_status": "pending"}
```

**Poll for result:**
```bash
curl http://localhost:8000/api/runs/{task_id}
```

**List stored records:**
```bash
curl "http://localhost:8000/api/records?schema_name=income_statement"
```

## Tests

```bash
# Unit tests — no external services needed
pytest tests/unit/

# Integration tests — requires Docker running + OPENAI_API_KEY, costs ~$0.01/run
pytest -m integration
```

## Project structure

```
src/docpipe/
├── ingestion/       File reading, MIME detection, SHA-256 hashing
├── routing/         MIME → extraction backend + schema selection
├── extraction/      pdfplumber, pypdf, BeautifulSoup backends
├── transformation/  Prompt building, LLM call, Pydantic enforcement
├── validation/      Business rules, confidence scoring
├── storage/         PostgreSQL upsert, quarantine routing
├── schemas/         Pydantic models: IncomeStatement, BalanceSheet, Invoice
├── registry/        Versioned prompt templates
├── llm/             Provider adapters (OpenAI; Anthropic/Gemini/Ollama planned)
├── api/             FastAPI REST endpoints
├── ui/              Jinja2 review interface
├── tasks/           Celery task definitions
├── pipeline/        Orchestrator — chains all stages end to end
├── config.py        pydantic-settings configuration
└── models.py        Shared data contracts (DocumentRecord, TransformResult, …)
```

## Human-in-the-loop review

Records that fail business-rule checks or score below the confidence threshold are quarantined. Open `http://localhost:8000/review` to inspect the raw LLM response and violations, then:

- **Approve** — promotes the record to `financial_records` (flagged `human_approved = true`)
- **Discard** — permanently deletes the quarantine entry

Approved records are marked in the database so downstream consumers can distinguish machine-validated records from human overrides.
