# docpipe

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

## Prerequisites

- Python 3.11+
- Docker (for PostgreSQL and Redis)
- An OpenAI API key

## Installation

```bash
git clone https://github.com/cristinamunteanu/docpipe.git
cd docpipe

python -m venv .venv
source .venv/bin/activate

pip install -e ".[openai,dev]"
```

## Configuration

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

Key settings in `.env`:

```
LLM__PROVIDER=openai
LLM__MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
DB__URL=postgresql://docpipe:docpipe@localhost:5432/docpipe
PIPELINE__CONFIDENCE_THRESHOLD=0.75
```

## Running locally

**Start infrastructure:**
```bash
docker compose up -d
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

**Submit a document:**
```bash
curl -X POST http://localhost:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"source": "report.pdf", "schema_name": "income_statement", "schema_version": "1.0"}'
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
