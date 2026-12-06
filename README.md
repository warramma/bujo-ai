# bujo-ai
Building an AI tool to index my handwritten bujos

**Course:** CS 466/566 — Natural Language Processing and Large Language Models  

## Overview

I keep a lot of journals and do my best to manage tables of contents and indexes. **BuJoAI** is an agentic AI application designed to bridge analog bullet journaling and digital knowledge retrieval. It combines multimodal Vision OCR, structured Pydantic extraction, PII guardrails, hybrid keyword + semantic RAG retrieval, and a LangGraph tool-calling agent into an interactive Streamlit web application.

***currently only available locally***

---

## Key Features & Architecture

1. **Multimodal Vision OCR & Structured Extraction (`src/bujo_ai/ingest.py`, `src/bujo_ai/models.py`):**
   * Accepts `.jpg`, `.png`, and iPhone `.heic` photos of handwritten journal pages.
   * Uses **Thaura AI** (`thaura` via OpenAI-compatible SDK) with strict Pydantic `json_schema` structured outputs (`PageExtraction` & `PageFragment`) to detect page numbers, dates, OCR confidence, and distinct topical fragments.
2. **Privacy-First Guardrails (`src/bujo_ai/database.py`):**
   * Automatically redacts `[PRIVATE]...[/PRIVATE]` blocks, email addresses, and phone numbers before persisting text to SQLite or vector embeddings.
   * Uses European-hosted **Thaura AI** (zero training on user data) paired with local **HuggingFace** embeddings (`sentence-transformers/all-MiniLM-L6-v2`) so personal journal vectors never leave your machine.
3. **Hybrid Storage & RAG Retrieval (`src/bujo_ai/database.py`):**
   * **SQLite (`data/db/bujo.db`):** Stores normalized journal metadata, exact tag arrays, source attributions, and highlight flags.
   * **ChromaDB (`data/db/chroma`):** Stores dense semantic embeddings for conceptual similarity search.
4. **LangGraph Agentic Workflow (`src/bujo_ai/graph.py`):**
   * Implements a stateful `StateGraph` (`START -> agent <-> tools -> END`) with conditional tool routing (`tools_condition`) across four custom tools:
     * `search_by_tag_tool`: Exact keyword/tag lookups in SQLite.
     * `semantic_journal_search_tool`: Vector similarity search (RAG) in ChromaDB.
     * `random_epiphany_tool`: Surfaces serendipitous quotes and highlight-worthy insights.
     * `ingest_journal_image_tool`: Transcribes, archives, and indexes new journal page images on demand.
5. **Interactive Streamlit Interface (`src/main.py`):**
   * Four-tab UI for conversational journal Q&A, drag-and-drop page digitization, random epiphany discovery, and live LangGraph Mermaid architecture & execution trace inspection.

---

## Project Structure

```text
bujo-ai/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── src/
│   └── bujo_ai/
│       ├── __init__.py
|       |── main.py              # Streamlit web application entrypoint
│       ├── models.py            # Pydantic schemas for structured OCR output
│       ├── database.py          # SQLite, ChromaDB, HuggingFace embeddings & PII guardrails
│       ├── ingest.py            # Image resizing, HEIC handling, and Thaura Vision ingestion
│       └── graph.py             # LangGraph StateGraph, tools, and CLI test runner
└── data/
    ├── sample_data/             # Sample journal page images for testing/demo
    ├── journals/                # Auto-archived, standardized journal page scans (gitignored)
    └── db/                      # Local SQLite & ChromaDB persistence (gitignored)
```

---

## Local Development Setup (with `uv`)

### Prerequisites
* **Python 3.12+**
* **[`uv`](https://docs.astral.sh/uv/)** package manager installed
* An API key from **Thaura AI** (default) or any OpenAI-compatible vision/tool-calling provider (such as **OpenAI** or **OpenRouter**)

### 1. Clone & Install Dependencies

Using `uv` (recommended):
```bash
uv sync
```

*(Alternatively, if using standard `pip` and `venv`:)*
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your Thaura API key:
```bash
cp .env.example .env
```
#### Option A: Default Setup (Thaura AI)
Create an API key in your Thaura account menu under **API** and configure `.env`:
```env
THAURA_API_KEY=your_thaura_api_key_here
THAURA_BASE_URL=https://backend.thaura.ai/v1
THAURA_MODEL=thaura
```

#### Option B: Using an OpenAI API Key (or Other OpenAI-Compatible Providers)
Because BuJoAI is built on LangChain's `ChatOpenAI` client, standard OpenAI keys (and other OpenAI-compatible endpoints supporting vision + structured outputs + tool calling) work **without any code changes**. Simply update the three values in `.env`:
```env
THAURA_API_KEY=sk-proj-your-openai-api-key-here
THAURA_BASE_URL=https://api.openai.com/v1
THAURA_MODEL=gpt-4o-mini
```
*(Note: Embeddings run locally via HuggingFace `all-MiniLM-L6-v2`, so no separate embeddings API key is required.)*

### 3. Run the Streamlit Application

From the project root directory, launch the app using `uv`:
```bash
uv run streamlit run src/main.py
```

*(Note: If your `bujo_ai` package is inside `src/`, ensure `PYTHONPATH=src` is set if running outside an editable `uv` install: `PYTHONPATH=src uv run streamlit run src/main.py`.)*

---

## Testing & Verification

### 1. Run the CLI Agent Test Suite
Execute the standalone LangGraph test runner (includes representative queries and missing-file edge-case handling):
```bash
uv run python -m bujo_ai.graph
```

### 2. Test Batch Image Ingestion
To index sample handwritten journal images directly via CLI:
```bash
uv run python -m bujo_ai.ingest
```

### 3. Resetting Local Databases
To wipe all indexed fragments and start fresh before a demo, delete `data/db/` (and optionally `data/journals/`). Both SQLite and ChromaDB will automatically re-initialize and seed default journals on the next run.

---

## Acknowledgments & Academic Integrity Note

* **LLM & Vision Provider:** [Thaura AI](https://thaura.ai) (`thaura` chat/vision model via OpenAI-compatible API).
* **Frameworks & Libraries:** LangChain, LangGraph, ChromaDB, HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`), Pydantic, Pillow / `pillow-heif`, and Streamlit.
* **AI Assistance Disclosure:** AI coding assistants (Gemini) were used during development to assist with migrating the LLM client from Google Gemini to Thaura AI, refining Streamlit UI components, and structuring documentation. All architecture design, prompt engineering, database schemas, and testing were developed and verified by the author.