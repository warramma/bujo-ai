import json
import random
import re
import sqlite3
from pathlib import Path
from langchain_chroma import Chroma
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from bujo_ai.models import PageExtraction

DB_DIR = Path("data/db")
SQLITE_PATH = DB_DIR / "bujo.db"
CHROMA_PATH = str(DB_DIR / "chroma")


def redact_pii(text: str) -> str:
    """Guardrail: strips phone numbers, emails, and [PRIVATE] blocks before indexing."""
    text = re.sub(r"\[PRIVATE\].*?\[/PRIVATE\]", "[REDACTED PRIVATE NOTE]", text, flags=re.DOTALL)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[REDACTED_EMAIL]", text)
    text = re.sub(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "[REDACTED_PHONE]", text)
    return text


def init_db():
    """Creates SQLite tables and seeds default journals if empty."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS journals (
                journal_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fragments (
                fragment_id TEXT PRIMARY KEY,
                journal_id TEXT NOT NULL,
                page_number INTEGER,
                entry_date TEXT,
                archived_path TEXT,
                entry_type TEXT,
                tags TEXT,
                source_attribution TEXT,
                is_highlight_worthy INTEGER,
                raw_text TEXT,
                FOREIGN KEY (journal_id) REFERENCES journals (journal_id)
            )
        """)
        conn.executemany(
            "INSERT OR IGNORE INTO journals (journal_id, title, description) VALUES (?, ?, ?)",
            [
                ("J01", "Pocket Commonplace Book", "Everyday quotes, reading notes, and epiphanies"),
                ("J02", "Concussion Journal", "Recovery tracking, symptoms, and daily notes"),
                ("J07", "CS490 Capstone Notebook", "Project architecture, bug tracking, and dev logs"),
            ],
        )


def resolve_journal(user_hint: str, preferred_id: str | None = None) -> tuple[str, str]:
    """Matches an existing journal by ID/title, or registers a new one with exact preferred_id."""
    init_db()
    hint_clean = user_hint.strip().lower()
    with sqlite3.connect(SQLITE_PATH) as conn:
        rows = conn.execute("SELECT journal_id, title FROM journals").fetchall()

    # 1. Check if preferred_id or user_hint already exists
    for j_id, title in rows:
        if preferred_id and j_id.lower() == preferred_id.strip().lower():
            return j_id, title
        if hint_clean == j_id.lower() or hint_clean in title.lower():
            return j_id, title

    # 2. Register new journal using exact preferred_id if given, otherwise auto-number
    if preferred_id:
        new_id = preferred_id.strip().upper()
    else:
        existing_nums = [
            int(re.sub(r"\D", "", r[0])) for r in rows if re.search(r"\d+", r[0])
        ]
        next_num = max(existing_nums, default=0) + 1
        new_id = f"J{next_num:02d}"

    title_to_save = user_hint.strip() or f"Journal {new_id}"
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.execute(
            "INSERT INTO journals (journal_id, title, description) VALUES (?, ?, ?)",
            (new_id, title_to_save, "User-registered journal"),
        )
    return new_id, title_to_save

@lru_cache(maxsize=1)
def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def get_vector_store() -> Chroma:
    """Returns the persistent ChromaDB vector store using local HuggingFace embeddings."""
    return Chroma(
        collection_name="journal_fragments",
        embedding_function=_get_embeddings(),
        persist_directory=CHROMA_PATH,
    )

def has_any_fragments() -> bool:
    """Fast check to see if any journal entries have been indexed yet."""
    init_db()
    with sqlite3.connect(SQLITE_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM fragments").fetchone()[0]
    return count > 0

def save_page_extraction(
    journal_id: str,
    archived_path: str,
    extraction: PageExtraction,
) -> int:
    """Applies PII guardrails and saves fragments to both SQLite and ChromaDB."""
    init_db()
    vector_store = get_vector_store()
    stem = Path(archived_path).stem
    docs_to_add = []
    doc_ids = []

    with sqlite3.connect(SQLITE_PATH) as conn:
        for idx, frag in enumerate(extraction.fragments, start=1):
            frag_id = f"{stem}-b{idx}"
            clean_text = redact_pii(frag.raw_text)
            tags_json = json.dumps(frag.keywords_and_tags)

            conn.execute(
                """
                INSERT OR REPLACE INTO fragments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frag_id,
                    journal_id,
                    extraction.detected_page_number,
                    extraction.detected_date,
                    archived_path,
                    frag.entry_type,
                    tags_json,
                    frag.source_attribution,
                    int(frag.is_highlight_worthy),
                    clean_text,
                ),
            )

            docs_to_add.append(
                Document(
                    page_content=clean_text,
                    metadata={
                        "fragment_id": frag_id,
                        "journal_id": journal_id,
                        "page_number": extraction.detected_page_number or -1,
                        "entry_date": extraction.detected_date or "undated",
                        "entry_type": frag.entry_type,
                        "tags": ", ".join(frag.keywords_and_tags),
                    },
                )
            )
            doc_ids.append(frag_id)

    if docs_to_add:
        vector_store.add_documents(documents=docs_to_add, ids=doc_ids)

    return len(docs_to_add)


def search_by_tag(tag_query: str) -> list[dict]:
    """Tool helper: finds fragments matching a keyword/tag in SQLite."""
    init_db()
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM fragments WHERE LOWER(tags) LIKE ?",
            (f"%{tag_query.lower().strip()}%",),
        ).fetchall()
    return [dict(r) for r in rows]


def get_random_epiphany(topic_filter: str | None = None) -> dict | None:
    """Tool helper: returns a random quote/epiphany (or random highlight-worthy entry)."""
    init_db()
    with sqlite3.connect(SQLITE_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if topic_filter:
            rows = conn.execute(
                "SELECT * FROM fragments WHERE is_highlight_worthy = 1 AND LOWER(tags) LIKE ?",
                (f"%{topic_filter.lower().strip()}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM fragments WHERE is_highlight_worthy = 1"
            ).fetchall()
        if not rows:
            rows = conn.execute("SELECT * FROM fragments").fetchall()

    return dict(random.choice(rows)) if rows else None