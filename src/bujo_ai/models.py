from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class PageFragment(BaseModel):
    entry_type: Literal[
        "quote", "epiphany", "book_note", "project_idea", "task_list", "reflection"
    ] = Field(description="Category of this specific block on the page.")
    raw_text: str = Field(description="Clean transcription of this block.")
    keywords_and_tags: List[str] = Field(
        description="3 to 6 lowercase, hyphenated tags (e.g., 'crochet', 'concussion-recovery')."
    )
    source_attribution: Optional[str] = Field(
        default=None, description="Book title or author if this is a quote/book note."
    )
    is_highlight_worthy: bool = Field(
        description="True if this is a memorable quote, insight, or creative epiphany."
    )

class PageExtraction(BaseModel):
    detected_page_number: Optional[int] = Field(
        default=None, description="Page number written or printed on the page, if visible."
    )
    detected_date: Optional[str] = Field(
        default=None, description="Date written on the page in YYYY-MM-DD format, if present."
    )
    ocr_confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in handwriting legibility."
    )
    fragments: List[PageFragment] = Field(
        description="Distinct topical blocks or entries found on this page."
    )