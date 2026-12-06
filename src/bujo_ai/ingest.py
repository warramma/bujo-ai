import base64
import io
import os
import re
from pathlib import Path
from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from bujo_ai.models import PageExtraction
from bujo_ai.database import resolve_journal
from bujo_ai.database import save_page_extraction

load_dotenv()

THAURA_API_KEY = os.getenv("THAURA_API_KEY")
THAURA_BASE_URL = os.getenv("THAURA_BASE_URL", "https://backend.thaura.ai/v1")
THAURA_MODEL = os.getenv("THAURA_MODEL", "thaura")


def resize_and_encode_image(image_path: str, max_width: int = 1500) -> tuple[str, Image.Image]:
    """Resizes huge phone photos once and returns both base64 string and PIL Image."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            ratio = max_width / img.width
            img = img.resize((max_width, int(img.height * ratio)))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return b64_str, img.copy()


def build_archive_filename(
    journal_id: str,
    page_num: int | None,
    date_str: str | None,
    target_dir: Path,
) -> str:
    """Generates standardized filename: Page # > Date > Auto-increment fallback."""
    if page_num is not None:
        base = f"{journal_id}-p{page_num:03d}"
    elif date_str:
        clean_date = re.sub(r"[^0-9\-]", "", date_str)
        base = f"{journal_id}-{clean_date}"
    else:
        existing = list(target_dir.glob(f"{journal_id}-undated-*.jpg"))
        base = f"{journal_id}-undated-{len(existing) + 1:03d}"

    candidate = f"{base}.jpg"
    counter = 2
    while (target_dir / candidate).exists():
        candidate = f"{base}_{counter}.jpg"
        counter += 1
    return candidate


def process_journal_upload(raw_image_path: str, journal_id: str, journal_title: str) -> dict:
    """Transcribes image via Thaura AI, extracts structured fragments, and archives renamed copy."""
    if not Path(raw_image_path).exists():
        raise FileNotFoundError(f"Image not found at: {raw_image_path}")

    llm = ChatOpenAI(
        model=THAURA_MODEL,
        api_key=THAURA_API_KEY,
        base_url=THAURA_BASE_URL,
        streaming=True,   # Prevents 504 timeouts while Thaura thinks on dense handwriting
        max_tokens=8192,  # Lowers balance hold & keeps thinking budget separate from output
    )
    structured_llm = llm.with_structured_output(PageExtraction, method="json_schema")

    b64_img, resized_img = resize_and_encode_image(raw_image_path)
    prompt = (
        f"You are indexing a handwritten page from '{journal_title}' ({journal_id}). "
        "Transcribe all handwritten text accurately, including margin notes and bullet signifiers. "
        "Look closely at corners/headers for a page number or date. "
        "Segment distinct thoughts, quotes, lists, or topic shifts into separate fragments."
    )

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
        ]
    )

    extraction: PageExtraction = structured_llm.invoke([message])

    # Save renamed & resized image to data/journals/{journal_id}/
    resolved_id, resolved_title = resolve_journal(journal_title, preferred_id=journal_id)

    target_dir = Path("data/journals") / resolved_id
    target_dir.mkdir(parents=True, exist_ok=True)
    new_filename = build_archive_filename(
        resolved_id, extraction.detected_page_number, extraction.detected_date, target_dir
    )
    saved_path = target_dir / new_filename
    resized_img.save(saved_path, format="JPEG", quality=85)

    # Pass str(saved_path) so SQLite binds a string cleanly
    num_saved = save_page_extraction(resolved_id, str(saved_path), extraction)
    return {
        "saved_path": str(saved_path),
        "fragments_saved": num_saved,
        "extraction": extraction.model_dump(),
    }


if __name__ == "__main__":
    result = process_journal_upload(
        raw_image_path="data/sample_data/IMG_0534.HEIC",
        journal_id="J08",
        journal_title="Personal Journal 8",
    )
    print("Archived to:", result["saved_path"])
    print(result["extraction"])
    result = process_journal_upload(
        raw_image_path="data/sample_data/IMG_0536.jpg",
        journal_id="J08",
        journal_title="Personal Journal 8",
    )
    print("Archived to:", result["saved_path"])
    print(result["extraction"])
    result = process_journal_upload(
        raw_image_path="data/sample_data/test_page.jpg",
        journal_id="J08",
        journal_title="Personal Journal 8",
    )
    print("Archived to:", result["saved_path"])
    print(result["extraction"])