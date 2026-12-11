from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

MAX_CHARS = 20_000


class ExtractError(ValueError):
    """Raised with a user-safe message."""


def _read_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception:
        raise ExtractError("Could not read this PDF (corrupted or password-protected).")
    return "\n".join(pages)


def _read_docx(data: bytes) -> str:
    try:
        doc = Document(BytesIO(data))
    except Exception:
        raise ExtractError("Could not read this DOCX file.")
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text.strip())
    return "\n".join(parts)


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text = _read_pdf(data)
    elif ext == ".docx":
        text = _read_docx(data)
    elif ext == ".txt":
        text = data.decode("utf-8", errors="replace")
    else:
        raise ExtractError("Unsupported file type.")
    text = text.strip()
    if len(text) < 50:
        raise ExtractError("No readable text found (scanned image PDF?).")
    return text[:MAX_CHARS]
