"""Turn uploaded files (PDF, TXT, Markdown) into page-level text."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Union

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


class LoaderError(Exception):
    """The file could not be read."""


@dataclass
class Page:
    text: str
    page: int  # 1-based page number (1 for plain-text files)


def load_bytes(data: bytes, filename: str) -> List[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise LoaderError(f"Unsupported file type '{ext}'. Use PDF, TXT or MD.")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            pages = [Page(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
        except Exception as exc:  # pypdf raises many different error types
            raise LoaderError(f"Could not read PDF '{filename}': {exc.__class__.__name__}")
    else:
        pages = [Page(data.decode("utf-8", errors="ignore"), 1)]
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise LoaderError(f"No readable text in '{filename}' (scanned PDFs need OCR first).")
    return pages


def load_path(path: Union[str, Path]) -> List[Page]:
    path = Path(path)
    return load_bytes(path.read_bytes(), path.name)
