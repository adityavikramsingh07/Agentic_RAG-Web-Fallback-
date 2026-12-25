"""Reads PDF, text and Markdown files and cuts them into passages."""

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

FILE_TYPES = ("pdf", "txt", "md")


class DocumentError(ValueError):
    """The file cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Passage:
    """A piece of text and where it comes from."""

    text: str
    title: str
    place: str  # "page 3" for a document, or the address of a web page
    origin: str  # "document" or "web"


def read_pages(name: str, data: bytes) -> list[str]:
    kind = Path(name).suffix.lower().lstrip(".")
    if kind not in FILE_TYPES:
        raise DocumentError(f"{name}: only {', '.join(FILE_TYPES)} files can be read.")
    if kind == "pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError(f"{name}: this PDF is locked with a password.")
            pages = [page.extract_text() or "" for page in reader.pages]
        except PyPdfError as error:
            raise DocumentError(f"{name}: this is not a readable PDF.") from error
    else:
        pages = [data.decode("utf-8-sig", errors="replace")]
    if not any(page.strip() for page in pages):
        raise DocumentError(f"{name}: no text found. A scanned document must go through OCR first.")
    return pages


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Cuts text into pieces of about `size` characters.

    Pieces end at a paragraph, line or sentence where possible. Each one repeats the end of
    the piece before it, so a sentence on the border is never lost.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    text = text.replace("\r\n", "\n").strip()
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for border in ("\n\n", "\n", ". ", " "):
                found = text.rfind(border, start + size // 2, end)
                if found != -1:
                    end = found + len(border)
                    break
        if piece := text[start:end].strip():
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)  # begin at a whole word
        start = space + 1 if space != -1 else next_start
    return pieces


def load_document(name: str, data: bytes) -> list[Passage]:
    kind = Path(name).suffix.lower()
    passages = []
    for number, page in enumerate(read_pages(name, data), start=1):
        # In Markdown each heading starts a new topic, so it also starts a new passage.
        sections = re.split(r"\n(?=#{1,6} )", page) if kind == ".md" else [page]
        place = f"page {number}" if kind == ".pdf" else "text"
        for section in sections:
            passages += [Passage(piece, name, place, "document") for piece in split_text(section)]
    return passages
