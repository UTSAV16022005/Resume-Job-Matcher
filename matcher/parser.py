"""In-memory resume parsing for PDF, DOCX, and plain-text files."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pdfplumber
from docx import Document

MAX_RESUME_BYTES = 5 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
_BULLET_PREFIX = re.compile(r"^\s*(?:[\u2022\u25cf\u25aa\u25e6\u2023\u2043\u2013\u2014*+\-]+|\d+[.)])\s*")
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d+(?:\s+of\s+\d+)?$", re.IGNORECASE)


class ResumeParseError(ValueError):
    """An expected, user-correctable problem parsing a resume."""


def _clean_line(line: str) -> str:
    line = _BULLET_PREFIX.sub("", line)
    line = re.sub(r"[\t\u00a0 ]+", " ", line)
    return line.strip(" \t|")


def split_resume_lines(text: str) -> list[str]:
    """Clean physical lines and join likely wrapped continuation lines."""
    result: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        candidate = current.strip()
        if len(candidate) >= 3 and not _PAGE_NUMBER.fullmatch(candidate):
            result.append(candidate)
        current = ""

    for raw in text.splitlines():
        if not raw.strip():
            flush()
            continue
        is_bullet = bool(_BULLET_PREFIX.match(raw))
        cleaned = _clean_line(raw)
        if not cleaned:
            flush()
            continue
        upper_heading = cleaned.isupper() and len(cleaned.split()) <= 5
        if is_bullet or upper_heading:
            flush()
            if not upper_heading:
                current = cleaned
            continue
        if not current:
            current = cleaned
            continue
        continuation = cleaned[0].islower() or current.endswith(("-", ",", ";", ":"))
        if continuation and not current.endswith((".", "!", "?")):
            current = f"{current.rstrip('-')} {cleaned}"
        else:
            flush()
            current = cleaned
    flush()
    return result


def parse_resume(file_bytes: bytes, filename: str, max_bytes: int = MAX_RESUME_BYTES) -> list[str]:
    """Parse an uploaded resume from bytes without writing it to disk."""
    if not file_bytes:
        raise ResumeParseError("The uploaded resume is empty.")
    if len(file_bytes) > max_bytes:
        raise ResumeParseError("The resume is over the 5 MB limit. Please upload a smaller file.")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ResumeParseError("Unsupported file type. Please upload a PDF, DOCX, or TXT resume.")

    try:
        if extension == ".pdf":
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            if not text.strip():
                raise ResumeParseError(
                    "This PDF has no selectable text. It may be scanned or image-only; "
                    "please upload a text-based PDF or DOCX/TXT file."
                )
        elif extension == ".docx":
            document = Document(io.BytesIO(file_bytes))
            parts = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                parts.extend(" ".join(cell.text for cell in row.cells) for row in table.rows)
            text = "\n".join(parts)
        else:
            try:
                text = file_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = file_bytes.decode("cp1252")
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError(
            f"Could not read this {extension[1:].upper()} file. Check that it is not damaged and try again."
        ) from exc

    lines = split_resume_lines(text)
    if not lines:
        if extension == ".pdf":
            raise ResumeParseError(
                "No readable text was found in this PDF. It may be scanned or image-only; "
                "please upload a text-based PDF or DOCX/TXT file."
            )
        raise ResumeParseError("No readable resume text was found in this file.")
    return lines
