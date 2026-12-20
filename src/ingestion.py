"""Multi-format policy document ingestion, OCR hook, and section-based chunking."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def _run_ocr_on_image_bytes(image_bytes: bytes) -> str:
    """OCR helper for scanned pages; uses pytesseract when installed."""
    try:
        from io import BytesIO
        import pytesseract
        from PIL import Image

        image = Image.open(BytesIO(image_bytes))
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def load_text_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF, DOCX, XLSX, MD, or TXT."""
    suffix = file_path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return [(1, file_path.read_text(encoding="utf-8"))]

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text and getattr(page, "images", None):
                ocr_parts = [_run_ocr_on_image_bytes(img.data) for img in page.images]
                text = "\n".join(part for part in ocr_parts if part)
            if text:
                pages.append((idx, text))
        return pages

    if suffix == ".docx":
        import docx

        document = docx.Document(str(file_path))
        content = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        return [(1, content)] if content else []

    if suffix in {".xlsx", ".xlsm"}:
        import openpyxl

        wb = openpyxl.load_workbook(str(file_path), data_only=True)
        pages = []
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows = [
                " | ".join(str(cell) if cell is not None else "" for cell in row)
                for row in ws.iter_rows(values_only=True)
                if any(cell is not None for cell in row)
            ]
            if rows:
                pages.append((idx, f"## Sheet: {sheet_name}\n" + "\n".join(rows)))
        return pages

    raise ValueError(f"Unsupported file format: {suffix}")


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown/heading-structured policy text into (section_title, body)."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "General"
    current_lines: list[str] = []

    heading_pattern = re.compile(r"^(?:#{1,3}\s+(.+)|(\d+(?:\.\d+)*)\s+([A-Z][^\n]{2,80}))$")
    for line in lines:
        match = heading_pattern.match(line.strip())
        if match:
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = (match.group(1) or f"{match.group(2)} {match.group(3)}").strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    return [(title, "\n".join(body).strip()) for title, body in sections if "\n".join(body).strip()]


def chunk_document(
    file_path: Path,
    access_group: str = "all_employees",
    doc_date: str | None = None,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Load, split by section, and attach RBAC/source metadata to each chunk."""
    pages = load_text_pages(file_path)
    effective_date = doc_date or date.today().isoformat()
    chunks: list[DocumentChunk] = []

    for page_num, page_text in pages:
        for sec_idx, (section_title, section_body) in enumerate(_split_into_sections(page_text), start=1):
            start = 0
            part = 0
            while start < len(section_body):
                end = min(start + max_chars, len(section_body))
                snippet = section_body[start:end].strip()
                if snippet:
                    part += 1
                    chunk_id = f"{file_path.stem}-p{page_num}-s{sec_idx}-c{part}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            text=f"[{section_title}]\n{snippet}",
                            metadata={
                                "source": file_path.name,
                                "page": page_num,
                                "date": effective_date,
                                "access_group": access_group,
                                "section": section_title,
                            },
                        )
                    )
                if end == len(section_body):
                    break
                start = max(end - overlap_chars, start + 1)

    return chunks
