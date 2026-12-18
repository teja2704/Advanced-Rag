"""File -> list of sections: {"page": int (0 = n/a), "heading": str, "text": str}."""
import logging
import re
from pathlib import Path

from app import config
from app.rag import ocr

log = logging.getLogger(__name__)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)


class IngestError(ValueError):
    """A file could not be turned into searchable text; the message is safe to show to the user."""


def _push(stack: list[tuple[int, str]], level: int, title: str) -> str:
    stack[:] = [(l, t) for l, t in stack if l < level] + [(level, title)]
    return " > ".join(t for _, t in stack)


def md_sections(text: str) -> list[dict]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [{"page": 0, "heading": "", "text": text}]
    sections = []
    if text[:matches[0].start()].strip():
        sections.append({"page": 0, "heading": "", "text": text[:matches[0].start()]})
    stack: list[tuple[int, str]] = []
    for n, m in enumerate(matches):
        heading = _push(stack, len(m.group(1)), m.group(2))
        end = matches[n + 1].start() if n + 1 < len(matches) else len(text)
        sections.append({"page": 0, "heading": heading, "text": text[m.end():end]})
    return sections


def _pdf_sections(path: Path) -> list[dict]:
    from pypdf import PdfReader
    try:
        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception as e:
        raise IngestError(f"Could not read this PDF: {e}") from e
    ocr_ok = config.OCR_ENABLED and ocr.available()
    sections = []
    for i, text in enumerate(pages):
        if len(text.strip()) < config.OCR_MIN_CHARS and ocr_ok:
            try:
                text = ocr.pdf_page_to_text(path, i)
            except Exception as e:
                log.warning("OCR failed on page %d: %s", i + 1, e)
        sections.append({"page": i + 1, "heading": "", "text": text})
    if not any(s["text"].strip() for s in sections):
        if not config.OCR_ENABLED:
            raise IngestError("This PDF has no selectable text (it looks scanned). Set OCR_ENABLED=true to read it.")
        if not ocr.available():
            raise IngestError("This PDF has no selectable text (it looks scanned). Install OCR support with "
                              "`pip install -r requirements-ocr.txt` (already included in the Docker image) and re-upload.")
        raise IngestError("This PDF has no selectable text and OCR found none either.")
    return sections


def _docx_sections(path: Path) -> list[dict]:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        doc = docx.Document(str(path))
    except Exception as e:
        raise IngestError(f"Could not read this Word file: {e}") from e
    sections: list[dict] = []
    stack: list[tuple[int, str]] = []
    heading, buf = "", []

    def flush():
        if "".join(buf).strip():
            sections.append({"page": 0, "heading": heading, "text": "\n".join(buf)})
        buf.clear()

    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading (\d)", style)
            if m and p.text.strip():
                flush()
                heading = _push(stack, int(m.group(1)), p.text.strip())
            elif p.text.strip():
                buf.append(p.text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, doc).rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    buf.append(" | ".join(cells))
    flush()
    return sections


def _image_sections(path: Path) -> list[dict]:
    if not (config.OCR_ENABLED and ocr.available()):
        raise IngestError("Images need OCR support: `pip install -r requirements-ocr.txt` "
                          "(already included in the Docker image) and OCR_ENABLED=true.")
    from PIL import Image
    try:
        with Image.open(path) as im:
            return [{"page": 0, "heading": "", "text": ocr.image_to_text(im)}]
    except Exception as e:
        raise IngestError(f"Could not read this image: {e}") from e


def load_sections(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf_sections(path)
    if ext == ".docx":
        return _docx_sections(path)
    if ext in {".png", ".jpg", ".jpeg"}:
        return _image_sections(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".md":
        return md_sections(text)
    if ext == ".txt":
        return [{"page": 0, "heading": "", "text": text}]
    raise IngestError(f"Unsupported file type: {ext}")
