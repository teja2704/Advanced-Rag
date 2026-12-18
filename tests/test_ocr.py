import pytest

pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("pypdfium2")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app import config  # noqa: E402
from app.rag import ingest, retriever  # noqa: E402


def _scan(path, lines):
    img = Image.new("RGB", (1400, 300 + 120 * len(lines)), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=64)
    for i, line in enumerate(lines):
        d.text((60, 60 + i * 120), line, fill="black", font=font)
    img.save(path)
    return img


def test_scanned_pdf_is_read_with_ocr(kb, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", True)
    img = _scan(kb / "scan.png", ["The warranty period is twelve months.", "Contact support for repairs."])
    img.save(kb / "scan.pdf")  # an image-only PDF: exactly what a scanner produces
    assert ingest.ingest_file(kb / "scan.pdf") >= 1
    hit = retriever.retrieve("warranty period", mode="bm25")[0]
    assert hit["page"] == 1 and "warranty" in hit["text"].lower()


def test_image_upload_is_read_with_ocr(kb, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", True)
    _scan(kb / "note.png", ["Invoice number 48213 is overdue."])
    assert ingest.ingest_file(kb / "note.png") >= 1
    assert retriever.retrieve("invoice 48213", mode="bm25")
