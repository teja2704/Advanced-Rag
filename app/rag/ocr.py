"""Optional OCR for scanned PDFs and images (pip install -r requirements-ocr.txt).
RapidOCR runs on ONNX with its models bundled in the wheel: no downloads, no system Tesseract."""
import logging

log = logging.getLogger(__name__)
_engine = None


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        import pypdfium2  # noqa: F401
        return True
    except Exception:
        return False


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def image_to_text(image) -> str:
    """image: a PIL.Image."""
    import numpy as np
    result, _ = _get_engine()(np.array(image.convert("RGB")))
    return "\n".join(r[1] for r in (result or []))


def pdf_page_to_text(path, index: int) -> str:
    import pypdfium2
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return image_to_text(pdf[index].render(scale=2).to_pil())
    finally:
        pdf.close()
