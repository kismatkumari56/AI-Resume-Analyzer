"""Run python -m benchmarks.extraction [resume.pdf ...] from the repo root.

Default fixtures use real DOCX parsing and simulated scanned pages (5 ms per
OCR call). Supply a scanned PDF for real Tesseract timings. The baseline runs
the three public calls previously used by /analyze against the same inputs.
"""
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

from docx import Document
from analyzer import resume_extractor as extractor
from analyzer.link_extractor import extract_resume_links


def separate(path):
    text = extractor.extract_resume_text(path)
    structured = extractor.extract_resume_structured(path)
    return text, structured, extract_resume_links(path, text)


def unified(path):
    result = extractor.extract_resume_document(path)
    return result.text, result.structured, result.links


def compare(path):
    assert separate(path) == unified(path), "Extraction output changed"
    times = {separate: [], unified: []}
    calls = {}
    for iteration in range(6):
        for method in ([separate, unified] if iteration % 2 else [unified, separate]):
            with patch.object(extractor, "extract_ocr_from_images",
                              wraps=extractor.extract_ocr_from_images) as ocr:
                start = perf_counter()
                method(path)
                times[method].append(1000 * (perf_counter() - start))
                calls[method] = ocr.call_count
    before, after = median(times[separate]), median(times[unified])
    print(f"{Path(path).name}: median {before:.2f} -> {after:.2f} ms "
          f"({before / after:.2f}x), OCR calls {calls[separate]} -> {calls[unified]}")


class Page(dict):
    def extract_text(self):
        return ""


class Reader:
    def __init__(self, path):
        self.pages = [Page() for _ in range(5)]


def simulate_ocr(images):
    sleep(0.005)
    return "Experience in Python and SQL"


def fixtures():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "sample.docx"
        document = Document()
        for _ in range(40):
            document.add_paragraph("Experience in Python and SQL")
        document.save(path)
        compare(str(path))
    with patch.object(extractor, "PdfReader", Reader), \
            patch("analyzer.link_extractor.PdfReader", Reader), \
            patch.object(extractor, "extract_images_from_page", return_value=[object()]), \
            patch.object(extractor, "extract_ocr_from_images", simulate_ocr):
        compare("simulated-scans.pdf")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        fixtures()
    for filename in sys.argv[1:]:
        compare(filename)
