# Extraction provenance (v1)

`extract_resume_structured(path)` returns the analyzed text and ordered blocks with stable IDs, document offsets, source-character offset maps, method, and locations. PDF blocks identify a one-based page and native/OCR method. DOCX blocks identify header, paragraph, table, row and cell where available; merged table cells are emitted once. Unknown PDF coordinates and OCR confidence remain `null`. IDs are stable for unchanged content and document order, rather than globally unique across different uploads.

Existing `extract_pdf_text`, `extract_docx_text` and `extract_resume_text` string callers remain available. The result page and JSON response show section evidence references without altering scoring. A secondary provenance read failing does not prevent the legacy analysis path. Uploaded files still use the request-local cleanup in `app.py`; block data contains no retained file paths.

Offsets index Python characters in each raw extraction fragment. NFKC expansion maps both output characters back to the original source character; collapsed whitespace maps to its first source character. Exact PDF visual coordinates are not inferred. Run `python -m pytest -q` with synthetic fixtures; no model download, external OCR or paid API is required.
