"""Fixtures for route tests that supply text without parsing an upload."""
from unittest.mock import patch

from analyzer.link_extractor import empty_link_summary
from analyzer.resume_extractor import DocumentExtraction, ExtractionResult


def mock_resume_document(text):
    document = DocumentExtraction(ExtractionResult(1, text, ()), empty_link_summary())
    return patch("app.extract_resume_document", return_value=document)
