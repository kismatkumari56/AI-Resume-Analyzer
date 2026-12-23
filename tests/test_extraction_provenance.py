"""Structured text references from synthetic local PDF/DOCX fixtures."""
from unittest.mock import MagicMock, patch
from docx import Document
from analyzer.resume_extractor import extract_pdf_structured, extract_docx_structured, extract_pdf_text
from analyzer.section_detector import section_evidence_references


def test_pdf_pages_ligatures_whitespace_and_unknown_ocr_location():
    first = MagicMock(); first.extract_text.return_value = "SKILLS\n  ﬁ  Python\t "
    second = MagicMock(); second.extract_text.return_value = ""
    reader = MagicMock(); reader.pages = [first, second]
    with patch('analyzer.resume_extractor.extract_images_from_page', return_value=[object()]), patch('analyzer.resume_extractor.extract_ocr_from_images', return_value='Experience\nOCR text'):
        result = extract_pdf_structured('fake.pdf', reader_class=lambda _: reader)
    assert result.version == 1
    assert [b.id for b in result.blocks] == ['pdf-p1-native', 'pdf-p1-ocr', 'pdf-p2-ocr']
    assert result.blocks[0].text.startswith('SKILLS\nfi Python')
    assert result.blocks[0].location == {'page': 1, 'coordinates': None}
    assert result.blocks[-1].location['confidence'] is None
    for block in result.blocks:
        assert result.text[block.start:block.end] == block.text
        assert len(block.source_offsets) == len(block.text)
    # Both characters expanded from the ligature point to the same source character.
    block = result.blocks[0]
    fi = block.text.index('fi')
    assert block.source_offsets[fi] == block.source_offsets[fi + 1]
    references = section_evidence_references(result)
    assert references['skills'][0]['block_id'] == 'pdf-p1-native'


def test_docx_headers_and_merged_cells_have_stable_locations(tmp_path):
    path = tmp_path / 'sample.docx'
    doc = Document(); doc.sections[0].header.paragraphs[0].text = 'Candidate'
    doc.add_paragraph('SKILLS')
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = 'Python'
    table.cell(0, 1).text = 'Flask'
    table.cell(1, 0).merge(table.cell(1, 1)).text = 'Communication'
    doc.save(path)
    result = extract_docx_structured(str(path))
    assert result.blocks[0].location['header'] == 1
    assert result.text.count('Communication') == 1
    assert any(b.location.get('row') == 1 and b.location.get('cell') == 2 for b in result.blocks)
    assert result.text[0:result.blocks[0].end] == result.blocks[0].text


def test_empty_and_native_pdf_wrapper_stays_compatible():
    page = MagicMock(); page.extract_text.return_value = 'Page one'
    reader = MagicMock(); reader.pages = [page]
    assert extract_pdf_structured('fake.pdf', reader_class=lambda _: reader, enable_ocr=False).text == extract_pdf_text('fake.pdf', reader_class=lambda _: reader, enable_ocr=False)
