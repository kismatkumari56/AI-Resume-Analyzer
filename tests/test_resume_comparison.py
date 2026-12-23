from html.parser import HTMLParser
from io import BytesIO

import pytest
from docx import Document
from fpdf import FPDF

from analyzer.resume_scorer import CATEGORY_MAX_SCORES
from app import app


class ComparisonPage(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.targets = {}
        self.target = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.links.append(attrs["href"][1:])
        if tag == "div" and attrs.get("class") == "comparison-excerpt":
            assert attrs["tabindex"] == "-1"
            self.target = attrs["id"]
            assert self.target not in self.targets
            self.targets[self.target] = ""

    def handle_data(self, data):
        if self.target:
            self.targets[self.target] += data

    def handle_endtag(self, tag):
        if tag == "div":
            self.target = None


def docx_resume(skill):
    document = Document()
    document.add_paragraph("Skills")
    document.add_table(rows=1, cols=1).cell(0, 0).text = skill
    for _ in range(2):
        document.add_paragraph(
            "Built monthly reports for the operations team."
        )
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def pdf_resume(skill):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(text="Skills")
    pdf.add_page()
    pdf.cell(text=skill)
    return bytes(pdf.output())


def compare(before, after, before_name="before.docx", after_name="after.docx"):
    return app.test_client().post(
        "/compare",
        data={
            "before_resume": (BytesIO(before), before_name),
            "after_resume": (BytesIO(after), after_name),
            "job_description": "Required skills: Python, SQL, Kubernetes",
        },
    )


@pytest.fixture(autouse=True)
def offline_matching(monkeypatch):
    monkeypatch.setattr(
        "analyzer.duplicate_detector.get_embedding_model", lambda: None
    )
    monkeypatch.setattr(
        "analyzer.duplicate_detector.generate_embedding", lambda *_: None
    )
    monkeypatch.setattr(
        "analyzer.job_matcher.calculate_semantic_job_match",
        lambda *args, **kwargs: {},
    )


def test_identical_resumes_have_zero_score_changes():
    resume = docx_resume("Python")
    response = compare(resume, resume)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert html.count("<td>0</td>") == len(CATEGORY_MAX_SCORES) + 1
    for heading in ("Newly matched skills", "No longer matched"):
        section = html.split(f"{heading}</h3>")[1].split("<h3>")[0]
        assert "<p>None</p>" in section


def test_skill_changes_link_to_correct_resume_and_both_duplicates():
    response = compare(
        docx_resume("Python"),
        pdf_resume("SQL, Docker"),
        after_name="after.pdf",
    )
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    gained = html.split("Newly matched skills</h3>")[1].split(
        "No longer matched"
    )[0]
    lost = html.split("No longer matched</h3>")[1].split("Remaining gaps")[0]
    remaining = html.split("Remaining gaps</h3>")[1].split("</section>")[0]
    assert "SQL" in gained and 'href="#after-' in gained
    assert "Python" in lost and 'href="#before-' in lost
    assert "Kubernetes" in remaining
    technical_row = html.split('<th scope="row">Technical Skills</th>')[
        1
    ].split("</tr>")[0]
    assert "<td>2/20</td>" in technical_row
    assert "<td>4/20</td>" in technical_row
    assert "<td>+2</td>" in technical_row

    page = ComparisonPage(html)
    assert all(target in page.targets for target in page.links)
    assert any(
        "Before · DOCX Table 2, Row 1, Cell 1, Paragraph 1" in text
        and "Python" in text
        for text in page.targets.values()
    )
    assert any(
        "After · PDF page 2" in text and "SQL" in text
        for text in page.targets.values()
    )
    duplicate_targets = [
        key
        for key, text in page.targets.items()
        if "Built monthly reports for the operations team." in text
    ]
    assert len(duplicate_targets) == 2
    assert all(
        key.startswith("before-") and key in page.links
        for key in duplicate_targets
    )


def test_invalid_after_upload_names_the_version():
    response = compare(
        docx_resume("Python"), b"invalid", after_name="after.txt"
    )
    assert response.status_code == 415
    assert b"After resume: upload a PDF or DOCX file." in response.data
