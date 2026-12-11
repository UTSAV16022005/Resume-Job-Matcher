from io import BytesIO

import pytest
from docx import Document

from matcher.parser import ResumeParseError, parse_resume, split_resume_lines


def test_split_resume_lines_removes_bullets_and_joins_wrapped_text():
    lines = split_resume_lines("EXPERIENCE\n- Built a data pipeline\nthat processed 2M rows.\n\nPage 2")
    assert lines == ["Built a data pipeline that processed 2M rows."]


def test_parse_txt_from_memory():
    assert parse_resume(b"Python developer with five years experience", "resume.TXT") == [
        "Python developer with five years experience"
    ]


def test_parse_docx_from_memory():
    document = Document()
    document.add_paragraph("Software engineer with Python and SQL experience")
    buffer = BytesIO()
    document.save(buffer)
    lines = parse_resume(buffer.getvalue(), "resume.docx")
    assert lines == ["Software engineer with Python and SQL experience"]


def test_unsupported_format_has_actionable_error():
    with pytest.raises(ResumeParseError, match="PDF, DOCX, or TXT"):
        parse_resume(b"data", "resume.rtf")


def test_oversized_file_is_rejected_before_parsing():
    with pytest.raises(ResumeParseError, match="5 MB limit"):
        parse_resume(b"12345", "resume.txt", max_bytes=4)


def test_empty_or_noise_text_is_rejected():
    with pytest.raises(ResumeParseError, match="empty"):
        parse_resume(b"", "resume.txt")
    with pytest.raises(ResumeParseError, match="No readable"):
        parse_resume(b"1\n--\n", "resume.txt")


def _minimal_pdf(content: bytes) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(pdf)


def test_parse_text_pdf_from_memory():
    content = b"BT /F1 12 Tf 72 720 Td (Experienced Python developer) Tj ET"
    assert parse_resume(_minimal_pdf(content), "resume.pdf") == ["Experienced Python developer"]


def test_textless_pdf_reports_scanned_or_image_only_content():
    with pytest.raises(ResumeParseError, match="scanned or image-only"):
        parse_resume(_minimal_pdf(b""), "scanned.pdf")
