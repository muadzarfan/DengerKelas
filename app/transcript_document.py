from io import BytesIO
import re

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def clean_transcript(text):
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", text).strip()


def make_transcript_document(text):
    document = Document()
    document.core_properties.title = "Transkrip kelas"
    document.core_properties.author = "DengerKelas"
    document.core_properties.language = "id"

    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)

    normal = document.styles["Normal"]
    title = document.styles["Title"]
    for style, size in ((normal, 12), (title, 18)):
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.xpath("./w:rPr/w:rFonts")[0]
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn("w:" + attribute), None)
        style.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    title.paragraph_format.keep_with_next = True
    title.font.bold = True
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    document.add_paragraph("Transkrip kelas", style="Title")
    for line in text.splitlines():
        document.add_paragraph(line)

    output = BytesIO()
    document.save(output)
    return output.getvalue()
