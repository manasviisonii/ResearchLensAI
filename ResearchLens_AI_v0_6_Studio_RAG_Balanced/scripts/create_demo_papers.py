"""Regenerate *fictional* ResearchLens demonstration papers.

Optional developer tool: pip install reportlab
The generated sample papers are intentionally not real scientific evidence.
"""
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "demo" / "papers"
DEST.mkdir(parents=True, exist_ok=True)

EXAMPLES = [
    {
        "file": "demo_01_retrieval_qa.pdf",
        "title": "Retrieval-Augmented Question Answering: A Synthetic Baseline Study",
        "authors": "ResearchLens Demo Team",
        "abstract": (
            "This fictional demonstration paper examines a prototype retrieval-assisted question-answering workflow. "
            "Its only purpose is to test PDF ingestion, keyword retrieval, page traceability, and metadata extraction. "
            "All numbers and findings in this document are invented for software demonstrations and must not be cited as scientific evidence."
        ),
        "sections": [
            ("1 Introduction", "Retrieval can help a question-answering system locate passages before it generates a response. "
              "This fictional study describes a basic retrieval pipeline and discusses whether retrieval provenance could improve answer inspection. "
              "The word retrieval appears repeatedly so that a reader can test the ResearchLens Search Text feature."),
            ("2 Related Work", "For demonstration purposes, the literature discussion distinguishes keyword retrieval from semantic retrieval. "
              "Keyword search looks for exact words and semantic retrieval ranks passages by embedding similarity. "
              "Neither method alone guarantees that a generated scientific claim is true."),
            ("3 Methodology", "The fictional baseline divides a document into short text chunks, assigns a page reference to each chunk, "
              "and uses a literal string-matching retrieval step. The follow-up design proposes dense vector embeddings and "
              "a citation-aware response generator. ResearchLens v0.1 implements the first stage only."),
            ("4 Experiments", "A hypothetical test collection of 12 documents is described here as placeholder material. "
              "It is not a real benchmark or a scientific experiment. The comparison would examine retrieval recall, "
              "the ability to locate relevant passages, and the correctness of page citations."),
            ("5 Results", "Fictional observation: a page-grounded extraction pipeline makes it easier to inspect which PDF page "
              "supports each retrieved passage. This is an illustrative software feature, not an experimental result."),
            ("6 Limitations", "The design limitations include multi-column PDF extraction, image-only PDFs, inaccurate metadata, "
              "and the risk of confusing lexical matching with factual evidence. Human review remains necessary."),
            ("7 Conclusion", "This synthetic document demonstrates the complete ingestion path from PDF pages to source-indexed "
              "chunks. The next milestone will evaluate semantic retrieval with Sentence-BERT and FAISS."),
        ],
    },
    {
        "file": "demo_02_evidence_verification.pdf",
        "title": "Evidence Verification in Retrieval Systems: A Synthetic Comparison",
        "authors": "ResearchLens Demo Team",
        "abstract": (
            "This second fictional demonstration paper explores the concept of evidence verification for retrieval-based systems. "
            "It provides structured sections and repeated topic terms to test multi-paper ingestion, document inspection, and keyword search. "
            "The paper is entirely synthetic and is not a real publication."
        ),
        "sections": [
            ("1 Introduction", "A document intelligence platform should allow users to check the source of every generated answer. "
              "Evidence verification is relevant when comparing claims from multiple research papers, "
              "especially if the claims were observed under different conditions."),
            ("2 Methodology", "This fictional methodology records a claim, a matching evidence passage, an associated dataset name, "
              "and a source page. It proposes separating entity extraction from claim verification. "
              "Retrieval is treated as an evidence selection step, not a guarantee of truth."),
            ("3 Evaluation", "The proposed evaluation would score correct evidence retrieval and ask human annotators whether "
              "a candidate claim is supported, contradicted, or undetermined by the evidence. "
              "No real annotator study was carried out for this synthetic example."),
            ("4 Results", "This section intentionally contains no empirical accuracy claims. It illustrates how "
              "results tables should link to their original text and experimental conditions."),
            ("5 Discussion", "When two studies use different datasets, they may report different outcomes without directly contradicting "
              "each other. A responsible contradiction detector should compare methods, metrics, and experimental conditions."),
            ("6 Limitations", "Limitations include missing sections, nonstandard PDF layout, biased retrieval samples, "
              "and a limited paper collection. Identifying a gap within uploaded papers cannot prove global research novelty."),
            ("7 Conclusion", "A future retrieval-based assistant could combine document evidence with graph relationships "
              "and human-checkable citations. This fake study is intended only for ResearchLens software testing."),
        ],
    },
]

styles = getSampleStyleSheet()
title_style = ParagraphStyle("RTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=HexColor("#143653"), alignment=TA_LEFT, spaceAfter=14)
section_style = ParagraphStyle("RSection", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=HexColor("#164963"), spaceBefore=15, spaceAfter=8)
body_style = ParagraphStyle("RBody", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.3, leading=16, spaceAfter=12)
notice_style = ParagraphStyle("RNotice", parent=body_style, fontName="Helvetica-Bold", textColor=HexColor("#A53232"), alignment=TA_CENTER)


def foot(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(HexColor("#CFDBE4"))
    canvas.line(0.8 * inch, 0.67 * inch, 7.48 * inch, 0.67 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#647D8D"))
    canvas.drawString(0.8 * inch, 0.48 * inch, "ResearchLens synthetic demonstration — NOT a real research paper")
    canvas.drawRightString(7.48 * inch, 0.48 * inch, str(doc.page))
    canvas.restoreState()


for example in EXAMPLES:
    path = DEST / example["file"]
    doc = SimpleDocTemplate(str(path), pagesize=(8.27 * inch, 11.69 * inch),
                            topMargin=0.85 * inch, bottomMargin=0.85 * inch,
                            leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            title=example["title"], author=example["authors"])
    story = [
        Paragraph(example["title"], title_style),
        Paragraph(example["authors"], body_style),
        Paragraph("FICTIONAL DEMO — NOT FOR SCIENTIFIC CITATION", notice_style),
        Spacer(1, 6),
        Paragraph("Abstract", section_style),
        Paragraph(example["abstract"], body_style),
    ]
    for heading, paragraph in example["sections"]:
        story.extend([Paragraph(heading, section_style), Paragraph(paragraph, body_style)])
    doc.build(story, onFirstPage=foot, onLaterPages=foot)
    print(f"Created {path}")
