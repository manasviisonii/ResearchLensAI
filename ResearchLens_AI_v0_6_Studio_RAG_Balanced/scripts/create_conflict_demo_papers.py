"""Create TWO clearly FICTIONAL toy papers for checking cross-paper claim comparison.

Not scientific studies, datasets, experiments, or factual results. Never cite them.
"""
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parents[1] / 'demo' / 'papers'
OUT.mkdir(parents=True, exist_ok=True)


def split_lines(text, font, size, width):
    words = text.split()
    lines, current = [], ''
    for word in words:
        candidate = (current + ' ' + word).strip()
        if stringWidth(candidate, font, size) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def generate(filename, title, direction, fact):
    path = OUT / filename
    doc = canvas.Canvas(str(path), pagesize=A4)
    doc.setTitle(title)
    W, H = A4
    doc.setFillColor(HexColor('#14243C'))
    doc.rect(0, H-12, W, 12, fill=1, stroke=0)
    doc.setFillColor(HexColor('#B22222'))
    doc.setFont('Helvetica-Bold', 13)
    doc.drawString(46, H-53, 'FICTIONAL SOFTWARE DEMO - NOT SCIENTIFIC EVIDENCE')
    doc.setFillColor(HexColor('#102238'))
    doc.setFont('Helvetica-Bold', 16)
    for n, line in enumerate(split_lines(title, 'Helvetica-Bold', 16, W-92)):
        doc.drawString(46, H-92-n*22, line)
    y=H-166
    for heading, paragraph in [
        ('Abstract', 'This purely invented document demonstrates how ResearchLens matches and compares claims from separate PDFs. No experiment, measurement, or dataset exists.'),
        ('1 Introduction', 'The following statements use invented methods and datasets to test a claim comparison interface. They must never be reported as legitimate research.'),
        ('2 Experimental Setup', 'We describe a fabricated setting named Setup S, a fictional dataset named Dataset Z, an invented method named Method Alpha, and a made-up Baseline B.'),
        ('3 Results', fact),
        ('4 Limitations', 'This example contains no empirical evidence, no real measurements, no methodological evaluation, and no claim of scientific validity.'),
        ('5 Conclusion', f'The synthetic {direction} finding is included solely to test whether an AI comparison identifies potential disagreement when experimental context is identical.'),
    ]:
        doc.setFont('Helvetica-Bold', 11)
        doc.setFillColor(HexColor('#102238'))
        doc.drawString(46,y,heading)
        y -= 18
        doc.setFont('Helvetica',10)
        for line in split_lines(paragraph,'Helvetica',10,W-92):
            doc.drawString(46,y,line)
            y -= 14
        y -= 16
    doc.setFont('Helvetica-Oblique',9)
    doc.setFillColor(HexColor('#9B1C1C'))
    doc.drawString(46,53,'Demonstration material only. Generated entirely for software testing.')
    doc.save()
    print(path)


generate('demo_03_toy_positive.pdf',
         'Method Alpha Toy Benchmark: A Synthetic Positive Claim', 'positive',
         'Our fictional experiment reports that Method Alpha improves accuracy by 10 points versus Baseline B on Dataset Z under Setup S.')
generate('demo_04_toy_negative.pdf',
         'Method Alpha Toy Benchmark: A Synthetic Negative Claim', 'negative',
         'Our fictional experiment reports that Method Alpha reduces accuracy by 10 points versus Baseline B on Dataset Z under Setup S.')
