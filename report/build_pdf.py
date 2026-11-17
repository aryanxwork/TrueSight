# -*- coding: utf-8 -*-
"""Render content.py to a LaTeX-report-styled PDF with ReportLab (STIX fonts, matplotlib for equations)."""
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether,  # noqa: E402
                                ListFlowable, ListItem, NextPageTemplate, PageBreak, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402

import content as C  # noqa: E402

HERE = Path(__file__).resolve().parent
EQ_DIR = HERE / "build" / "eq"
EQ_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- fonts
MPL_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
WIN = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
pdfmetrics.registerFont(TTFont("Serif", str(MPL_TTF / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Bold", str(MPL_TTF / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Italic", str(MPL_TTF / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("Serif-BoldItalic", str(MPL_TTF / "STIXGeneralBolIta.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-BoldItalic")
pdfmetrics.registerFont(TTFont("Mono", str(WIN / "consola.ttf")))
pdfmetrics.registerFont(TTFont("Mono-Bold", str(WIN / "consolab.ttf")))
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")

PAGE_W, PAGE_H = A4
LM = RM = 2.6 * cm
TM, BM = 2.5 * cm, 2.5 * cm
TEXT_W = PAGE_W - LM - RM

S = {
    "body": ParagraphStyle("body", fontName="Serif", fontSize=11.2, leading=15.2, alignment=TA_JUSTIFY, spaceAfter=7),
    "sec": ParagraphStyle("sec", fontName="Serif-Bold", fontSize=14.4, leading=18, spaceBefore=12, spaceAfter=6),
    "sub": ParagraphStyle("sub", fontName="Serif-Bold", fontSize=12, leading=15, spaceBefore=9, spaceAfter=4),
    "chapno": ParagraphStyle("chapno", fontName="Serif-Bold", fontSize=13, leading=16, spaceBefore=60, spaceAfter=18),
    "chaptitle": ParagraphStyle("chaptitle", fontName="Serif-Bold", fontSize=27, leading=31, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=9.4, leading=11.6, alignment=TA_LEFT),
    "cellr": ParagraphStyle("cellr", fontName="Serif", fontSize=9.4, leading=11.6, alignment=2),
    "cellh": ParagraphStyle("cellh", fontName="Serif-Bold", fontSize=9.4, leading=11.6, alignment=TA_LEFT),
    "cellhr": ParagraphStyle("cellhr", fontName="Serif-Bold", fontSize=9.4, leading=11.6, alignment=2),
    "caption": ParagraphStyle("caption", fontName="Serif", fontSize=10, leading=13, alignment=TA_JUSTIFY, spaceBefore=5, spaceAfter=12),
    "ref": ParagraphStyle("ref", fontName="Serif", fontSize=10.6, leading=14, alignment=TA_JUSTIFY, leftIndent=26, firstLineIndent=-26, spaceAfter=5),
    "center": ParagraphStyle("center", fontName="Serif", fontSize=11.5, leading=16, alignment=TA_CENTER),
}

GREEK = {r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\sigma": "σ", r"\tau": "τ", r"\theta": "θ", r"\ell": "ℓ",
         r"\mid": "|", r"\le": "≤", r"\ge": "≥", r"\leq": "≤", r"\geq": "≥", r"\times": "×", r"\cdot": "·", r"\pm": "±",
         r"\approx": "≈", r"\to": "→"}


def math_to_rl(m: str) -> str:
    """Tiny LaTeX-subset -> ReportLab markup for inline math."""
    m = m.replace(r"\,", " ").replace(r"\ ", " ").replace(r"\quad", "  ")
    out, i = [], 0
    while i < len(m):
        if m.startswith(r"\mathrm{", i):
            j = m.index("}", i)
            out.append(("up", m[i + 8:j]))
            i = j + 1
            continue
        if m[i] == "\\":
            mm = re.match(r"\\[A-Za-z]+", m[i:])
            cmd = mm.group(0)
            out.append(("sym", GREEK.get(cmd, cmd[1:])))
            i += len(cmd)
            continue
        if m[i] in "_^":
            tag = "sub" if m[i] == "_" else "super"
            if m[i + 1] == "{":
                j = m.index("}", i)
                inner = m[i + 2:j]
                i = j + 1
            else:
                inner = m[i + 1]
                i += 2
            out.append((tag, inner))
            continue
        out.append(("ch", m[i]))
        i += 1
    html = []
    for kind, val in out:
        if kind == "up":
            html.append(escape(val))
        elif kind == "sym":
            html.append(escape(val))
        elif kind in ("sub", "super"):
            html.append(f"<{kind}><i>{escape(val)}</i></{kind}>" if val.isalpha() and len(val) <= 1 else f"<{kind}>{escape(val)}</{kind}>")
        else:
            html.append(f"<i>{escape(val)}</i>" if val.isalpha() else escape(val))
    return "".join(html)


def md(text: str) -> str:
    """Inline markup -> ReportLab paragraph XML."""
    parts = re.split(r"(\$[^$]+\$|`[^`]+`)", text)
    res = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            res.append(math_to_rl(p[1:-1]))
        elif p.startswith("`") and p.endswith("`"):
            res.append(f'<font face="Mono" size="9.6">{escape(p[1:-1])}</font>')
        else:
            t = escape(p)
            t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
            t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
            res.append(t)
    return "".join(res)


_eq_cache: dict = {}


def eq_image(latex: str, idx: str):
    if latex not in _eq_cache:
        path = EQ_DIR / f"eq_{idx.replace('.', '_')}.png"
        plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=13.2)
        fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
        w, h = PILImage.open(path).size
        _eq_cache[latex] = (str(path), w * 72 / 600, h * 72 / 600)
    return _eq_cache[latex]


# ------------------------------------------------------------- document
def roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, r in vals:
        while n >= v:
            s += r
            n -= v
    return s


class TOCEntry(Flowable):
    """Invisible marker that registers a TOC entry at its position."""

    def __init__(self, level, text):
        super().__init__()
        self.level, self.text = level, text

    def wrap(self, *_):
        return (0, 0)

    def draw(self):
        pass


class Rule(Flowable):
    def __init__(self, width, thickness=0.8, space_before=2, space_after=26):
        super().__init__()
        self.width, self.t, self.sb, self.sa = width, thickness, space_before, space_after

    def wrap(self, *_):
        return (self.width, self.sb + self.sa + self.t)

    def draw(self):
        self.canv.setLineWidth(self.t)
        self.canv.line(0, self.sa, self.width, self.sa)


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(path, pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
                         title="TrueSight – Project Report", author="Aryan Sharma, Maithli Arora",
                         subject="UML501 Machine Learning project report")
        frame = Frame(LM, BM, TEXT_W, PAGE_H - TM - BM, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate("title", [frame], onPage=lambda c, d: None),
            PageTemplate("front", [frame], onPage=self._front_page),
            PageTemplate("main", [frame], onPage=self._main_page),
        ])

    def beforeDocument(self):
        self.front_start = None
        self.main_start = None

    def _footer(self, canv, label):
        canv.setFont("Serif", 10.5)
        canv.drawCentredString(PAGE_W / 2, BM - 1.1 * cm, label)

    def _front_page(self, canv, doc):
        if self.front_start is None:
            self.front_start = canv.getPageNumber()
        self._footer(canv, roman(canv.getPageNumber() - self.front_start + 1))

    def _main_page(self, canv, doc):
        if self.main_start is None:
            self.main_start = canv.getPageNumber()
        self._footer(canv, str(canv.getPageNumber() - self.main_start + 1))

    def display_page(self):
        """Integer page label for the TOC: negative = roman front matter (see toc_format)."""
        n = self.page
        if self.main_start is not None:
            return n - self.main_start + 1
        if self.front_start is not None:
            return -(n - self.front_start + 1)
        return 0

    def afterFlowable(self, f):
        if isinstance(f, TOCEntry):
            key = f"toc{id(f)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.text, key, level=f.level, closed=f.level > 0)
            self.notify("TOCEntry", (f.level, f.text, self.display_page(), key))


# ------------------------------------------------------------- builders
def title_page():
    m = C.META
    big = ParagraphStyle("big", parent=S["center"], fontName="Serif-Bold", fontSize=34, leading=40)
    course = ParagraphStyle("course", parent=S["center"], fontName="Serif-Bold", fontSize=13.5)
    it = ParagraphStyle("it", parent=S["center"], fontName="Serif-Italic", fontSize=11.5)
    bold = ParagraphStyle("bold", parent=S["center"], fontName="Serif-Bold", fontSize=12.5)
    flow = [Spacer(1, 3.2 * cm), Paragraph(escape(m["course"]), course), Spacer(1, 1.3 * cm), Paragraph(m["title"], big),
            Spacer(1, 0.45 * cm), Paragraph(escape(m["subtitle"]), S["center"]), Paragraph(escape(m["kind"]), it),
            Paragraph(escape(m["tagline"]), it), Spacer(1, 2.2 * cm), Paragraph("Submitted by:", bold), Spacer(1, 0.3 * cm)]
    for roll, name in m["authors"]:
        flow.append(Paragraph(f'<font face="Mono" size="10.5">{roll}</font> {escape(name)}', S["center"]))
    flow += [Spacer(1, 0.45 * cm), Paragraph(escape(m["group"]), S["center"]), Paragraph(escape(m["year"]), S["center"]),
             Spacer(1, 1.6 * cm), Paragraph("Submitted to:", bold), Spacer(1, 1.0 * cm),
             Table([[""]], colWidths=[7 * cm], rowHeights=[2], style=[("LINEBELOW", (0, 0), (-1, -1), 0.6, "#000000")]),
             Spacer(1, 1.7 * cm), Paragraph(escape(m["evaluation"]), S["center"]),
             Paragraph(f"<b>{escape(m['dept'])}</b>", S["center"]), Paragraph(escape(m["inst"]), S["center"])]
    return flow


def chapter_heading(num, title):
    return [PageBreak(), TOCEntry(0, f"{num}  {title}" if num else title),
            Paragraph(f"Chapter {num}" if num else "", S["chapno"]) if num else Spacer(1, 60),
            Paragraph(escape(title), S["chaptitle"]), Rule(TEXT_W)]


def make_table(caption, header, rows, widths, align, label):
    data = []
    hdr_styles = []
    for j, h in enumerate(header):
        hdr_styles.append(Paragraph(md(h), S["cellhr"] if align[j] == "R" else S["cellh"]))
    data.append(hdr_styles)
    for r in rows:
        data.append([Paragraph(md(c), S["cellr"] if align[j] == "R" else S["cell"]) for j, c in enumerate(r)])
    t = Table(data, colWidths=[w * TEXT_W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, "#000000"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, "#000000"),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, "#000000"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    cap = Paragraph(f"Table {label}: {md(caption)}", S["caption"])
    return KeepTogether([Spacer(1, 4), t, cap]) if len(rows) < 14 else [Spacer(1, 4), t, cap]


def make_figure(path, caption, frac, label):
    p = HERE / path
    w, h = PILImage.open(p).size
    width = frac * TEXT_W
    height = width * h / w
    max_h = (PAGE_H - TM - BM) * 0.62
    if height > max_h:
        width, height = width * max_h / height, max_h
    img = Image(str(p), width=width, height=height)
    img.hAlign = "CENTER"
    cap = Paragraph(f"Figure {label}: {md(caption)}", ParagraphStyle("figcap", parent=S["caption"], alignment=TA_CENTER))
    return KeepTogether([Spacer(1, 6), img, cap])


def make_equation(latex, label):
    path, w, h = eq_image(latex, label)
    img = Image(path, width=w, height=h)
    t = Table([["", img, Paragraph(f"({label})", ParagraphStyle("eqn", parent=S["body"], alignment=2, spaceAfter=0))]],
              colWidths=[1.2 * cm, TEXT_W - 2.4 * cm, 1.2 * cm])
    t.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def make_list(items, ordered):
    li = [ListItem(Paragraph(md(x), ParagraphStyle("li", parent=S["body"], spaceAfter=3)), leftIndent=22) for x in items]
    kw = dict(bulletType="1", bulletFormat="%s.", bulletFontName="Serif", bulletFontSize=11) if ordered else \
        dict(bulletType="bullet", start="•", bulletFontName="Serif", bulletFontSize=11)
    return [ListFlowable(li, leftIndent=22, **kw), Spacer(1, 4)]


def build(out_path):
    story = title_page()
    # Front matter: abstract + contents (roman numbering)
    story += [NextPageTemplate("front"), PageBreak(), TOCEntry(0, "Abstract"), Spacer(1, 60),
              Paragraph("Abstract", S["chaptitle"]), Rule(TEXT_W)]
    story += [Paragraph(md(p), S["body"]) for p in C.ABSTRACT]
    toc = TableOfContents(dotsMinLevel=1, formatter=lambda n: roman(-n) if n < 0 else str(n))
    toc.levelStyles = [
        ParagraphStyle("t0", fontName="Serif-Bold", fontSize=11.5, leading=15, spaceBefore=9, leftIndent=0, firstLineIndent=0),
        ParagraphStyle("t1", fontName="Serif", fontSize=11, leading=14, leftIndent=20, firstLineIndent=0),
        ParagraphStyle("t2", fontName="Serif", fontSize=10.6, leading=13.5, leftIndent=44, firstLineIndent=0),
    ]
    story += [PageBreak(), Spacer(1, 60), Paragraph("Contents", S["chaptitle"]), Rule(TEXT_W), toc]
    story += [NextPageTemplate("main")]

    ch = sec = sub = 0
    counters = {"table": 0, "figure": 0, "eq": 0}
    for block in C.BODY:
        kind = block[0]
        if kind == "chapter":
            ch += 1
            sec = sub = 0
            counters = {"table": 0, "figure": 0, "eq": 0}
            story += chapter_heading(ch, block[1])
        elif kind == "section":
            sec += 1
            sub = 0
            story += [CondPageBreak(3 * cm), TOCEntry(1, f"{ch}.{sec}  {block[1]}"),
                      Paragraph(f"{ch}.{sec}&nbsp;&nbsp;&nbsp;{escape(block[1])}", S["sec"])]
        elif kind == "subsection":
            sub += 1
            story += [CondPageBreak(2.5 * cm), TOCEntry(2, f"{ch}.{sec}.{sub}  {block[1]}"),
                      Paragraph(f"{ch}.{sec}.{sub}&nbsp;&nbsp;&nbsp;{escape(block[1])}", S["sub"])]
        elif kind == "p":
            story.append(Paragraph(md(block[1]), S["body"]))
        elif kind in ("bullets", "enum"):
            story += make_list(block[1], kind == "enum")
        elif kind == "eq":
            counters["eq"] += 1
            story.append(make_equation(block[1], f"{ch}.{counters['eq']}"))
        elif kind == "table":
            counters["table"] += 1
            _, caption, header, rows, widths, align = block
            t = make_table(caption, header, rows, widths, align, f"{ch}.{counters['table']}")
            story += t if isinstance(t, list) else [t]
        elif kind == "figure":
            counters["figure"] += 1
            _, path, caption, frac = block
            story.append(make_figure(path, caption, frac, f"{ch}.{counters['figure']}"))
    # References
    story += chapter_heading(None, "References")
    for i, r in enumerate(C.REFERENCES, 1):
        story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{md(r)}", S["ref"]))

    doc = Doc(str(out_path))
    doc.multiBuild(story)
    return out_path


if __name__ == "__main__":
    out = build(HERE / "TrueSight_Project_Report.pdf")
    print("written", out)
