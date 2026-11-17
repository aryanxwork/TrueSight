# -*- coding: utf-8 -*-
"""Render content.py to a LaTeX `report` document (compile with pdflatex, e.g. on Overleaf)."""
import re
from pathlib import Path

import content as C

HERE = Path(__file__).resolve().parent

UNI = {
    "–": "--", "—": "---", "“": "``", "”": "''", "‘": "`", "’": "'", "…": "\\ldots{}",
    "≥": "$\\geq$", "≤": "$\\leq$", "≈": "$\\approx$", "×": "$\\times$", "·": "$\\cdot$", "±": "$\\pm$",
    "→": "$\\rightarrow$", "−": "$-$", "β": "$\\beta$", "γ": "$\\gamma$", "σ": "$\\sigma$", "τ": "$\\tau$",
    "ß": "\\ss{}", "ö": "\\\"o", "ü": "\\\"u", "é": "\\'e",
}
SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
           "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}


def esc(t: str) -> str:
    out = []
    for ch in t:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in UNI:
            out.append(UNI[ch])
        else:
            out.append(ch)
    return "".join(out)


def math_tex(m: str) -> str:
    # Inline math authored for both renderers: map bare word subscripts to \mathrm.
    m = re.sub(r"_\{([A-Za-z]{2,})\}", r"_{\\mathrm{\1}}", m)
    return m.replace("−", "-")


def md(text: str) -> str:
    parts = re.split(r"(\$[^$]+\$|`[^`]+`)", text)
    res = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            res.append("$" + math_tex(p[1:-1]) + "$")
        elif p.startswith("`") and p.endswith("`"):
            res.append("\\texttt{" + esc(p[1:-1]) + "}")
        else:
            t = esc(p)
            t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
            t = re.sub(r"\*(.+?)\*", r"\\emph{\1}", t)
            res.append(t)
    return "".join(res)


PREAMBLE = r"""\documentclass[11pt,a4paper]{report}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.6cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs,tabularx,array}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{titlesec}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\captionsetup{font=small,labelsep=colon}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{R}{>{\raggedleft\arraybackslash}X}
\titleformat{\chapter}[display]{\normalfont\bfseries}{\large\chaptertitlename\ \thechapter}{12pt}{\Huge}[\vspace{2pt}\titlerule]
\titlespacing*{\chapter}{0pt}{30pt}{28pt}
\graphicspath{{./}}
\begin{document}
"""


def title_page():
    m = C.META
    authors = "\\\\\n".join(f"\\texttt{{{r}}} {esc(n)}" for r, n in m["authors"])
    return rf"""\begin{{titlepage}}
\centering
\vspace*{{2.5cm}}
{{\large\textbf{{{esc(m['course'])}}}}}\\[1.4cm]
{{\fontsize{{34}}{{40}}\selectfont\textbf{{{esc(m['title'])}}}}}\\[0.5cm]
{esc(m['subtitle'])}\\
\textit{{{esc(m['kind'])}}}\\
\textit{{{esc(m['tagline'])}}}\\[2.2cm]
\textbf{{Submitted by:}}\\[0.3cm]
{authors}\\[0.45cm]
{esc(m['group'])}\\
{esc(m['year'])}\\[1.6cm]
\textbf{{Submitted to:}}\\[1.1cm]
\rule{{7cm}}{{0.4pt}}\\[1.7cm]
{esc(m['evaluation'])}\\
\textbf{{{esc(m['dept'])}}}\\
{esc(m['inst'])}
\end{{titlepage}}
"""


def table(caption, header, rows, widths, align):
    spec = "".join(f">{{\\hsize={w * len(widths):.3f}\\hsize}}{'R' if a == 'R' else 'L'}" for w, a in zip(widths, align))
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule",
             " & ".join(f"\\textbf{{{md(h)}}}" for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(md(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabularx}", rf"\caption{{{md(caption)}}}", r"\end{table}", ""]
    return "\n".join(lines)


def build():
    out = [PREAMBLE, title_page()]
    out.append("\\pagenumbering{roman}\n\\chapter*{Abstract}\n\\addcontentsline{toc}{chapter}{Abstract}\n")
    out += [md(p) + "\n" for p in C.ABSTRACT]
    out.append("\\tableofcontents\n\\clearpage\n\\pagenumbering{arabic}\n")
    for block in C.BODY:
        k = block[0]
        if k == "chapter":
            out.append(f"\\chapter{{{esc(block[1])}}}\n")
        elif k == "section":
            out.append(f"\\section{{{esc(block[1])}}}\n")
        elif k == "subsection":
            out.append(f"\\subsection{{{esc(block[1])}}}\n")
        elif k == "p":
            out.append(md(block[1]) + "\n")
        elif k in ("bullets", "enum"):
            env = "enumerate" if k == "enum" else "itemize"
            out.append(f"\\begin{{{env}}}\n" + "".join(f"  \\item {md(x)}\n" for x in block[1]) + f"\\end{{{env}}}\n")
        elif k == "eq":
            out.append("\\begin{equation}\n" + block[1] + "\n\\end{equation}\n")
        elif k == "table":
            out.append(table(*block[1:]))
        elif k == "figure":
            _, path, caption, frac = block
            out.append("\\begin{figure}[htbp]\n\\centering\n"
                       f"\\includegraphics[width={min(frac, 1.0):.2f}\\linewidth]{{{path}}}\n"
                       f"\\caption{{{md(caption)}}}\n\\end{{figure}}\n")
    out.append("\\begin{thebibliography}{99}\n\\addcontentsline{toc}{chapter}{References}\n")
    out += [f"\\bibitem{{r{i}}} {md(r)}\n" for i, r in enumerate(C.REFERENCES, 1)]
    out.append("\\end{thebibliography}\n\\end{document}\n")
    path = HERE / "TrueSight_Project_Report.tex"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


if __name__ == "__main__":
    print("written", build())
