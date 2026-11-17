"""Static sanity checks for the generated LaTeX (no TeX installation needed)."""
import collections
import re
import sys
from pathlib import Path

t = Path(__file__).with_name("TrueSight_Project_Report.tex").read_text(encoding="utf-8")
b = collections.Counter(re.findall(r"\\begin\{(\w+)\}", t))
e = collections.Counter(re.findall(r"\\end\{(\w+)\}", t))
mismatch = {k: (b[k], e[k]) for k in set(b) | set(e) if b[k] != e[k]}
depth = 0
for ch in re.sub(r"\\[{}$%&#_]", "", t):
    depth += (ch == "{") - (ch == "}")
    if depth < 0:
        break
inline_dollars = re.sub(r"\\\$", "", t).count("$")
non_ascii = sorted({c for c in t if ord(c) > 127})
missing_figs = [p for p in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", t) if not (Path(__file__).parent / p).exists()]
print("environment mismatches:", mismatch or "none")
print("brace balance:", "ok" if depth == 0 else f"BROKEN ({depth})")
print("math $ count even:", inline_dollars % 2 == 0)
print("non-ASCII characters:", non_ascii or "none")
print("missing figure files:", missing_figs or "none")
sys.exit(1 if (mismatch or depth or inline_dollars % 2 or non_ascii or missing_figs) else 0)
