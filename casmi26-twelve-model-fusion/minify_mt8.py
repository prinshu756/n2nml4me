"""Build final mt8 cell: replace leading comment block with short docstring; drop other comment-only lines."""
import re

src = open("mass_top8_cell.py", encoding="utf-8").read()

short_doc = (
    '"""MASS-TOP8 v1.0.0 (hewulayu; LB 0.539 mechanism; holdout +0.0011..+0.0049).\n'
    'Final stable partition of ranks 2..8: timsTOF mass band re-imposed; rank 1 gated (B2);\n'
    'tail 9..25 untouched; idempotent; fail closed."""'
)

# 1) find end of leading comment block
lines = src.split("\n")
i0 = 0
while i0 < len(lines) and lines[i0].lstrip().startswith("#"):
    i0 += 1
body = "\n".join(lines[i0:])

# 2) drop comment-only lines in the rest (function docstrings are single-line; verified)
kept = []
for l in body.split("\n"):
    if l.lstrip().startswith("#"):
        continue
    kept.append(l)
mini = short_doc + "\n\n" + "\n".join(kept)

# sanity: docstring count even
assert mini.count('"""') % 2 == 0, mini.count('"""')
open("mass_top8_cell.min.py", "w", encoding="utf-8").write(mini)
print("orig:", len(src), "mini:", len(mini), "saved:", len(src) - len(mini))
