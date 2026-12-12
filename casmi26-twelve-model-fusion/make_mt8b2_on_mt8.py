"""Build probe mt8b2 ON TOP of the mt8 notebook: patch the existing mt8 cell in place
(challenger window 2..4 -> 2..6; challenger tolerance <=3.0 -> <=band)."""
import json, os

SRC = "casmi26-twelve-model-rank-2-25-fusion.ipynb"   # already the mt8 base (copied from probe_mt8)
OUT = "probe_mt8b2"
SLUG = "casmi26-twelve-model-rank-2-25-fusion-mt8b2"

os.makedirs(OUT, exist_ok=True)
nb = json.load(open(SRC, encoding="utf-8"))

idx = None
for i, c in enumerate(nb["cells"]):
    if c.get("id") == "mt8-final-band":
        idx = i
        break
assert idx is not None, "mt8 cell not found in base"
src = "".join(nb["cells"][idx]["source"]) if isinstance(nb["cells"][idx]["source"], list) else nb["cells"][idx]["source"]

orig = src
src = src.replace("for j in range(1, min(4, len(out))):", "for j in range(1, min(6, len(out))):")
src = src.replace("if dj is not None and dj <= 3.0:", "if dj is not None and dj <= band:")
assert src != orig and "min(6, len(out))" in src and "dj <= band:" in src, "patch failed"
assert '"""MASS-TOP8 v1.0.0' in src  # sanity: still the mt8 cell

nb["cells"][idx]["id"] = "mt8b2-final-band"
nb["cells"][idx]["source"] = src.splitlines(keepends=True)

out_nb = os.path.join(OUT, SRC)
json.dump(nb, open(out_nb, "w", encoding="utf-8"))
meta = json.load(open("kernel-metadata.json", encoding="utf-8"))
meta["id"] = f"prinshudewangan/{SLUG}"
meta["title"] = SLUG
meta["code_file"] = SRC
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)
print(json.dumps({"cells": len(nb["cells"]), "bytes": len(open(out_nb, "rb").read()), "slug": SLUG}))
