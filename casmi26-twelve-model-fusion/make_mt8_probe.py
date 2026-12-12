"""Build the mt8 probe: our 0.532 fork + MASS-TOP8 final stage (minified),
with Figure 1 (pure visualization, SHOW-guarded) removed to fit the 1MiB source cap."""
import json, os

SRC = "casmi26-twelve-model-rank-2-25-fusion.ipynb"
OUT = "probe_mt8"
SLUG = "casmi26-twelve-model-rank-2-25-fusion-mt8"

os.makedirs(OUT, exist_ok=True)
nb = json.load(open(SRC, encoding="utf-8"))

mt8_src = open("mass_top8_cell.min.py", encoding="utf-8").read()

# 1) locate neon17 cell (last list-modifying stage)
idx_neon = None
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if c["cell_type"] == "code" and "NEON17_ON" in src and "_run_neon17_cell39" in src:
        idx_neon = i
assert idx_neon is not None
nxt = nb["cells"][idx_neon + 1]
assert nxt["cell_type"] == "markdown" and "Final checks" in "".join(nxt["source"])

# 2) remove Figure 1 cell (pure viz, SHOW-guarded, no downstream deps)
fig1 = nb["cells"][7]
fs = "".join(fig1["source"]) if isinstance(fig1["source"], list) else fig1["source"]
assert fig1["cell_type"] == "code" and "Figure 1" in fs and "toy_fusion" in fs, "fig1 mismatch"
del nb["cells"][7]
idx_neon -= 1  # shifted

new_cell = {
    "id": "mt8-final-band",
    "cell_type": "code",
    "source": mt8_src,
    "metadata": {},
    "outputs": [],
    "execution_count": None,
}
nb["cells"].insert(idx_neon + 1, new_cell)

out_nb = os.path.join(OUT, SRC)
json.dump(nb, open(out_nb, "w", encoding="utf-8"))

meta = json.load(open("kernel-metadata.json", encoding="utf-8"))
meta["id"] = f"prinshudewangan/{SLUG}"
meta["title"] = SLUG
meta["code_file"] = SRC
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=2)

import json as j2
size = len(open(out_nb, "rb").read())
print(j2.dumps({"cells": len(nb["cells"]), "inserted_after": idx_neon, "bytes_on_disk": size, "slug": SLUG}))
