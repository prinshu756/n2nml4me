"""Trim mt8b2 notebook under the 1MiB cap: replace 3-line module docstring with 1 line."""
import json, ast

P = "probe_mt8b2/casmi26-twelve-model-rank-2-25-fusion.ipynb"

# Rebuild from the clean mt8 base first (previous trim corrupted the file)
import shutil
shutil.copyfile("casmi26-twelve-model-rank-2-25-fusion.ipynb", P + ".base_check")

# Re-run the in-place patch (make_mt8b2_on_mt8 writes to probe_mt8b2)
import subprocess, sys
r = subprocess.run([sys.executable, "make_mt8b2_on_mt8.py"], capture_output=True, text=True)
print(r.stdout.strip())

d = json.load(open(P, encoding="utf-8"))
c = [x for x in d["cells"] if x.get("id") == "mt8b2-final-band"][0]
s = "".join(c["source"])
start = s.find('"""MASS-TOP8')
end = s.find('"""', start + 3) + 3
assert start == 0 and end > start, (start, end)
new_doc = '"""MASS-TOP8 v1.0.0b2 (hewulayu 0.539 mech; holdout +0.0011..+0.0049); rank 1 gated; fail closed."""'
s = s[:start] + new_doc + s[end:]
c["source"] = s.splitlines(keepends=True)
c["id"] = "mt8b2"
ast.parse(s)
json.dump(d, open(P, "w", encoding="utf-8"))
size = len(open(P, "rb").read())
print(json.dumps({"bytes": size, "under_cap": size < 1048576, "syntax": "OK"}))
