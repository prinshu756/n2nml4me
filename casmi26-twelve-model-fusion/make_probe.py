"""Create a one-variable probe of the CASMI26 fork notebook.

Usage:
  python make_probe.py <slug_suffix> <json_param_changes>

Examples:
  python make_probe.py wlog28 '{"NEON17_W_LOG": 0.28}'
  python make_probe.py c2b '{"C2_ARM": \"'b'\"}'   -> writes C2_ARM = 'b'
Param values that are strings must be quoted python literals, e.g. "'b'".
"""
import json, re, sys, shutil, os

SRC = "casmi26-twelve-model-rank-2-25-fusion.ipynb"

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    suffix = sys.argv[1]
    changes = {}
    for arg in sys.argv[2:]:
        k, v = arg.split("=", 1)
        vs = v.strip().strip("'\"")     # PowerShell may have stripped quotes
        if vs in ("True", "False", "None"):
            changes[k] = vs
        else:
            try:
                float(vs); changes[k] = vs
            except ValueError:
                changes[k] = repr(vs)   # quote python strings
    out_dir = f"probe_{suffix}"
    os.makedirs(out_dir, exist_ok=True)
    nb = json.load(open(SRC, encoding="utf-8"))
    applied = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        text = "".join(src) if isinstance(src, list) else src
        orig = text
        for key, val in changes.items():
            # match `KEY = <value>` at start of line, replace rhs
            pat = re.compile(rf"(?m)^({re.escape(key)}\s*=\s*)([^\n#]+)")
            if pat.search(text):
                text = pat.sub(lambda m: m.group(1) + repr(val) if not isinstance(val, str) else m.group(1) + val, text)
                applied.append(f"cell {i}: {key}")
        if text != orig:
            cell["source"] = text.splitlines(keepends=True)
    if len(applied) != len(changes):
        print(f"WARN: applied {applied} of {list(changes)}")
    slug = f"casmi26-twelve-model-rank-2-25-fusion-{suffix}"
    meta = json.load(open("kernel-metadata.json", encoding="utf-8"))
    meta["id"] = f"prinshudewangan/{slug}"
    meta["title"] = slug
    meta["code_file"] = SRC
    json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
    shutil.copyfile(SRC, os.path.join(out_dir, SRC))
    # apply changes to the copy
    p = os.path.join(out_dir, SRC)
    nb = json.load(open(p, encoding="utf-8"))
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        text = "".join(src) if isinstance(src, list) else src
        orig = text
        for key, val in changes.items():
            pat = re.compile(rf"(?m)^({re.escape(key)}\s*=\s*)([^\n#]+)")
            def _sub(m):
                return m.group(1) + (val if isinstance(val, str) else repr(val))
            text = pat.sub(_sub, text)
        if text != orig:
            cell["source"] = text.splitlines(keepends=True)
    json.dump(nb, open(p, "w", encoding="utf-8"))
    print(json.dumps({"slug": slug, "dir": out_dir, "applied": applied}))

if __name__ == "__main__":
    main()
