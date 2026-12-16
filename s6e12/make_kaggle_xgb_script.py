from pathlib import Path

src = Path(__file__).resolve().parent
dst = src / "kaggle_xgb_cpu"
dst.mkdir(exist_ok=True)
helper = (src / "train_struct_lgb.py").read_text(encoding="utf-8")
helper = helper[:helper.index("def rank01")]
helper = helper.replace("from __future__ import annotations\n", "")
helper = "\n".join(line for line in helper.splitlines() if "OUT.mkdir(parents=True, exist_ok=True)" not in line) + "\n"
xgb_code = (src / "train_xgb_te10.py").read_text(encoding="utf-8")
xgb_code = xgb_code.replace("from __future__ import annotations\n", "")
xgb_code = xgb_code.replace("from train_struct_lgb import DATA, add_unsupervised_features, build_keys, add_target_encodings", "")
old = 'ROOT = Path(__file__).resolve().parent\nOUT = ROOT / "artifacts" / "xgb_te10"'
new = ('ROOT = Path("/kaggle/working")\n'
       'OUT = ROOT / "xgb_te10"\n'
       'DATA = next(p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv") if "playground-series-s6e12" in str(p).lower())')
assert old in xgb_code
xgb_code = xgb_code.replace(old, new)
header = ('import subprocess\n'
          'import sys\n'
          'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "xgboost==3.3.0", "lightgbm"])\n\n')
(dst / "train_xgb_cpu.py").write_text(header + helper + "\n\n" + xgb_code, encoding="utf-8")
text = (dst / "train_xgb_cpu.py").read_text(encoding="utf-8")
print("lines", len(text.splitlines()))
print("data_override", "DATA = next" in text)
print("import_removed", "from train_struct_lgb" not in text)
