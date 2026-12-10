# %% [markdown]
# # Enveda CASMI26 - Final Solution (CPU)
# # Spectrum nearest-neighbor retrieval -> SMILES submission
# # CPU-only, no GPU/TPU

# %%
import os, sys, subprocess, json, glob, shutil, ast
print("Python:", sys.version)
print("CWD:", os.getcwd())

# %% [markdown]
# ## 1. Install deps

# %%
def pip_install(pkgs):
    print("Installing:", pkgs)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + pkgs, capture_output=True, text=True, timeout=300)
    print("Return code:", r.returncode)
    if r.returncode != 0:
        print("STDERR:", r.stderr[-500:] if r.stderr else "none")

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
print("Deps ready.")

# %% [markdown]
# ## 2. Download competition data via Kaggle API

# %%
def download_data():
    data_dir = "/kaggle/working/enveda-data"
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train.parquet")
    if os.path.exists(train_path):
        print("Data already exists at", data_dir)
        return data_dir
    print("Downloading competition data...")
    res = subprocess.run(["kaggle", "competitions", "download",
                          "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                          "-p", data_dir],
                         capture_output=True, text=True, timeout=600)
    print("Download STDOUT:", res.stdout[-500:] if res.stdout else "none")
    print("Download STDERR:", res.stderr[-500:] if res.stderr else "none")
    print("Return code:", res.returncode)
    import zipfile
    for f in os.listdir(data_dir):
        if f.endswith(".zip"):
            zf = os.path.join(data_dir, f)
            print("Extracting", zf)
            with zipfile.ZipFile(zf, "r") as zip_ref:
                zip_ref.extractall(data_dir)
            os.remove(zf)
    return data_dir

DATA_DIR = download_data()
TRAIN = os.path.join(DATA_DIR, "train.parquet")
TEST = os.path.join(DATA_DIR, "test.parquet")
SAMPLE = os.path.join(DATA_DIR, "sample_submission.csv")
print("TRAIN exists:", os.path.exists(TRAIN))
print("TEST exists:", os.path.exists(TEST))
print("SAMPLE exists:", os.path.exists(SAMPLE))

# %% [markdown]
# ## 3. Load data

# %%
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

train = pd.read_parquet(TRAIN)
test = pd.read_parquet(TEST)
sample = pd.read_csv(SAMPLE)
print("Train:", train.shape, "Test:", test.shape, "Sample:", sample.shape)

# %% [markdown]
# ## 4. Spectrum featurization (binned m/z histogram)

# %%
MZ_MIN, MZ_MAX, BIN_WIDTH = 50.0, 1500.0, 2.0
N_BINS = int((MZ_MAX - MZ_MIN) / BIN_WIDTH)

def parse_list(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return []

def spectrum_features(mzs, ints):
    vec = np.zeros(N_BINS, dtype=np.float32)
    if len(mzs) and len(ints):
        mzs = np.asarray(mzs, dtype=np.float32)
        ints = np.asarray(ints, dtype=np.float32)
        mask = (mzs >= MZ_MIN) & (mzs <= MZ_MAX) & np.isfinite(mzs) & np.isfinite(ints)
        mzs = mzs[mask]; ints = ints[mask]
        if len(mzs):
            idx = ((mzs - MZ_MIN) / BIN_WIDTH).astype(int)
            idx = np.clip(idx, 0, N_BINS - 1)
            np.add.at(vec, idx, ints)
    s = vec.sum()
    if s > 0:
        vec /= s
    return vec

# %% [markdown]
# ## 5. Build per-molecule train index

# %%
smiles_to_feat = {}
smiles_count = {}
print("Aggregating train spectra per molecule...")
for i in tqdm(range(len(train)), desc="train"):
    row = train.iloc[i]
    smi = row["normalized_smiles"]
    if not isinstance(smi, str) or not smi:
        continue
    f = spectrum_features(parse_list(row.get("ms2_mzs", [])), parse_list(row.get("ms2_normalized_intensities", [])))
    if smi in smiles_to_feat:
        smiles_to_feat[smi] += f
        smiles_count[smi] += 1.0
    else:
        smiles_to_feat[smi] = f.copy()
        smiles_count[smi] = 1.0

uniq_smiles = list(smiles_to_feat.keys())
F = np.stack([smiles_to_feat[s] / smiles_count[s] for s in uniq_smiles]).astype(np.float32)
Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
print("Train molecule index:", Fn.shape, "unique SMILES:", len(uniq_smiles))

WORK = "/kaggle/working"
os.makedirs(WORK, exist_ok=True)
np.save(os.path.join(WORK, "train_fn.npy"), Fn)
np.save(os.path.join(WORK, "uniq_smiles.npy"), np.array(uniq_smiles, dtype=object), allow_pickle=True)

# %% [markdown]
# ## 6. Predict test

# %%
test_mol_ids = test["molecule_id"].astype(str).unique()
print("Test molecules:", len(test_mol_ids))

pred = {}
for mid in tqdm(test_mol_ids, desc="retrieve"):
    sub = test[test["molecule_id"].astype(str) == mid]
    vecs = [spectrum_features(parse_list(r.get("ms2_mzs", [])), parse_list(r.get("ms2_normalized_intensities", []))) for _, r in sub.iterrows()]
    v = np.mean(np.stack(vecs), axis=0).astype(np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    sims = Fn @ v
    pred[mid] = uniq_smiles[int(np.argmax(sims))]

# %% [markdown]
# ## 7. Build submission

# %%
final = pd.DataFrame({"molecule_id": sample["molecule_id"].astype(str)})
final["smiles"] = final["molecule_id"].map(pred).fillna("")
SUB = os.path.join(WORK, "submission.csv")
final.to_csv(SUB, index=False)
print("Submission:", final.shape, "empty:", int((final["smiles"] == "").sum()))
print(final.head(10))

# %% [markdown]
# ## 8. Submit to Kaggle leaderboard (non-fatal)

# %%
import time
print("Submitting to leaderboard...")
try:
    for attempt in range(3):
        res = subprocess.run(["kaggle", "competitions", "submit",
                              "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                              "-f", SUB,
                              "-m", "CPU nearest-neighbor solution attempt " + str(attempt+1)],
                             capture_output=True, text=True, timeout=120)
        print(f"Attempt {attempt+1} STDOUT:", res.stdout[-500:] if res.stdout else "none")
        print(f"Attempt {attempt+1} STDERR:", res.stderr[-500:] if res.stderr else "none")
        if res.returncode == 0:
            print("Submission successful!")
            break
        time.sleep(5)
except Exception as e:
    print("Submit failed:", str(e)[:200])

# %% [markdown]
# ## 9. Push code to GitHub (non-fatal)

# %%
WORK = "/kaggle/working"
CODE_PATH = os.path.join(WORK, "solution_robust_fixed_v3.py")
with open(CODE_PATH, "w") as f:
    f.write("")  # Will be overwritten below

# Read the current notebook source
import json
nb_path = os.path.join(WORK, "__notebook__.ipynb")
try:
    with open(nb_path, "r") as f:
        nb = json.load(f)
    # Extract source from cells
    code_parts = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            code_parts.append(source)
    code = "\n".join(code_parts)
except Exception as e:
    print("Could not read notebook source:", e)
    code = ""

with open(os.path.join(WORK, "solution_robust_fixed_v3.py"), "w") as f:
    f.write(code)
print("Code saved to:", os.path.join(WORK, "solution_robust_fixed_v2.py"), "exists:", os.path.exists(os.path.join(WORK, "solution_robust_fixed_v2.py")))

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
if GITHUB_TOKEN:
    push_template = """set -e
cd WORK_PLACEHOLDER
rm -rf n2nml4me_repo
git clone https://github.com/prinshu756/n2nml4me.git n2nml4me_repo
cp solution_robust_fixed_v3.py submission.csv n2nml4me_repo/enveda-casmi26/
cd n2nml4me_repo
git config user.email "prinshudewangan6@gmail.com"
git config user.name "prinshu756"
git add enveda-casmi26/solution_robust_fixed_v3.py enveda-casmi26/submission.csv
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" commit -m "Kaggle CPU solution: nearest-neighbor retrieval" || true
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" push origin HEAD:main || true
"""
    push = push_template.replace("WORK_PLACEHOLDER", WORK).replace("GITHUB_TOKEN_PLACEHOLDER", GITHUB_TOKEN)
    with open(os.path.join(WORK, "push.sh"), "w") as f:
        f.write(push)
    os.chmod(os.path.join(WORK, "push.sh"), 0o755)
    pres = subprocess.run(["bash", os.path.join(WORK, "push.sh")], capture_output=True, text=True, timeout=120)
    print("PUSH STDOUT:", pres.stdout[-500:] if pres.stdout else "none")
    print("PUSH STDERR:", pres.stderr[-500:] if pres.stderr else "none")
else:
    print("GITHUB_TOKEN not set; skipping GitHub push.")

print("DONE.")
