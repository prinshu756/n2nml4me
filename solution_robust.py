# %% [markdown]
# # Enveda CASMI26 - Robust Solution
# # Spectrum nearest-neighbor retrieval -> SMILES submission
# # GPU/CPU with robust data path detection

# %%
import os, sys, subprocess, json, glob, shutil, ast
print("Python:", sys.version)
print("CWD:", os.getcwd())
print("ENV KAGGLE:", {k:v for k,v in os.environ.items() if 'KAGGLE' in k.upper()})

# %% [markdown]
# ## 1. Install deps

# %%
def pip_install(pkgs):
    print("Installing:", pkgs)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + pkgs, capture_output=True, text=True, timeout=300)
    print("STDOUT:", r.stdout[-500:] if r.stdout else "none")
    print("STDERR:", r.stderr[-500:] if r.stderr else "none")
    print("Return code:", r.returncode)

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
print("Deps ready.")

# %% [markdown]
# ## 2. Find competition data

# %%
def find_input():
    # Try many possible locations
    candidates = [
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra",
        "/kaggle/input/enveda-casmi26-molecule-id-mass-spectra",
        "/kaggle/input/enveda-casmi26-molecule-id-mass-spectra/",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
        "/kaggle/input/competitions/enveda-casmi26-molecule-id-mass-spectra",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/",
        "/kaggle/input/competitions/enveda-casmi26-molecule-id-mass-spectra/",
    ]
    for c in candidates:
        if os.path.exists(c):
            print("FOUND:", c, "dir:", os.path.isdir(c))
            if os.path.isdir(c):
                print("  contents:", os.listdir(c)[:10])
            return c
    # Search broader
    for root in ["/kaggle/input", "/kaggle/input/competitions"]:
        if os.path.exists(root):
            print("Searching:", root)
            for d in glob.glob(os.path.join(root, "*")):
                print("  candidate:", d, "dir:", os.path.isdir(d))
                if os.path.isdir(d) and "enveda" in d.lower():
                    print("    MATCH:", d)
                    return d
    print("ERROR: enveda input dir not found!")
    print("All /kaggle/input entries:", os.listdir("/kaggle/input") if os.path.exists("/kaggle/input") else "N/A")
    if os.path.exists("/kaggle/input/competitions"):
        print("All /kaggle/input/competitions entries:", os.listdir("/kaggle/input/competitions"))
    raise FileNotFoundError("enveda input dir not found")

INPUT = find_input()
print("INPUT:", INPUT)

TRAIN = os.path.join(INPUT, "train.parquet")
TEST = os.path.join(INPUT, "test.parquet")
SAMPLE = os.path.join(INPUT, "sample_submission.csv")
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
print("Train cols:", list(train.columns))
print("Test cols:", list(test.columns))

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
# ## 8. Submit to Kaggle leaderboard

# %%
print("Submitting to leaderboard...")
res = subprocess.run(["kaggle", "competitions", "submit", "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                      "-f", SUB, "-m", "Robust spectrum nearest-neighbor solution"],
                     capture_output=True, text=True, timeout=120)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)

# %% [markdown]
# ## 9. Push code to GitHub

# %%
code_path = os.path.join(WORK, "solution_robust.py")
with open(__file__ if "__file__" in dir() else os.path.join(WORK, "solution_robust.py"), "r") as f:
    code = f.read()
with open(code_path, "w") as f:
    f.write(code)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
push_template = """set -e
cd WORK_PLACEHOLDER
rm -rf n2nml4me_repo
git clone https://github.com/prinshu756/n2nml4me.git n2nml4me_repo
cp solution_robust.py submission.csv n2nml4me_repo/enveda-casmi26/
cd n2nml4me_repo
git config user.email "prinshudewangan6@gmail.com"
git config user.name "prinshu756"
git add enveda-casmi26/solution_robust.py enveda-casmi26/submission.csv
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" commit -m "Kaggle robust solution: nearest-neighbor retrieval" || true
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" push origin HEAD:main || true
"""
push = push_template.replace("WORK_PLACEHOLDER", WORK).replace("GITHUB_TOKEN_PLACEHOLDER", GITHUB_TOKEN)
with open(os.path.join(WORK, "push.sh"), "w") as f:
    f.write(push)
os.chmod(os.path.join(WORK, "push.sh"), 0o755)

if GITHUB_TOKEN:
    pres = subprocess.run(["bash", os.path.join(WORK, "push.sh")], capture_output=True, text=True, timeout=120)
    print("PUSH STDOUT:\n", pres.stdout)
    print("PUSH STDERR:\n", pres.stderr)
else:
    print("GITHUB_TOKEN not set; skipping GitHub push.")

print("DONE.")
