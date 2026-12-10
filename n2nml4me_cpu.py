# %% [markdown]
# # Enveda CASMI26 Molecule ID - CPU Fallback Baseline
# # Spectrum nearest-neighbor retrieval -> SMILES submission
# # Runs on Kaggle CPU (no GPU/TPU available).

# %%
import os, sys, subprocess, json, glob, shutil, ast
print("Python:", sys.version)
print("CWD:", os.getcwd())
print("FILES:", glob.glob("/kaggle/input/*")[:5])

# %% [markdown]
# ## 1. Install deps

# %%
def pip_install(packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + packages, check=True)

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
print("Deps installed.")

# %% [markdown]
# ## 2. Load data

# %%
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

INPUT = "/kaggle/input/enveda-casmi26-molecule-id-mass-spectra"
if not os.path.isdir(INPUT):
    cands = [d for d in glob.glob("/kaggle/input/*") if "enveda" in d.lower()]
    INPUT = cands[0] if cands else "/kaggle/input"
print("INPUT:", INPUT, os.listdir(INPUT))

train = pd.read_parquet(os.path.join(INPUT, "train.parquet"))
test = pd.read_parquet(os.path.join(INPUT, "test.parquet"))
sample = pd.read_csv(os.path.join(INPUT, "sample_submission.csv"))
print("Train:", train.shape, "Test:", test.shape, "Sample:", sample.shape)

# %% [markdown]
# ## 3. Spectrum featurization (binned m/z histogram)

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
# ## 4. Build per-molecule train features + SMILES index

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
# ## 5. Predict test: per-molecule mean spectrum -> nearest train molecule -> SMILES

# %%
test_mol_ids = test["molecule_id"].astype(str).unique()
print("Test molecules:", len(test_mol_ids))

pred = {}
for mid in tqdm(test_mol_ids, desc="test"):
    sub = test[test["molecule_id"].astype(str) == mid]
    vecs = [spectrum_features(parse_list(r.get("ms2_mzs", [])), parse_list(r.get("ms2_normalized_intensities", []))) for _, r in sub.iterrows()]
    v = np.mean(np.stack(vecs), axis=0).astype(np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    sims = Fn @ v
    j = int(np.argmax(sims))
    pred[mid] = uniq_smiles[j]

sub_map = pred
final = pd.DataFrame({"molecule_id": sample["molecule_id"].astype(str)})
final["smiles"] = final["molecule_id"].map(sub_map).fillna("")
SUB_PATH = os.path.join(WORK, "submission.csv")
final.to_csv(SUB_PATH, index=False)
print("Submission:", final.shape, "empty:", int((final["smiles"] == "").sum()))
print(final.head(10))

# %% [markdown]
# ## 6. Submit to Kaggle leaderboard

# %%
print("Submitting to Kaggle...")
res = subprocess.run(["kaggle", "competitions", "submit",
                      "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                      "-f", SUB_PATH,
                      "-m", "CPU fallback spectrum nearest-neighbor baseline"],
                     capture_output=True, text=True)
print(res.stdout)
print(res.stderr)
print("DONE.")
