import os, sys, subprocess, json, glob, shutil, ast
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

print("Python:", sys.version)
print("CWD:", os.getcwd())

# Install deps
def pip_install(pkgs):
    print("Installing:", pkgs)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + pkgs, capture_output=True, text=True, timeout=300)
    print("Return code:", r.returncode)
    if r.returncode != 0:
        print("STDERR:", r.stderr[-500:] if r.stderr else "none")

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
print("Deps ready.")

# Download competition data via Kaggle API
data_dir = "/kaggle/working/enveda-data"
os.makedirs(data_dir, exist_ok=True)
train_path = os.path.join(data_dir, "train.parquet")
if os.path.exists(train_path):
    print("Data already exists")
else:
    print("Downloading competition data...")
    res = subprocess.run(["kaggle", "competitions", "download",
                          "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                          "-p", data_dir],
                         capture_output=True, text=True, timeout=600)
    print("Return code:", res.returncode)
    print("STDOUT:", res.stdout[-500:] if res.stdout else "none")
    print("STDERR:", res.stderr[-500:] if res.stderr else "none")
    import zipfile
    for f in os.listdir(data_dir):
        if f.endswith(".zip"):
            zf = os.path.join(data_dir, f)
            with zipfile.ZipFile(zf, "r") as zip_ref:
                zip_ref.extractall(data_dir)
            os.remove(zf)

TRAIN = os.path.join(data_dir, "train.parquet")
TEST = os.path.join(data_dir, "test.parquet")
SAMPLE = os.path.join(data_dir, "sample_submission.csv")
print("INPUT:", data_dir)

train = pd.read_parquet(TRAIN)
test = pd.read_parquet(TEST)
sample = pd.read_csv(SAMPLE)
print("Train:", train.shape, "Test:", test.shape, "Sample:", sample.shape)

# Spectrum featurization (binned m/z histogram)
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

final = pd.DataFrame({"molecule_id": sample["molecule_id"].astype(str)})
final["smiles"] = final["molecule_id"].map(pred).fillna("")
SUB = os.path.join("/kaggle/working", "submission.csv")
final.to_csv(SUB, index=False)
print("Submission:", final.shape, "empty:", int((final["smiles"] == "").sum()))
print(final.head(10))

# Submit via Kaggle API
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
print("API authenticated")
res = api.competition_submit(file_name=SUB,
                              competition="enveda-CASMI26-molecule-id-mass-spectra",
                              message="CPU nearest-neighbor submission v1")
print("SUBMISSION RESULT:", res)
print("DONE.")
