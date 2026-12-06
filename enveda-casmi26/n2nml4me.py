# %% [markdown]
# # Enveda CASMI26 Molecule ID - Mass Spectra
# # Baseline: Spectrum -> Molecular Fingerprint -> Nearest-Neighbor SMILES Retrieval
# # Runs on Kaggle GPU (device=-1 => all GPUs), falls back to TPU then CPU.
# # Pushes code to https://github.com/prinshu756/n2nml4me from the Kaggle kernel.

# %% [markdown]
# ## 1. Accelerator setup (GPU device=-1 all, TPU fallback, CPU)

import os
import sys
import json
import subprocess
import math
import glob
import shutil
import ast

print("Python:", sys.version)
print("CWD:", os.getcwd())

ACCELERATOR = None
DEVICE = None
USE_CUDA = False
USE_TPU = False
NUM_GPUS = 0

def detect_accelerator():
    global ACCELERATOR, DEVICE, USE_CUDA, USE_TPU, NUM_GPUS
    # Kaggle GPU: device=-1 means use all available CUDA devices.
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and "GPU" in result.stdout:
            gpus = [l for l in result.stdout.strip().splitlines() if "GPU" in l]
            NUM_GPUS = len(gpus)
            USE_CUDA = True
            ACCELERATOR = "cuda"
            DEVICE = -1  # use all available GPUs
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(NUM_GPUS))
            print(f"[ACCEL] GPU detected: {NUM_GPUS} GPU(s). device=-1 => using all GPUs.")
            for g in gpus:
                print("   ", g)
            return
    except Exception as e:
        print("[ACCEL] nvidia-smi not available:", e)

    # Try TPU
    try:
        import tensorflow as tf  # noqa: F401
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver.connect()  # noqa: F401
        USE_TPU = True
        ACCELERATOR = "tpu"
        DEVICE = "tpu"
        print("[ACCEL] TPU detected.")
        return
    except Exception as e:
        print("[ACCEL] TPU not available:", e)

    ACCELERATOR = "cpu"
    DEVICE = "cpu"
    print("[ACCEL] No GPU/TPU available -> CPU.")

detect_accelerator()

# %% [markdown]
# ## 2. Install dependencies

# %%
def pip_install(packages):
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + packages
    print("Installing:", packages)
    subprocess.run(cmd, check=True)

pip_install(["rdkit", "torch", "torchvision", "tqdm", "numpy", "pandas", "scikit-learn"])
print("Deps installed.")

# %% [markdown]
# ## 3. Load competition data

# %%
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

INPUT = "/kaggle/input/enveda-casmi26-molecule-id-mass-spectra"
if not os.path.isdir(INPUT):
    cands = [d for d in glob.glob("/kaggle/input/*") if "enveda" in d.lower()]
    INPUT = cands[0] if cands else "/kaggle/input"
print("INPUT dir:", INPUT)
print(os.listdir(INPUT))

TRAIN_PATH = os.path.join(INPUT, "train.parquet")
TEST_PATH = os.path.join(INPUT, "test.parquet")
SAMPLE_PATH = os.path.join(INPUT, "sample_submission.csv")

train = pd.read_parquet(TRAIN_PATH)
test = pd.read_parquet(TEST_PATH)
sample = pd.read_csv(SAMPLE_PATH)

print("Train:", train.shape)
print("Test :", test.shape)
print("Sample:", sample.shape)
print("Train cols:", list(train.columns))
print("Test cols :", list(test.columns))

# %% [markdown]
# ## 4. Spectrum featurization (fixed m/z histogram + metadata)

# %%
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import torch
import torch.nn as nn
import torch.nn.functional as F

MZ_MIN, MZ_MAX, BIN_WIDTH = 50.0, 1500.0, 1.0
MZ_BINS = np.arange(MZ_MIN, MZ_MAX + BIN_WIDTH, BIN_WIDTH)
N_MZ_BINS = len(MZ_BINS) - 1
print("m/z bins:", N_MZ_BINS)

ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+Cl]-", "[M]+", "unknown"]
ION_MODES = ["positive", "negative", "unknown"]
INSTRUMENTS = ["unknown", "Orbitrap", "QTOF", "ion trap", "FTICR"]

def cat_encode(val, vocab):
    v = str(val) if val is not None and pd.notna(val) else "unknown"
    mapping = {x: i for i, x in enumerate(vocab)}
    return float(mapping.get(v, mapping.get("unknown", 0)))

def parse_list(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return []

def spectrum_to_features(row):
    mzs = parse_list(row.get("ms2_mzs", []))
    ints = parse_list(row.get("ms2_normalized_intensities", []))
    vec = np.zeros(N_MZ_BINS, dtype=np.float32)
    if len(mzs) > 0 and len(ints) > 0:
        mzs = np.asarray(mzs, dtype=np.float32)
        ints = np.asarray(ints, dtype=np.float32)
        mask = (mzs >= MZ_MIN) & (mzs <= MZ_MAX) & np.isfinite(mzs) & np.isfinite(ints)
        mzs = mzs[mask]; ints = ints[mask]
        if len(mzs) > 0:
            idx = ((mzs - MZ_MIN) / BIN_WIDTH).astype(int)
            idx = np.clip(idx, 0, N_MZ_BINS - 1)
            np.add.at(vec, idx, ints)
    tot = vec.sum()
    if tot > 0:
        vec = vec / tot
    pmz = row.get("precursor_mz", np.nan)
    pmz = float(pmz) if pmz is not None and pd.notna(pmz) else 0.0
    num_peaks = row.get("num_peaks", 0)
    num_peaks = float(num_peaks) if pd.notna(num_peaks) else 0.0
    bpi = row.get("base_peak_intensity", 0.0)
    bpi = float(bpi) if pd.notna(bpi) else 0.0
    meta = np.array([
        pmz / 1000.0,
        num_peaks / 1000.0,
        bpi,
        cat_encode(row.get("adduct", "unknown"), ADDUCTS) / max(1, len(ADDUCTS)),
        cat_encode(row.get("ionization_mode", "unknown"), ION_MODES) / max(1, len(ION_MODES)),
        cat_encode(row.get("instrument_type", "unknown"), INSTRUMENTS) / max(1, len(INSTRUMENTS)),
    ], dtype=np.float32)
    return np.concatenate([vec, meta])

N_FEAT = N_MZ_BINS + 6
print("Feature dim:", N_FEAT)

# %% [markdown]
# ## 5. Stream-accumulate train features per molecule + molecule fingerprints

# %%
unique_smiles = train["normalized_smiles"].astype(str).fillna("").values
smiles_to_molid = {}
uniq = []
for s in unique_smiles:
    if s not in smiles_to_molid:
        smiles_to_molid[s] = len(uniq)
        uniq.append(s)
unique_smiles = np.array(uniq, dtype=object)
N_MOLS = len(unique_smiles)
print("Unique train molecules:", N_MOLS)

mol_X = np.zeros((N_MOLS, N_FEAT), dtype=np.float32)
mol_count = np.zeros(N_MOLS, dtype=np.float32)
train_y_mol = np.empty(len(train), dtype=np.int64)

print("Streaming train spectra into per-molecule features...")
for i in tqdm(range(len(train)), desc="featurize"):
    row = train.iloc[i]
    smi = row["normalized_smiles"]
    if isinstance(smi, str) and pd.notna(smi):
        mid = smiles_to_molid.get(smi)
    else:
        mid = None
    if mid is None:
        continue
    train_y_mol[i] = mid
    f = spectrum_to_features(row)
    mol_X[mid] += f
    mol_count[mid] += 1.0

mol_count[mol_count == 0] = 1.0
mol_X = mol_X / mol_count[:, None]
print("Train mol matrix:", mol_X.shape)

def smiles_to_fp(smiles):
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return np.zeros(2048, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        arr = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return np.zeros(2048, dtype=np.float32)

print("Computing molecule fingerprints (may take a while)...")
mol_fp = np.zeros((N_MOLS, 2048), dtype=np.float32)
for i in tqdm(range(N_MOLS), desc="fingerprints"):
    mol_fp[i] = smiles_to_fp(unique_smiles[i])
print("Fingerprint matrix:", mol_fp.shape)

WORK = "/kaggle/working"
os.makedirs(WORK, exist_ok=True)
np.save(os.path.join(WORK, "mol_X.npy"), mol_X)
np.save(os.path.join(WORK, "mol_fp.npy"), mol_fp)
np.save(os.path.join(WORK, "unique_smiles.npy"), unique_smiles, allow_pickle=True)
print("Saved train artifacts to", WORK)

# %% [markdown]
# ## 6. Model: MLP spectrum->fingerprint bits, train on Kaggle GPU (device=-1 all GPUs)

# %%
class SpectraToFP(nn.Module):
    def __init__(self, n_feat, n_out=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, n_out),
        )
    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if (USE_CUDA and torch.cuda.is_available()) else "cpu")
print("Torch device:", device, "| CUDA available:", torch.cuda.is_available(), "| GPU count:", torch.cuda.device_count())
if USE_CUDA and torch.cuda.device_count() > 1:
    print("Using DataParallel over all GPUs (device=-1 equivalent)")

model = SpectraToFP(N_FEAT, 2048)
if USE_CUDA and torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model = model.to(device)

# Train on per-molecule data (277k examples)
ds_X = torch.tensor(mol_X, dtype=torch.float32)
ds_y = torch.tensor(mol_fp, dtype=torch.float32)
ds = torch.utils.data.TensorDataset(ds_X, ds_y)
loader = torch.utils.data.DataLoader(ds, batch_size=1024, shuffle=True,
                                     num_workers=4, pin_memory=USE_CUDA)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

EPOCHS = 3
model.train()
for ep in range(EPOCHS):
    total_loss = 0.0
    n = 0
    for xb, yb in tqdm(loader, desc=f"epoch {ep+1}/{EPOCHS}"):
        xb = xb.to(device, non_blocking=USE_CUDA)
        yb = yb.to(device, non_blocking=USE_CUDA)
        opt.zero_grad()
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    print(f"Epoch {ep+1}: loss={total_loss/n:.4f}")

state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
torch.save(state, os.path.join(WORK, "model.pt"))
print("Model saved to", os.path.join(WORK, "model.pt"))

# %% [markdown]
# ## 7. Inference: test molecules -> predicted fingerprint -> nearest train molecule -> SMILES

# %%
model.eval()
train_fp_tensor = mol_fp  # numpy (N_MOLS, 2048)

test_mol_ids = test["molecule_id"].astype(str).unique()
print("Test molecules:", len(test_mol_ids))

# Featurize all test spectra
test_X_list = []
for i in tqdm(range(len(test)), desc="test featurize"):
    test_X_list.append(spectrum_to_features(test.iloc[i]))
test_X = np.stack(test_X_list).astype(np.float32)
test_X_t = torch.tensor(test_X, dtype=torch.float32).to(device)
test_prob = []
bs = 1024
with torch.no_grad():
    for s in range(0, len(test_X_t), bs):
        test_prob.append(torch.sigmoid(model(test_X_t[s:s+bs])).cpu())
test_prob = torch.cat(test_prob, dim=0).numpy()  # (len(test), 2048)

# Aggregate per molecule: mean probability vector -> bits
mol_pred_bits = {}
for mid in test_mol_ids:
    mask = test["molecule_id"].astype(str).values == mid
    probs = test_prob[mask]
    mean_prob = probs.mean(axis=0)
    mol_pred_bits[mid] = (mean_prob > 0.5).astype(np.float32)

def tanimoto_best(query_bits, train_fp):
    q = query_bits > 0.5
    qsum = int(q.sum())
    best_sim = -1.0
    best_idx = -1
    for s in range(0, len(train_fp), 50000):
        t = train_fp[s:s+50000] > 0.5
        tsum = t.sum(axis=1)
        inter = (t & q[None, :]).sum(axis=1)
        union = qsum + tsum - inter
        sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        j = int(np.argmax(sim))
        if sim[j] > best_sim:
            best_sim = float(sim[j])
            best_idx = s + j
    return best_idx, best_sim

submission_rows = []
for mid in test_mol_ids:
    bits = mol_pred_bits[mid]
    idx, sim = tanimoto_best(bits, mol_fp)
    smi = unique_smiles[idx] if 0 <= idx < N_MOLS else ""
    submission_rows.append({"molecule_id": mid, "smiles": smi})

sub = pd.DataFrame(submission_rows)[["molecule_id", "smiles"]]
sub_map = sub.set_index("molecule_id")["smiles"].to_dict()
final = pd.DataFrame({"molecule_id": sample["molecule_id"].astype(str)})
final["smiles"] = final["molecule_id"].map(sub_map).fillna("")
SUB_PATH = os.path.join(WORK, "submission.csv")
final.to_csv(SUB_PATH, index=False)
print("Final submission:", final.shape, "| Empty smiles:", int((final["smiles"] == "").sum()))
print(final.head(10))

# %% [markdown]
# ## 8. Submit to Kaggle leaderboard + push code to GitHub

# %%
print("Submitting to Kaggle leaderboard...")
res = subprocess.run(["kaggle", "competitions", "submit",
                      "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                      "-f", SUB_PATH,
                      "-m", "Baseline spectrum->fingerprint retrieval"],
                     capture_output=True, text=True)
print(res.stdout)
print(res.stderr)

# Write the notebook code to a file for the GitHub push
CODE_PATH = os.path.join(WORK, "n2nml4me.py")
with open(__file__ if "__file__" in dir() else os.path.join(WORK, "n2nml4me.py"), "r") as f:
    code = f.read()
with open(CODE_PATH, "w") as f:
    f.write(code)

GITHUB_REPO = "https://github.com/prinshu756/n2nml4me.git"
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")

push_script = r"""set -e
cd /kaggle/working
rm -rf n2nml4me_repo
git clone --depth 1 https://github.com/prinshu756/n2nml4me.git n2nml4me_repo
cp n2nml4me.py submission.csv n2nml4me_repo/
cd n2nml4me_repo
git config user.email "prinshudewangan6@gmail.com"
git config user.name "prinshu756"
git add n2nml4me.py submission.csv
git -c "http.extraheader=Authorization: Bearer TOKEN" commit -m "Kaggle baseline: spectrum->fingerprint retrieval" || true
git -c "http.extraheader=Authorization: Bearer TOKEN" push origin HEAD:master || true
"""
push_script = push_script.replace("TOKEN", GITHUB_TOKEN)
PS_PATH = os.path.join(WORK, "push.sh")
with open(PS_PATH, "w") as f:
    f.write(push_script)
os.chmod(PS_PATH, 0o755)

if GITHUB_TOKEN:
    pres = subprocess.run(["bash", PS_PATH], capture_output=True, text=True)
    print("PUSH STDOUT:\n", pres.stdout)
    print("PUSH STDERR:\n", pres.stderr)
else:
    print("GITHUB_TOKEN not set; skipping GitHub push. Add GITHUB_TOKEN as a Kaggle secret to enable.")

print("DONE.")
