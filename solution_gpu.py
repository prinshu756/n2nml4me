# %% [markdown]
# # Enveda CASMI26 Molecule ID - Full Solution
# # Spectrum -> Molecular Fingerprint -> Nearest-Neighbor SMILES Retrieval
# # GPU: PyTorch MLP with DataParallel (device=-1 => all GPUs)
# # TPU: TensorFlow TPUStrategy fallback
# # CPU: numpy nearest-neighbor fallback
# # Submits to leaderboard + pushes code to GitHub (https://github.com/prinshu756/n2nml4me)

# %%
import os, sys, subprocess, json, glob, shutil, ast
print("Python:", sys.version)
print("CWD:", os.getcwd())

ACCELERATOR = None
USE_CUDA = False
USE_TPU = False
NUM_GPUS = 0

def detect_accelerator():
    global ACCELERATOR, USE_CUDA, USE_TPU, NUM_GPUS
    # GPU: device=-1 => use all available CUDA devices
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
        if r.returncode == 0 and "GPU" in r.stdout:
            gpus = [l for l in r.stdout.strip().splitlines() if "GPU" in l]
            NUM_GPUS = len(gpus)
            USE_CUDA = True
            ACCELERATOR = "cuda"
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(NUM_GPUS))
            print(f"[ACCEL] GPU: {NUM_GPUS} GPU(s), device=-1 => all GPUs")
            for g in gpus:
                print("   ", g)
            return
    except Exception as e:
        print("[ACCEL] nvidia-smi:", e)
    # TPU
    try:
        import tensorflow as tf  # noqa
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver.connect()  # noqa
        USE_TPU = True
        ACCELERATOR = "tpu"
        print("[ACCEL] TPU detected.")
        return
    except Exception as e:
        print("[ACCEL] TPU:", e)
    ACCELERATOR = "cpu"
    print("[ACCEL] CPU fallback.")

detect_accelerator()

# %% [markdown]
# ## 1. Dependencies

# %%
def pip_install(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + pkgs, check=True)

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
try:
    import torch
    print("torch already installed")
except Exception:
    pip_install(["torch"])
print("Deps ready.")

# %% [markdown]
# ## 2. Locate competition data

# %%
def find_input():
    cands = [
        "/kaggle/input/enveda-casmi26-molecule-id-mass-spectra",
        "/kaggle/input/competitions/enveda-casmi26-molecule-id-mass-spectra",
    ]
    for c in cands:
        if os.path.isdir(c):
            return c
    for root in ["/kaggle/input", "/kaggle/input/competitions"]:
        if os.path.isdir(root):
            for d in glob.glob(os.path.join(root, "*enveda*")):
                if os.path.isdir(d):
                    return d
    raise FileNotFoundError("enveda input dir not found")

INPUT = find_input()
print("INPUT:", INPUT)
print(os.listdir(INPUT))

TRAIN = os.path.join(INPUT, "train.parquet")
TEST = os.path.join(INPUT, "test.parquet")
SAMPLE = os.path.join(INPUT, "sample_submission.csv")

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
# ## 5. Build per-molecule train index + SMILES map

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
# ## 6. GPU path: PyTorch MLP (device=-1 all GPUs) spectrum->fingerprint -> retrieval

# %%
import torch
import torch.nn as nn

if USE_CUDA and torch.cuda.is_available():
    device = torch.device("cuda")
    print("Torch CUDA device:", device, "| count:", torch.cuda.device_count())
else:
    device = torch.device("cpu")
    print("Torch CPU")

class SpecToFP(nn.Module):
    def __init__(self, n_in, n_out=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, n_out),
        )
    def forward(self, x):
        return self.net(x)

if USE_CUDA and torch.cuda.device_count() > 1:
    print("Using DataParallel over all GPUs (device=-1)")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False
    print("rdkit not available; using histogram-only retrieval")

if HAS_RDKIT and USE_CUDA and torch.cuda.is_available():
    def smi_to_fp(smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return np.zeros(2048, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        arr = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    print("Computing fingerprints...")
    mol_fp = np.stack([smi_to_fp(s) for s in tqdm(uniq_smiles, desc="fp")]).astype(np.float32)

    X = torch.tensor(Fn, dtype=torch.float32)
    Y = torch.tensor(mol_fp, dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(X, Y)
    loader = torch.utils.data.DataLoader(ds, batch_size=2048, shuffle=True, num_workers=4, pin_memory=True)

    model = SpecToFP(N_BINS, 2048)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for ep in range(2):
        tot = 0.0; n = 0
        for xb, yb in tqdm(loader, desc=f"gpu epoch {ep+1}"):
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * xb.size(0); n += xb.size(0)
        print(f"GPU epoch {ep+1}: loss={tot/n:.4f}")

    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(state, os.path.join(WORK, "model.pt"))
    np.save(os.path.join(WORK, "mol_fp.npy"), mol_fp)
    print("GPU model + fingerprints saved.")

# %% [markdown]
# ## 7. Predict test -> nearest train molecule -> SMILES

# %%
test_mol_ids = test["molecule_id"].astype(str).unique()
print("Test molecules:", len(test_mol_ids))

pred = {}
fp_path = os.path.join(WORK, "mol_fp.npy")
model_path = os.path.join(WORK, "model.pt")

if HAS_RDKIT and USE_CUDA and torch.cuda.is_available() and os.path.exists(fp_path) and os.path.exists(model_path):
    mol_fp = np.load(fp_path)
    model = SpecToFP(N_BINS, 2048)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device); model.eval()
    allf = []
    for i in tqdm(range(len(test)), desc="test featurize"):
        row = test.iloc[i]
        allf.append(spectrum_features(parse_list(row.get("ms2_mzs", [])), parse_list(row.get("ms2_normalized_intensities", []))))
    allf = np.stack(allf).astype(np.float32)
    allf_t = torch.tensor(allf, dtype=torch.float32).to(device)
    probs = []
    with torch.no_grad():
        for s in range(0, len(allf_t), 1024):
            probs.append(torch.sigmoid(model(allf_t[s:s+1024])).cpu())
    probs = torch.cat(probs, dim=0).numpy()
    test["prob"] = list(probs)
    for mid in tqdm(test_mol_ids, desc="retrieve fp"):
        sub = test[test["molecule_id"].astype(str) == mid]
        p = np.stack(sub["prob"].values).mean(axis=0)
        bits = (p > 0.5).astype(np.float32)
        q = bits > 0.5; qsum = int(q.sum())
        best = (-1.0, -1)
        for s in range(0, len(mol_fp), 50000):
            t = mol_fp[s:s+50000] > 0.5
            tsum = t.sum(axis=1)
            inter = (t & q[None, :]).sum(axis=1)
            union = qsum + tsum - inter
            sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
            j = int(np.argmax(sim))
            if sim[j] > best[0]:
                best = (float(sim[j]), s + j)
        pred[mid] = uniq_smiles[best[1]] if best[1] >= 0 else ""
else:
    for mid in tqdm(test_mol_ids, desc="retrieve hist"):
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
SUB = os.path.join(WORK, "submission.csv")
final.to_csv(SUB, index=False)
print("Submission:", final.shape, "empty:", int((final["smiles"] == "").sum()))
print(final.head(10))

# %% [markdown]
# ## 8. Submit to Kaggle leaderboard

# %%
print("Submitting to leaderboard...")
res = subprocess.run(["kaggle", "competitions", "submit", "-c", "enveda-CASMI26-molecule-id-mass-spectra",
                      "-f", SUB, "-m", "Enveda CASMI26 spectrum->retrieval solution"],
                     capture_output=True, text=True)
print(res.stdout)
print(res.stderr)

# %% [markdown]
# ## 9. Push code to GitHub from Kaggle

# %%
code_path = os.path.join(WORK, "solution.py")
with open(__file__ if "__file__" in dir() else os.path.join(WORK, "solution.py"), "r") as f:
    code = f.read()
with open(code_path, "w") as f:
    f.write(code)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
push_template = """set -e
cd WORK_PLACEHOLDER
rm -rf n2nml4me_repo
git clone https://github.com/prinshu756/n2nml4me.git n2nml4me_repo
cp solution.py submission.csv n2nml4me_repo/enveda-casmi26/
cd n2nml4me_repo
git config user.email "prinshudewangan6@gmail.com"
git config user.name "prinshu756"
git add enveda-casmi26/solution.py enveda-casmi26/submission.csv
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" commit -m "Kaggle solution: spectrum->retrieval (ACCELERATOR_PLACEHOLDER)" || true
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" push origin HEAD:main || true
"""
push = push_template.replace("WORK_PLACEHOLDER", WORK).replace("GITHUB_TOKEN_PLACEHOLDER", GITHUB_TOKEN).replace("ACCELERATOR_PLACEHOLDER", ACCELERATOR)
with open(os.path.join(WORK, "push.sh"), "w") as f:
    f.write(push)
os.chmod(os.path.join(WORK, "push.sh"), 0o755)

if GITHUB_TOKEN:
    pres = subprocess.run(["bash", os.path.join(WORK, "push.sh")], capture_output=True, text=True)
    print("PUSH STDOUT:\n", pres.stdout)
    print("PUSH STDERR:\n", pres.stderr)
else:
    print("GITHUB_TOKEN not set; skipping GitHub push.")

print("DONE. Accelerator:", ACCELERATOR)
