# %% [markdown]
# # Enveda CASMI26 Molecule ID - TPU Solution
# # Spectrum nearest-neighbor retrieval with TensorFlow TPUStrategy
# # Falls back to CPU if no TPU. Submits to leaderboard + pushes to GitHub.

# %%
import os, sys, subprocess, json, glob, shutil, ast
print("Python:", sys.version)
print("CWD:", os.getcwd())

USE_TPU = False
TPU_STRATEGY = None

try:
    import tensorflow as tf
    print("TF:", tf.__version__)
    resolver = tf.distribute.cluster_resolver.TPUClusterResolver.connect()
    tf.config.experimental_connect_to_cluster(resolver)
    tf.tpu.experimental.initialize_tpu_system(resolver)
    TPU_STRATEGY = tf.distribute.TPUStrategy(resolver)
    USE_TPU = True
    print("[ACCEL] TPU:", tf.config.list_logical_devices('TPU'))
except Exception as e:
    print("[ACCEL] No TPU, CPU fallback:", e)

# %% [markdown]
# ## 1. Dependencies

# %%
def pip_install(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"] + pkgs, check=True)

pip_install(["numpy", "pandas", "scikit-learn", "tqdm"])
try:
    import tensorflow as tf
    print("tf ok")
except Exception:
    pip_install(["tensorflow"])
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
# ## 5. Build per-molecule train index + L2-normalize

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
# ## 6. TPU similarity computation (TensorFlow TPUStrategy) or CPU fallback

# %%
import tensorflow as tf

Fn_tf = tf.constant(Fn, dtype=tf.float32)

test_mol_ids = test["molecule_id"].astype(str).unique()
print("Test molecules:", len(test_mol_ids))

pred = {}

if USE_TPU and TPU_STRATEGY is not None:
    with TPU_STRATEGY.scope():
        for mid in tqdm(test_mol_ids, desc="tpu retrieve"):
            sub = test[test["molecule_id"].astype(str) == mid]
            vecs = [spectrum_features(parse_list(r.get("ms2_mzs", [])), parse_list(r.get("ms2_normalized_intensities", []))) for _, r in sub.iterrows()]
            v = np.mean(np.stack(vecs), axis=0).astype(np.float32)
            n = np.linalg.norm(v)
            if n > 0:
                v = v / n
            v_tf = tf.constant(v[None, :], dtype=tf.float32)
            sims = tf.matmul(v_tf, tf.transpose(Fn_tf))
            j = int(tf.argmax(sims, axis=1).numpy()[0])
            pred[mid] = uniq_smiles[j]
else:
    for mid in tqdm(test_mol_ids, desc="cpu retrieve"):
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
                      "-f", SUB, "-m", "Enveda CASMI26 TPU nearest-neighbor solution"],
                     capture_output=True, text=True)
print(res.stdout)
print(res.stderr)

# %% [markdown]
# ## 9. Push code to GitHub from Kaggle

# %%
code_path = os.path.join(WORK, "solution_tpu.py")
with open(__file__ if "__file__" in dir() else os.path.join(WORK, "solution_tpu.py"), "r") as f:
    code = f.read()
with open(code_path, "w") as f:
    f.write(code)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
push_template = """set -e
cd WORK_PLACEHOLDER
rm -rf n2nml4me_repo
git clone https://github.com/prinshu756/n2nml4me.git n2nml4me_repo
cp solution_tpu.py submission.csv n2nml4me_repo/enveda-casmi26/
cd n2nml4me_repo
git config user.email "prinshudewangan6@gmail.com"
git config user.name "prinshu756"
git add enveda-casmi26/solution_tpu.py enveda-casmi26/submission.csv
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" commit -m "Kaggle TPU solution: nearest-neighbor retrieval" || true
git -c "http.extraheader=Authorization: Bearer GITHUB_TOKEN_PLACEHOLDER" push origin HEAD:main || true
"""
push = push_template.replace("WORK_PLACEHOLDER", WORK).replace("GITHUB_TOKEN_PLACEHOLDER", GITHUB_TOKEN)
with open(os.path.join(WORK, "push.sh"), "w") as f:
    f.write(push)
os.chmod(os.path.join(WORK, "push.sh"), 0o755)

if GITHUB_TOKEN:
    pres = subprocess.run(["bash", os.path.join(WORK, "push.sh")], capture_output=True, text=True)
    print("PUSH STDOUT:\n", pres.stdout)
    print("PUSH STDERR:\n", pres.stderr)
else:
    print("GITHUB_TOKEN not set; skipping GitHub push.")

print("DONE. TPU:", USE_TPU)
