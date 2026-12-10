import json
import ast
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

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

import ast

# Load data
train = pd.read_parquet('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet')
test = pd.read_parquet('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet')
sample = pd.read_csv('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv')

print('Train shape:', train.shape)
print('Test shape:', test.shape)
print('Sample shape:', sample.shape)

# Build per-molecule train index
smiles_to_feat = {}
smiles_count = {}
print('Aggregating train spectra per molecule...')
for i in tqdm(range(len(train)), desc='train'):
    row = train.iloc[i]
    smi = row['normalized_smiles']
    if not isinstance(smi, str) or not smi:
        continue
    f = spectrum_features(parse_list(row.get('ms2_mzs', [])), parse_list(row.get('ms2_normalized_intensities', [])))
    if smi in smiles_to_feat:
        smiles_to_feat[smi] += f
        smiles_count[smi] += 1.0
    else:
        smiles_to_feat[smi] = f.copy()
        smiles_count[smi] = 1.0

uniq_smiles = list(smiles_to_feat.keys())
F = np.stack([smiles_to_feat[s] / smiles_count[s] for s in uniq_smiles]).astype(np.float32)
Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
print('Train molecule index:', Fn.shape)

# Predict test - aggregate spectra per molecule, find top-k nearest neighbors
test_mol_ids = test['molecule_id'].astype(str).unique()
print('Test molecules:', len(test_mol_ids))

pred = {}
for mid in tqdm(test_mol_ids, desc='predict'):
    sub = test[test['molecule_id'].astype(str) == mid]
    vecs = []
    for _, r in sub.iterrows():
        f = spectrum_features(parse_list(r.get('ms2_mzs', [])), parse_list(r.get('ms2_normalized_intensities', [])))
        vecs.append(f)
    v = np.mean(np.stack(vecs), axis=0).astype(np.float32)
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    sims = Fn @ v
    top_k = np.argsort(sims)[::-1][:25]
    pred[mid] = [uniq_smiles[i] for i in top_k]

# Build submission matching sample format
sub_rows = []
for _, row in sample.iterrows():
    mid = row['molecule_id']
    if mid in pred:
        smi_str = ';'.join(pred[mid])
    else:
        smi_str = ';'.join(['CCO']*25)
    sub_rows.append({'molecule_id': mid, 'smiles': smi_str})

final = pd.DataFrame(sub_rows)
print('Final submission shape:', final.shape)
print(final.head(5))

SUB = '/kaggle/working/submission.csv'
final.to_csv(SUB, index=False)
print('Saved:', SUB)
print('DONE.')