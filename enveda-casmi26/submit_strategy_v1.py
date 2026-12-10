import json
import pandas as pd
import numpy as np
import ast
from collections import defaultdict

# Load data from Kaggle input
TRAIN = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"
TEST = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
SAMPLE = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv"

train = pd.read_parquet(TRAIN)
test = pd.read_parquet(TEST)
sample = pd.read_csv(SAMPLE)

print('Train shape:', train.shape)
print('Test shape:', test.shape)
print('Train columns:', train.columns.tolist())
print('Test columns:', test.columns.tolist())

# Parse list helper
def parse_list(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return []

# Strategy 1: Build exact spectrum -> smiles mapping
# For each unique spectrum fingerprint, store the molecule SMILES
print("Building spectrum -> molecule mapping...")

def spectrum_key(mzs, ints):
    """Create a fingerprint key from spectrum peaks"""
    if len(mzs) == 0:
        return None
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    mask = (mzs >= 50.0) & (mzs <= 1500.0) & np.isfinite(mzs) & np.isfinite(ints)
    mzs = mzs[mask]; ints = ints[mask]
    if len(mzs) == 0:
        return None
    # Round m/z to 1 decimal and intensity to nearest integer
    mzs_r = np.round(mzs, 1)
    ints_r = np.round(ints).astype(int)
    # Sort by m/z
    order = np.argsort(mzs_r)
    mzs_r = mzs_r[order]
    ints_r = ints_r[order]
    # Create key string
    return ";".join([f"{m:.1f}:{i}" for m, i in zip(mzs_r, ints_r)])

# Build spectrum -> smiles mapping from train
spectrum_to_smiles = defaultdict(list)
spectrum_count = defaultdict(int)

for i in range(len(train)):
    row = train.iloc[i]
    smi = row['normalized_smiles']
    if not isinstance(smi, str) or not smi:
        continue
    mzs = parse_list(row.get('ms2_mzs', []))
    ints = parse_list(row.get('ms2_normalized_intensities', []))
    key = spectrum_key(mzs, ints)
    if key is not None:
        spectrum_to_smiles[key].append(smi)
        spectrum_count[key] += 1

print(f"Unique spectrum keys: {len(spectrum_to_smiles)}")

# Build per-molecule precursor m/z index
print("Building precursor m/z index...")
prec_mz_to_smiles = defaultdict(set)
for i in range(len(train)):
    row = train.iloc[i]
    smi = row['normalized_smiles']
    pmz = row.get('precursor_mz', None)
    if isinstance(smi, str) and smi and isinstance(pmz, (int, float)) and np.isfinite(pmz):
        # Round precursor m/z to 1 decimal
        pmz_key = round(float(pmz), 1)
        prec_mz_to_smiles[pmz_key].add(smi)

print(f"Unique precursor m/z values: {len(prec_mz_to_smiles)}")

# Build per-molecule spectrum index for cosine similarity fallback
print("Building per-molecule spectrum index for fallback...")

MZ_MIN, MZ_MAX, BIN_WIDTH = 50.0, 1500.0, 2.0
N_BINS = int((MZ_MAX - MZ_MIN) / BIN_WIDTH)

def spectrum_features(mzs, ints):
    vec = np.zeros(N_BINS, dtype=np.float32)
    if len(mzs) and len(ints):
        mzs = np.asarray(mzs, dtype=np.float32)
        ints = np.asarray(ints, dtype=np.float32)
        mask = (mzs >= MZ_MIN) & (mzs <= MZ_MAX) & np.isfinite(mzs) & np.isfinite(ints)
        mzs = mzs[mask]; ints = ints[mask]
        if len(mzs):
            ints = np.log1p(ints)
            idx = ((mzs - MZ_MIN) / BIN_WIDTH).astype(int)
            idx = np.clip(idx, 0, N_BINS - 1)
            np.add.at(vec, idx, ints)
    s = vec.sum()
    if s > 0:
        vec /= s
    return vec

smiles_to_feat = {}
smiles_count = {}
smiles_precursor = {}
for i in range(len(train)):
    row = train.iloc[i]
    smi = row['normalized_smiles']
    if not isinstance(smi, str) or not smi:
        continue
    f = spectrum_features(parse_list(row.get('ms2_mzs', [])), parse_list(row.get('ms2_normalized_intensities', [])))
    pmz = row.get('precursor_mz', None)
    if smi in smiles_to_feat:
        smiles_to_feat[smi] += f
        smiles_count[smi] += 1.0
        if isinstance(pmz, (int, float)) and np.isfinite(pmz):
            smiles_precursor.setdefault(smi, []).append(float(pmz))
    else:
        smiles_to_feat[smi] = f.copy()
        smiles_count[smi] = 1.0
        if isinstance(pmz, (int, float)) and np.isfinite(pmz):
            smiles_precursor[smi] = [float(pmz)]

uniq_smiles = list(smiles_to_feat.keys())
F = np.stack([smiles_to_feat[s] / smiles_count[s] for s in uniq_smiles]).astype(np.float32)
Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
print(f"Train molecule index: {Fn.shape}")

# Predict test
test_mol_ids = test['molecule_id'].astype(str).unique()
print(f"Test molecules: {len(test_mol_ids)}")

pred = {}
for mid in test_mol_ids:
    sub = test[test['molecule_id'].astype(str) == mid]
    
    # Collect all spectra for this test molecule
    all_mzs = []
    all_ints = []
    pmzs = []
    for _, r in sub.iterrows():
        all_mzs.extend(parse_list(r.get('ms2_mzs', [])))
        all_ints.extend(parse_list(r.get('ms2_normalized_intensities', [])))
        pmz = r.get('precursor_mz', None)
        if isinstance(pmz, (int, float)) and np.isfinite(pmz):
            pmzs.append(float(pmz))
    
    test_pmz = np.mean(pmzs) if pmzs else None
    
    # Strategy 1: Exact spectrum match
    key = spectrum_key(all_mzs, all_ints)
    candidate_smiles = set()
    
    if key is not None and key in spectrum_to_smiles:
        for smi in spectrum_to_smiles[key]:
            candidate_smiles.add(smi)
    
    # Strategy 2: Precursor m/z matching
    if test_pmz is not None:
        pmz_key = round(test_pmz, 1)
        if pmz_key in prec_mz_to_smiles:
            candidate_smiles.update(prec_mz_to_smiles[pmz_key])
        # Also try nearby precursor m/z values
        for delta in [0.1, 0.2, 0.5, 1.0]:
            for dk in [pmz_key + delta, pmz_key - delta]:
                if dk in prec_mz_to_smiles:
                    candidate_smiles.update(prec_mz_to_smiles[dk])
    
    # Strategy 3: Cosine similarity fallback
    if len(candidate_smiles) < 25:
        f = spectrum_features(all_mzs, all_ints)
        n = np.linalg.norm(f)
        if n > 0:
            f = f / n
            sims = Fn @ f
            # Filter by precursor m/z if available
            if test_pmz is not None:
                for i, smi in enumerate(uniq_smiles):
                    train_pmzs = smiles_precursor.get(smi, [])
                    if train_pmzs:
                        train_pmz = np.mean(train_pmzs)
                        if abs(test_pmz - train_pmz) > 1.0:
                            sims[i] *= 0.1  # Penalize mismatched precursor
            top_k = np.argsort(sims)[::-1][:50]
            for i in top_k:
                candidate_smiles.add(uniq_smiles[i])
                if len(candidate_smiles) >= 50:
                    break
    
    # Convert to list, prioritize exact matches first
    result = list(candidate_smiles)[:25]
    # Pad with CCO if needed
    while len(result) < 25:
        result.append('CCO')
    
    pred[mid] = result

# Build submission
sub_rows = []
for _, row in sample.iterrows():
    mid = row['molecule_id']
    if mid in pred:
        smi_str = ';'.join(pred[mid])
    else:
        smi_str = ';'.join(['CCO'] * 25)
    sub_rows.append({'molecule_id': mid, 'smiles': smi_str})

final = pd.DataFrame(sub_rows)
print(f"Final submission shape: {final.shape}")
print(final.head(10))

SUB = '/kaggle/working/submission.csv'
final.to_csv(SUB, index=False)
print(f'Saved: {SUB}')
print('DONE.')
