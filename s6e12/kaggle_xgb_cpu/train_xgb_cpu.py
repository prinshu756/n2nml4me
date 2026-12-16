import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "xgboost==3.3.0", "lightgbm"])

"""Fold-safe structural/target-encoded LightGBM for Playground S6E12."""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts" / "struct_lgb_v1"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 123
N_FOLDS = 5
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]
FLAGS = ["uses_ai_tools_at_work"]
NUMS = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion", "num_prior_companies",
    "commute_minutes", "overtime_hours_per_week", "business_travel_days_per_year", "training_hours",
    "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
    "performance_rating", "last_review_score", "perceived_ai_job_risk",
]
FEATS = NUMS + FLAGS + CATS
FLOATS = [
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
    "overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk",
]


def add_unsupervised_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features depending only on X, fitted jointly to keep train/test transformations identical."""
    both = pd.concat([train.drop(columns=["attrition"]), test], ignore_index=True)
    n = len(train)
    # Fixed generator relationships reported publicly; coefficients are approximate by design.
    onsite = both["work_mode"].eq("Onsite").astype(float)
    remote = both["work_mode"].eq("Remote").astype(float)
    burnout_hat = (
        3.4 + 0.190 * both["overtime_hours_per_week"]
        - 0.254 * both["manager_support_score"]
        + 0.0138 * both["commute_minutes"]
        + 0.078 * both["perceived_ai_job_risk"]
        + 0.21 * onsite - 0.15 * remote
    )
    wlb_hat = (
        8.4 - 0.129 * both["overtime_hours_per_week"]
        - 0.230 * both["burnout_score"]
        - 0.0106 * both["commute_minutes"]
    )
    both["burnout_struct_hat"] = burnout_hat
    both["burnout_struct_resid"] = both["burnout_score"] - burnout_hat
    both["wlb_struct_hat"] = wlb_hat
    both["wlb_struct_resid"] = both["work_life_balance_score"] - wlb_hat
    both["net_wellbeing"] = (
        both["engagement_score"] + both["manager_support_score"]
        + both["work_life_balance_score"] - both["burnout_score"]
    )
    both["burnout_to_engagement"] = both["burnout_score"] / both["engagement_score"].clip(lower=0.1)
    both["overtime_x_burnout"] = both["overtime_hours_per_week"] * both["burnout_score"]
    both["overtime_x_wlb"] = both["overtime_hours_per_week"] * both["work_life_balance_score"]
    both["engagement_x_rating"] = both["engagement_score"] * both["performance_rating"]
    both["engagement_x_hike"] = both["engagement_score"] * both["salary_hike_pct"]
    both["promotion_stagnation"] = both["years_since_promotion"] / (1.0 + both["years_at_company"])
    both["tenure_total_ratio"] = both["years_at_company"] / (1.0 + both["total_working_years"])
    both["income_per_job_level"] = both["monthly_income"] / both["job_level"].clip(lower=1)
    for c in ["monthly_income", "overtime_hours_per_week", "years_at_company", "years_since_promotion"]:
        for g in ["job_role", "job_level"]:
            mean = both.groupby(g)[c].transform("mean")
            both[f"{c}_diff_{g}"] = both[c] - mean
            both[f"{c}_ratio_{g}"] = both[c] / mean.clip(lower=1e-3)
    train_out = both.iloc[:n].copy()
    test_out = both.iloc[n:].copy()
    train_out["attrition"] = train["attrition"].values
    return train_out, test_out


def factorized_pair(a: pd.DataFrame, b: pd.DataFrame, c1: str, c2: str) -> tuple[np.ndarray, np.ndarray]:
    joined = pd.concat([a[c1].astype(str) + "\x1f" + a[c2].astype(str), b[c1].astype(str) + "\x1f" + b[c2].astype(str)])
    codes, _ = pd.factorize(joined, sort=True)
    return codes[: len(a)], codes[len(a):]


def build_keys(train: pd.DataFrame, test: pd.DataFrame):
    specs = []
    for c in NUMS:
        specs.append((f"value_{c}", train[c].values, test[c].values, 20.0))
    for c in FLOATS:
        specs.append((f"floor_{c}", np.floor(train[c].values + 1e-9), np.floor(test[c].values + 1e-9), 30.0))
        specs.append((f"round_{c}", np.round(train[c].values), np.round(test[c].values), 30.0))
    specs.extend([
        ("income_div10", (train.monthly_income // 10).values, (test.monthly_income // 10).values, 30.0),
        ("income_div100", (train.monthly_income // 100).values, (test.monthly_income // 100).values, 30.0),
        ("income_last_digit", (train.monthly_income % 10).values, (test.monthly_income % 10).values, 30.0),
    ])
    pairs = [
        ("engagement_score", "performance_rating"),
        ("overtime_hours_per_week", "work_life_balance_score"),
        ("engagement_score", "salary_hike_pct"),
        ("burnout_score", "manager_support_score"),
        ("burnout_score", "engagement_score"),
        ("work_mode", "burnout_score"),
        ("job_role", "overtime_hours_per_week"),
        ("job_role", "monthly_income"),
        ("job_level", "monthly_income"),
        ("job_role", "years_at_company"),
    ]
    for c1, c2 in pairs:
        a, b = factorized_pair(train, test, c1, c2)
        specs.append((f"pair_{c1}_{c2}", a, b, 50.0))
    return specs


def mapped(key: np.ndarray, target: np.ndarray, apply: np.ndarray, prior: float, smooth: float) -> np.ndarray:
    stats = pd.DataFrame({"key": key, "y": target}).groupby("key", sort=False)["y"].agg(["sum", "count"])
    values = (stats["sum"] + smooth * prior) / (stats["count"] + smooth)
    return pd.Series(apply).map(values).fillna(prior).to_numpy(dtype=np.float32)


def add_target_encodings(Xa, ya, Xb, Xt, key_train, key_test, a, b, outer_fold: int):
    prior = float(ya.mean())
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED + outer_fold)
    for name, full_train_key, full_test_key, smooth in key_train:
        ka, kb, kt = full_train_key[a], full_train_key[b], full_test_key
        enc_a = np.zeros(len(a), dtype=np.float32)
        for i, j in inner.split(np.zeros(len(a)), ya):
            enc_a[j] = mapped(ka[i], ya[i], ka[j], prior, smooth)
        Xa["te_" + name] = enc_a
        Xb["te_" + name] = mapped(ka, ya, kb, prior, smooth)
        Xt["te_" + name] = mapped(ka, ya, kt, prior, smooth)
    return Xa, Xb, Xt




"""10-fold XGBoost depth-2 GA2M with fold-safe value/pair target encodings."""
import json
import time
from pathlib import Path

import gc
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata



ROOT = Path("/kaggle/working")
OUT = ROOT / "xgb_te10"
DATA = next(p.parent for p in ROOT.rglob("sample_submission.csv") if "playground-series-s6e12" in str(p).lower())
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
train, test = add_unsupervised_features(train, test)
for df in (train, test):
    for c in ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]:
        df[c] = df[c].astype("category")
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)
key_specs = build_keys(train, test)
features = [c for c in test.columns if c != "id"]
print(f"features={len(features)} te={len(key_specs)}", flush=True)
folds = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
params = dict(
    objective="binary:logistic", learning_rate=0.05, max_depth=2, max_bin=4096,
    num_parallel_tree=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
    reg_lambda=1.0, n_estimators=2600, tree_method="hist", device="cpu", n_jobs=8,
    enable_categorical=True, max_cat_to_onehot=64, random_state=737,
    early_stopping_rounds=200, eval_metric="auc",
)
oof = np.zeros(len(train), dtype=np.float64)
pred = np.zeros(len(test), dtype=np.float64)
iters = []
fold_auc = []
for fold, (a, b) in enumerate(folds):
    oof_file = OUT / f"oof_fold{fold}.npy"
    test_file = OUT / f"test_fold{fold}.npy"
    meta_file = OUT / f"meta_fold{fold}.json"
    if oof_file.exists() and test_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        oof[b] = np.load(oof_file)
        pred += np.load(test_file) / len(folds)
        iters.append(meta["iterations"])
        fold_auc.append(meta["auc"])
        print(f"fold={fold} resumed auc={meta['auc']:.8f}", flush=True)
        continue
    t0 = time.time()
    Xa, Xb, Xt = train.iloc[a][features].copy(), train.iloc[b][features].copy(), test[features].copy()
    Xa, Xb, Xt = add_target_encodings(Xa, y[a], Xb, Xt, key_specs, key_specs, a, b, fold)
    model = xgb.XGBClassifier(**params)
    model.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
    fold_oof = model.predict_proba(Xb)[:, 1]
    fold_test = model.predict_proba(Xt)[:, 1]
    oof[b] = fold_oof
    pred += fold_test / len(folds)
    iters.append(int(model.best_iteration) + 1)
    auc = roc_auc_score(y[b], fold_oof)
    fold_auc.append(auc)
    np.save(oof_file, fold_oof)
    np.save(test_file, fold_test)
    meta_file.write_text(json.dumps({"fold": fold, "auc": auc, "iterations": iters[-1]}))
    np.save(OUT / "oof_partial.npy", oof)
    np.save(OUT / "test_partial.npy", pred * len(folds) / (fold + 1))
    print(f"fold={fold} auc={auc:.8f} trees={iters[-1]} elapsed={time.time()-t0:.0f}s total={time.time()-T0:.0f}s", flush=True)
    del Xa, Xb, Xt, model, fold_oof, fold_test
    gc.collect()
auc = roc_auc_score(y, oof)
np.save(OUT / "oof.npy", oof)
np.save(OUT / "test.npy", pred)
sub = pd.read_csv(DATA / "sample_submission.csv")
sub["attrition"] = pred
sub.to_csv(OUT / "submission.csv", index=False)
anchor = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy()
blends = {}
za = rankdata(anchor) / (len(anchor) + 1)
zx = rankdata(oof) / (len(oof) + 1)
for w in [0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]:
    blends[str(w)] = roc_auc_score(y, (1-w)*za + w*zx)
metrics = dict(oof_auc=auc, fold_auc=fold_auc, best_iterations=iters,
               anchor_auc=roc_auc_score(y, anchor), blends=blends, elapsed=time.time()-T0)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
