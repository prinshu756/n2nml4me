"""Original-5k-only generative surrogate LLR for S6E12.

Trains a field-token generative transformer solely on the public original HR rows,
then scores log p(x|Yes) - log p(x|No) for competition train/test rows.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/original_surrogate_v1"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 202612
EPOCHS = 30
D, LAYERS, HEADS, BS, K = 192, 4, 6, 64, 4
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
np.random.seed(SEED)
started = time.time()

orig = pd.read_csv(ROOT / "data/original/employee_attrition_hr_2026.csv")
train = pd.read_csv(ROOT / "data/train.csv")
test = pd.read_csv(ROOT / "data/test.csv")
fields = [c for c in test.columns if c != "id"]
y_orig = orig.attrition.eq("Yes").astype(np.int8).to_numpy()
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
all_rows = pd.concat([orig[fields], train[fields], test[fields]], ignore_index=True)
sub_cols, field_subs = [], []
for c in fields:
    s = all_rows[c]
    if s.dtype.kind == "f":
        v = np.round(s.to_numpy() * 10).astype(np.int64)
        parts = [v // 10, v % 10]
    elif c == "monthly_income":
        v = s.to_numpy().astype(np.int64)
        five = v >= 10000
        parts = [np.where(five, v // 100, v // 10) + 100000 * five,
                 np.where(five, v % 100, v % 10) + 1000 * five]
    else:
        parts = [pd.factorize(s.astype(str))[0]]
    pos = []
    for part in parts:
        pos.append(len(sub_cols))
        sub_cols.append(pd.factorize(part)[0])
    field_subs.append(pos)
ns, nf = len(sub_cols), len(fields)
sizes = [int(c.max()) + 1 for c in sub_cols]
offsets = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
vocab = int(2 + sum(sizes))
tokens = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offsets)], 1), device=DEV)
slot_mask = torch.full((ns, vocab), -1e4, device=DEV)
for s, (o, z) in enumerate(zip(offsets, sizes)):
    slot_mask[s, o:o + z] = 0
field_slots = torch.full((nf, 2), -1, dtype=torch.long, device=DEV)
for j, pos in enumerate(field_subs):
    field_slots[j, :len(pos)] = torch.tensor(pos, device=DEV)
print(f"device={DEV} fields={nf} subtokens={ns} vocab={vocab}", flush=True)


def orders(batch, generator=None):
    perm = torch.argsort(torch.rand(batch, nf, device=DEV, generator=generator), 1)
    flat = field_slots[perm].reshape(batch, -1)
    key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=DEV)
    return torch.gather(flat, 1, torch.argsort(key, 1))[:, :ns]


class GenTF(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab, D)
        self.slot = nn.Embedding(ns, D)
        self.pos = nn.Embedding(ns + 1, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.1, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)
        self.register_buffer("causal", torch.triu(torch.full((ns, ns), float("-inf")), 1))

    def forward(self, rows, label, order):
        target = torch.gather(tokens[rows], 1, order)
        inp = torch.cat([label[:, None], target[:, :-1]], 1)
        h = self.tok(inp) + self.slot(order) + self.pos.weight[:ns]
        h = self.norm(self.enc(h, mask=self.causal))
        logits = self.head(h).float() + slot_mask[order]
        return -F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1), reduction="none").view(len(rows), ns).sum(1)


@torch.no_grad()
def score(net, rows, k, score_seed):
    net.eval()
    gen = torch.Generator(device=DEV).manual_seed(score_seed)
    out = np.zeros(len(rows), dtype=np.float64)
    score_bs = 2048
    for i in range(0, len(rows), score_bs):
        r = torch.tensor(rows[i:i + score_bs], device=DEV)
        acc = torch.zeros(len(r), device=DEV)
        for _ in range(k):
            order = orders(len(r), gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                acc += net(r, torch.ones_like(r), order) - net(r, torch.zeros_like(r), order)
        out[i:i + len(r)] = (acc / k).cpu().numpy()
        if i and i % (score_bs * 50) == 0:
            print(f"scored {i:,}/{len(rows):,} elapsed={time.time()-started:.0f}s", flush=True)
    return out


net = GenTF().to(DEV)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.01)
steps = EPOCHS * (len(orig) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
labels = torch.tensor(y_orig, device=DEV)
for epoch in range(EPOCHS):
    perm = torch.randperm(len(orig), device=DEV)
    epoch_loss = 0.0
    batches = 0
    for i in range(0, len(perm) - BS + 1, BS):
        rows = perm[i:i + BS]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            loss = -net(rows, labels[rows], orders(BS)).mean() / ns
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        epoch_loss += loss.item()
        batches += 1
    print(f"epoch={epoch} nll={epoch_loss/batches:.5f} elapsed={time.time()-started:.0f}s", flush=True)

rows = np.arange(len(all_rows))
llr = score(net, rows, K, SEED)
orig_llr = llr[:len(orig)]
train_llr = llr[len(orig):len(orig) + len(train)]
test_llr = llr[len(orig) + len(train):]
np.save(OUT / "original.npy", orig_llr.astype(np.float32))
np.save(OUT / "oof.npy", train_llr.astype(np.float32))
np.save(OUT / "test.npy", test_llr.astype(np.float32))
sub = pd.DataFrame({"id": test.id, "attrition": 1 / (1 + np.exp(-test_llr))})
sub.to_csv(OUT / "submission.csv", index=False)
metrics = {
    "original_auc_in_sample": roc_auc_score(y_orig, orig_llr),
    "competition_train_auc": roc_auc_score(y, train_llr),
    "epochs": EPOCHS, "orders": K, "seed": SEED,
    "elapsed_seconds": time.time() - started,
}
anchor_path = ROOT / "public/series_artifacts/part4_stack_p4_oof.csv"
if anchor_path.exists():
    anchor = pd.read_csv(anchor_path).set_index("id").reindex(train.id).oof.to_numpy()
    za = rankdata(anchor) / (len(anchor) + 1)
    zo = rankdata(train_llr) / (len(train_llr) + 1)
    metrics["anchor_rank_blends"] = {str(w): roc_auc_score(y, (1-w)*za + w*zo) for w in [0, .005, .01, .02, .03, .05, .075, .1]}
print(json.dumps(metrics, indent=2), flush=True)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
