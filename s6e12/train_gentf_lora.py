"""LoRA fine-tuned generative field-token transformer for S6E12 (fold 0 first).

Phase A: pretrain GenTF generatively (all params, AdamW).
Phase B: freeze base weights, train LoRA adapters on q/k/v/out/ffn/head with
         hybrid loss NLL + 0.25*BCE(LLR) (bf16 autocast = memory-light QLoRA-style).
Random search over (rank, lr, alpha, dropout) scored on a fold-0 monitor subset,
then the best config is retrained and used to score fold 0 + test.
Adapter weights are saved to artifacts/gentf_lora_v1/.
"""
from __future__ import annotations
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts" / "gentf_lora_v1"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "attrition"
SEED = 4242
PRE_EPOCHS = 3
SEARCH_EPOCHS = 1
FINAL_EPOCHS = 2
D, LAYERS, HEADS, BS, SCORE_BS = 192, 4, 6, 256, 2048
START = time.time()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
np.random.seed(SEED)

tr = pd.read_csv(DATA / "train.csv")
te = pd.read_csv(DATA / "test.csv")
tr[TARGET] = tr[TARGET].eq("Yes").astype(np.int8)
y = tr[TARGET].to_numpy()
n = len(tr)
fields = [c for c in te.columns if c != "id"]
all_rows = pd.concat([tr[fields], te[fields]], ignore_index=True)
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
NS, NF = len(sub_cols), len(fields)
sizes = [int(c.max()) + 1 for c in sub_cols]
offsets = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
VOCAB = int(2 + sum(sizes))
TOKENS = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offsets)], 1), device=DEV)
slot_mask = torch.full((NS, VOCAB), -1e4, device=DEV)
for s_, (o, z_) in enumerate(zip(offsets, sizes)):
    slot_mask[s_, o:o + z_] = 0
field_slots = torch.full((NF, 2), -1, dtype=torch.long, device=DEV)
for j, pos in enumerate(field_subs):
    field_slots[j, :len(pos)] = torch.tensor(pos, device=DEV)
print(f"device={DEV} subtokens={NS} vocab={VOCAB}", flush=True)


def orders(batch, generator=None):
    perm = torch.argsort(torch.rand(batch, NF, device=DEV, generator=generator), 1)
    flat = field_slots[perm].reshape(batch, -1)
    key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=DEV)
    return torch.gather(flat, 1, torch.argsort(key, 1))[:, :NS]


class LoRALinear(nn.Module):
    def __init__(self, fin, fout, rank=16, alpha=32.0, dropout=0.0):
        super().__init__()
        self.base = nn.Linear(fin, fout, bias=False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(fin, self.rank))
        self.lora_B = nn.Parameter(torch.zeros(fout, self.rank))
        nn.init.normal_(self.lora_A, std=0.02)

    def forward(self, x):
        return self.base(x) + self.scaling * (self.drop(x) @ self.lora_A @ self.lora_B.T)


class Block(nn.Module):
    def __init__(self, rank, alpha, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.q = LoRALinear(D, D, rank, alpha, dropout)
        self.k = LoRALinear(D, D, rank, alpha, dropout)
        self.v = LoRALinear(D, D, rank, alpha, dropout)
        self.out = LoRALinear(D, D, rank, alpha, dropout)
        self.ln2 = nn.LayerNorm(D)
        self.fc1 = LoRALinear(D, 4 * D, rank, alpha, dropout)
        self.fc2 = LoRALinear(4 * D, D, rank, alpha, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln1(x)
        q = self.q(h).view(len(x), NS, HEADS, D // HEADS).transpose(1, 2)
        k = self.k(h).view(len(x), NS, HEADS, D // HEADS).transpose(1, 2)
        v = self.v(h).view(len(x), NS, HEADS, D // HEADS).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(len(x), NS, D)
        x = x + self.drop(self.out(att))
        h = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class GenTF(nn.Module):
    def __init__(self, rank=16, alpha=32.0, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.slot = nn.Embedding(NS, D)
        self.pos = nn.Embedding(NS + 1, D)
        self.blocks = nn.ModuleList([Block(rank, alpha, dropout) for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(D)
        self.head = LoRALinear(D, VOCAB, rank, alpha, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, rows, label, order):
        tgt = torch.gather(TOKENS[rows], 1, order)
        inp = torch.cat([label[:, None], tgt[:, :-1]], 1)
        h = self.drop(self.tok(inp) + self.slot(order) + self.pos.weight[:NS])
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        logits = self.head(h).float() + slot_mask[order]
        return -F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), reduction="none").view(len(rows), NS).sum(1)


@torch.no_grad()
def score(net, rows, k, seed):
    net.eval()
    gen = torch.Generator(device=DEV).manual_seed(seed)
    out = np.zeros(len(rows), dtype=np.float64)
    for i in range(0, len(rows), SCORE_BS):
        r = torch.tensor(rows[i:i + SCORE_BS], device=DEV)
        acc = torch.zeros(len(r), device=DEV)
        for _ in range(k):
            o = orders(len(r), gen)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                acc += net(r, torch.ones_like(r), o) - net(r, torch.zeros_like(r), o)
        out[i:i + len(r)] = (acc / k).cpu().numpy()
    net.train()
    return out


def set_lora_mode(net, train_adapters: bool):
    """Phase B: freeze everything except LoRA A/B matrices."""
    for name, p in net.named_parameters():
        p.requires_grad = train_adapters and ("lora_A" in name or "lora_B" in name)


def train_epochs(net, idx, labels, epochs, lr, hybrid: bool, prior):
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * (len(idx) // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    at = torch.tensor(idx, device=DEV)
    last_loss = float("nan")
    for ep in range(epochs):
        perm = at[torch.randperm(len(at), device=DEV)]
        for i in range(0, len(perm) - BS + 1, BS):
            rows = perm[i:i + BS]
            order = orders(BS)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                if not hybrid:
                    loss = -net(rows, labels[rows], order).mean() / NS
                else:
                    one = net(rows, torch.ones_like(labels[rows]), order)
                    zero = net(rows, torch.zeros_like(labels[rows]), order)
                    true_nll = torch.where(labels[rows].bool(), one, zero)
                    bce = F.binary_cross_entropy_with_logits(prior + one - zero, labels[rows].float())
                    loss = -true_nll.mean() / NS + 0.25 * bce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            last_loss = float(loss.item())
    return last_loss


def main():
    fold = 0
    a, b = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))[fold]
    labels = torch.tensor(y, device=DEV)
    prior = float(np.log(y[a].mean() / (1 - y[a].mean())))
    monitor = np.random.RandomState(SEED + fold).choice(b, 20000, replace=False)

    print("phase A: pretrain", PRE_EPOCHS, "epochs", flush=True)
    torch.manual_seed(SEED * 100 + fold)
    base = GenTF(rank=16, alpha=32.0, dropout=0.1).to(DEV)
    set_lora_mode(base, train_adapters=False)
    for p in base.parameters():
        p.requires_grad = True
    loss = train_epochs(base, a, labels, PRE_EPOCHS, 2e-3, hybrid=False, prior=prior)
    mon = roc_auc_score(y[monitor], score(base, monitor, 2, 1000))
    print(f"pretrain done loss={loss:.5f} monitor={mon:.6f} elapsed={time.time()-START:.0f}s", flush=True)
    base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    torch.save(base_state, OUT / "base_state_dict.pt")

    rng = np.random.default_rng(99)
    configs = []
    for _ in range(4):
        configs.append(dict(
            rank=int(rng.choice([8, 16, 32])),
            lr=float(np.exp(rng.uniform(np.log(3e-4), np.log(3e-3)))),
            alpha=float(rng.choice([16.0, 32.0, 64.0])),
            dropout=float(rng.choice([0.0, 0.1])),
        ))
    results = []
    for ci, cfg in enumerate(configs):
        torch.manual_seed(SEED * 100 + fold)
        net = GenTF(rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"]).to(DEV)
        net.load_state_dict(base_state)
        set_lora_mode(net, train_adapters=True)
        train_epochs(net, a, labels, SEARCH_EPOCHS, cfg["lr"], hybrid=True, prior=prior)
        mon = roc_auc_score(y[monitor], score(net, monitor, 4, 2000 + ci))
        results.append((float(mon), cfg))
        print(f"search {ci} cfg={cfg} monitor={mon:.6f} elapsed={time.time()-START:.0f}s", flush=True)
        del net
        if DEV == "cuda":
            torch.cuda.empty_cache()
    results.sort(reverse=True, key=lambda t: t[0])
    best_cfg = results[0][1]
    print("best cfg", best_cfg, "monitor", results[0][0], flush=True)

    torch.manual_seed(SEED * 100 + fold)
    net = GenTF(rank=best_cfg["rank"], alpha=best_cfg["alpha"], dropout=best_cfg["dropout"]).to(DEV)
    net.load_state_dict(base_state)
    set_lora_mode(net, train_adapters=True)
    for ep in range(FINAL_EPOCHS):
        train_epochs(net, a, labels, 1, best_cfg["lr"], hybrid=True, prior=prior)
        mon = roc_auc_score(y[monitor], score(net, monitor, 4, 3000))
        print(f"final epoch {ep} monitor={mon:.6f} elapsed={time.time()-START:.0f}s", flush=True)
    adapter_state = {k: v.detach().cpu() for k, v in net.state_dict().items() if "lora_" in k}
    torch.save(adapter_state, OUT / "lora_adapter_weights.pt")
    oof_fold = prior + score(net, b, 16, SEED * 1000 + fold)
    test_fold = prior + score(net, n + np.arange(len(te)), 8, SEED * 1000 + 500 + fold)
    np.save(OUT / f"oof_fold{fold}.npy", oof_fold.astype(np.float32))
    np.save(OUT / f"test_fold{fold}.npy", test_fold.astype(np.float32))
    metrics = dict(fold=fold, fold_auc=float(roc_auc_score(y[b], oof_fold)), best_cfg=best_cfg,
                   search_results=[(float(m), c) for m, c in results], elapsed=time.time() - START)
    (OUT / "metrics_fold0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
