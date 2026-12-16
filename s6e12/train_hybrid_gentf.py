"""Hybrid generative/discriminative field-token transformer for S6E12.

Public architecture inspiration: goodpjw2008/jindata GenTF and the public hybrid R1b recipe.
Changes: local paths, EMA, fixed last-two-hybrid-epoch averaging (no validation-based selection).
"""
from __future__ import annotations
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TARGET = "attrition"


def parse_args():
    kw = {}
    for arg in sys.argv[1:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            kw[k] = v
    return kw


def main():
    kw = parse_args()
    name = kw.get("name", "hybrid_gentf_v1")
    seed = int(kw.get("seed", 737))
    pre_epochs = int(kw.get("pre_epochs", 8))
    hybrid_epochs = int(kw.get("hybrid_epochs", 2))
    d = int(kw.get("d", 192))
    layers = int(kw.get("layers", 4))
    heads = int(kw.get("heads", 6))
    bs = int(kw.get("bs", 256))
    score_bs = int(kw.get("score_bs", 2048))
    k_eval = int(kw.get("k_eval", 16))
    k_test = int(kw.get("k_test", 8))
    lr = float(kw.get("lr", 2e-3))
    hybrid_weight = float(kw.get("hybrid_weight", 0.25))
    ema_decay = float(kw.get("ema_decay", 0.998))
    only = {int(x) for x in kw["folds"].split(",")} if "folds" in kw else None
    out = ROOT / "artifacts" / name
    out.mkdir(parents=True, exist_ok=True)
    config = dict(name=name, seed=seed, pre_epochs=pre_epochs, hybrid_epochs=hybrid_epochs, d=d,
                  layers=layers, heads=heads, bs=bs, score_bs=score_bs, k_eval=k_eval, k_test=k_test,
                  lr=lr, hybrid_weight=hybrid_weight, ema_decay=ema_decay, only=sorted(only) if only else None)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)
    started = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    ns, nf = len(sub_cols), len(fields)
    sizes = [int(c.max()) + 1 for c in sub_cols]
    offsets = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
    vocab = int(2 + sum(sizes))
    tokens = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offsets)], 1), device=dev)
    slot_mask = torch.full((ns, vocab), -1e4, device=dev)
    for s, (o, z) in enumerate(zip(offsets, sizes)):
        slot_mask[s, o:o + z] = 0
    field_slots = torch.full((nf, 2), -1, dtype=torch.long, device=dev)
    for j, pos in enumerate(field_subs):
        field_slots[j, :len(pos)] = torch.tensor(pos, device=dev)
    print(f"device={dev} fields={nf} subtokens={ns} vocab={vocab}", flush=True)

    def orders(batch, generator=None):
        perm = torch.argsort(torch.rand(batch, nf, device=dev, generator=generator), 1)
        flat = field_slots[perm].reshape(batch, -1)
        key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=dev)
        return torch.gather(flat, 1, torch.argsort(key, 1))[:, :ns]

    class GenTF(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab, d)
            self.slot = nn.Embedding(ns, d)
            self.pos = nn.Embedding(ns + 1, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab)
            self.register_buffer("causal", torch.triu(torch.full((ns, ns), float("-inf")), 1))

        def forward(self, rows, label, order):
            target = torch.gather(tokens[rows], 1, order)
            inp = torch.cat([label[:, None], target[:, :-1]], 1)
            h = self.tok(inp) + self.slot(order) + self.pos.weight[:ns]
            h = self.norm(self.enc(h, mask=self.causal))
            logits = self.head(h).float() + slot_mask[order]
            # Negative token NLL summed over fields; higher is better.
            return -Fn.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1), reduction="none").view(len(rows), ns).sum(1)

    @torch.no_grad()
    def score(net, rows, k, score_seed):
        net.eval()
        generator = torch.Generator(device=dev).manual_seed(score_seed)
        result = np.zeros(len(rows), dtype=np.float64)
        for i in range(0, len(rows), score_bs):
            r = torch.tensor(rows[i:i + score_bs], device=dev)
            acc = torch.zeros(len(r), device=dev)
            for _ in range(k):
                order = orders(len(r), generator)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    acc += net(r, torch.ones_like(r), order) - net(r, torch.zeros_like(r), order)
            result[i:i + len(r)] = (acc / k).cpu().numpy()
        net.train()
        return result

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    labels = torch.tensor(y, device=dev)
    for fold, (a, b) in enumerate(folds):
        if only is not None and fold not in only:
            continue
        oof_path, test_path = out / f"oof_fold{fold}.npy", out / f"test_fold{fold}.npy"
        if oof_path.exists() and test_path.exists():
            print(f"fold={fold} already complete; skipping", flush=True)
            continue
        torch.manual_seed(seed * 100 + fold)
        net = GenTF().to(dev)
        ema = GenTF().to(dev)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        total_epochs = pre_epochs + hybrid_epochs
        steps = total_epochs * (len(a) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
        train_indices = torch.tensor(a, device=dev)
        monitor = np.random.RandomState(seed * 100 + fold).choice(b, min(20000, len(b)), replace=False)
        prior = float(np.log(y[a].mean() / (1 - y[a].mean())))
        hybrid_checkpoints = []
        global_step = 0
        for epoch in range(total_epochs):
            perm = train_indices[torch.randperm(len(train_indices), device=dev)]
            for i in range(0, len(perm) - bs + 1, bs):
                rows = perm[i:i + bs]
                order = orders(bs)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    if epoch < pre_epochs:
                        neg_nll = net(rows, labels[rows], order)
                        loss = -neg_nll.mean() / ns
                    else:
                        one = net(rows, torch.ones_like(labels[rows]), order)
                        zero = net(rows, torch.zeros_like(labels[rows]), order)
                        true_neg_nll = torch.where(labels[rows].bool(), one, zero)
                        nll_loss = -true_neg_nll.mean() / ns
                        llr = prior + one - zero
                        bce = Fn.binary_cross_entropy_with_logits(llr, labels[rows].float())
                        loss = nll_loss + hybrid_weight * bce
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                with torch.no_grad():
                    for ep, p in zip(ema.parameters(), net.parameters()):
                        ep.mul_(ema_decay).add_(p, alpha=1 - ema_decay)
                global_step += 1
            mon_auc = roc_auc_score(y[monitor], score(ema, monitor, 2, 1000 + epoch))
            phase = "pre" if epoch < pre_epochs else "hybrid"
            print(f"fold={fold} epoch={epoch} phase={phase} loss={loss.item():.5f} monitor_auc={mon_auc:.6f} elapsed={time.time()-started:.0f}s", flush=True)
            if epoch >= pre_epochs:
                hybrid_checkpoints.append({k: v.detach().cpu().clone() for k, v in ema.state_dict().items()})
        # Fixed average of the last two hybrid epochs, never selected using validation labels.
        if len(hybrid_checkpoints) >= 2:
            avg = hybrid_checkpoints[-2]
            for key in avg:
                avg[key] = (hybrid_checkpoints[-2][key] + hybrid_checkpoints[-1][key]) / 2
            ema.load_state_dict(avg)
        oof_fold = prior + score(ema, b, k_eval, seed * 1000 + fold)
        test_fold = prior + score(ema, n + np.arange(len(te)), k_test, seed * 1000 + 500 + fold)
        np.save(oof_path, oof_fold.astype(np.float32))
        np.save(test_path, test_fold.astype(np.float32))
        print(f"fold={fold} FINAL auc={roc_auc_score(y[b], oof_fold):.8f} elapsed={time.time()-started:.0f}s", flush=True)
        del net, ema, opt, scaler
        if dev == "cuda":
            torch.cuda.empty_cache()
    complete = all((out / f"oof_fold{f}.npy").exists() and (out / f"test_fold{f}.npy").exists() for f in range(5))
    if complete:
        oof = np.zeros(n)
        pred = np.mean([np.load(out / f"test_fold{f}.npy") for f in range(5)], axis=0)
        for f, (_, b) in enumerate(folds):
            oof[b] = np.load(out / f"oof_fold{f}.npy")
        np.save(out / "oof.npy", oof.astype(np.float32))
        np.save(out / "test.npy", pred.astype(np.float32))
        sub = pd.read_csv(DATA / "sample_submission.csv")
        sub["attrition"] = 1 / (1 + np.exp(-pred))
        sub.to_csv(out / "submission.csv", index=False)
        metrics = {"oof_auc": roc_auc_score(y, oof), "elapsed_seconds": time.time() - started}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("COMPLETE", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
