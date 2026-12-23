# -*- coding: utf-8 -*-
"""逐 batch 诊断微调：loss 有限性、logits 范围、预测分布、label 分布。"""
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import GroupShuffleSplit

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
sys.path.insert(0, os.path.join(BASE, "scripts"))
from s4_finetune import QEDataset, CLARITY_ORDER, LAB2ID, MODEL_NAME, make_collate, set_seed

df = pd.read_csv(os.path.join(BASE, "data", "qevasion_3class.csv"))
tr_all = df[df.split == "train"].copy()


def mode_label(s):
    vc = s.value_counts()
    top = vc[vc == vc.max()].index.tolist()
    for lab in CLARITY_ORDER:
        if lab in top:
            return lab
    return top[0]


tr_all = tr_all.groupby(["text_a", "text_b"], as_index=False).agg(label=("label", mode_label))
tr_all["uid"] = [f"pair-{i}" for i in range(len(tr_all))]
print("dedup pairs", len(tr_all))
print("label dist:\n", tr_all.label.value_counts())

set_seed(42)
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
idx_tr, idx_va = next(gss.split(tr_all, groups=np.arange(len(tr_all))))
tr = tr_all.iloc[idx_tr].reset_index(drop=True)
va = tr_all.iloc[idx_va].reset_index(drop=True)
print("train", len(tr), "val", len(va))
print("train label dist:\n", tr.label.value_counts())
print("val label dist:\n", va.label.value_counts())

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
collate = make_collate(tok)
tr_loader = DataLoader(QEDataset(tr, tok), batch_size=4, shuffle=True, collate_fn=collate)

# 检查一个 batch 的输入
b0 = next(iter(tr_loader))
print("\n--- one batch ---")
for k, v in b0.items():
    if k == "labels":
        print(k, v.tolist()[:8], v.dtype)
    else:
        print(k, tuple(v.shape), "sum_per_row", v.sum(1).tolist()[:6], v.dtype)

device = "cuda"
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=3, id2label={i: l for i, l in enumerate(CLARITY_ORDER)},
    label2id=LAB2ID, torch_dtype=torch.float32).to(device)
model = model.float()  # 关键：DeBERTa-v3 config 带 fp16 标记，必须强制参数为 fp32
print("param dtype", next(model.parameters()).dtype)
cnt = tr.label.value_counts().reindex(CLARITY_ORDER).fillna(0).values
w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float).to(device)
print("class weights", w.cpu().numpy(), "counts", cnt)
lossf = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

model.train()
opt.zero_grad()
skipped = 0
for step, batch in enumerate(tr_loader):
    labels = batch.pop("labels").to(device)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
        logits = model(**batch).logits
        loss = lossf(logits.float(), labels) / 4
    if not torch.isfinite(loss):
        skipped += 1
        if skipped <= 3:
            print(f"step {step} NON-FINITE loss={loss.item()} logits_absmax={logits.abs().max().item()}")
        opt.zero_grad()
        continue
    loss.backward()
    if (step + 1) % 4 == 0:
        bad = [n for n, p in model.named_parameters()
               if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
        gn = torch.sqrt(sum((p.grad.detach().float() ** 2).sum()
                            for p in model.parameters() if p.grad is not None))
        print(f"  [opt] step {step} grad_norm={gn.item():.4f} bad_params={len(bad)} {bad[:4]}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        gmax = max((p.grad.abs().max().item() for p in model.parameters() if p.grad is not None), default=0)
        print(f"  [opt] after clip grad_absmax={gmax:.4e}")
        snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt.step()
        for n, p in model.named_parameters():
            if not bool(torch.isfinite(p).all()):
                g = snap[n] - p.detach()
                print(f"  [NAN] {n} dtype={p.dtype} grad_absmax="
                      f"{p.grad.abs().max().item() if p.grad is not None else 'None':.3e} "
                      f"delta_absmax={g.abs().max().item():.3e}")
        opt.zero_grad()
    if step < 6 or (step + 1) % 40 == 0:
        print(f"step {step:3d} loss={loss.item()*4:.4f} logits_absmax={logits.abs().max().item():.3f} "
              f"pred={logits.argmax(-1).tolist()} true={labels.tolist()}")
    if step >= 60:
        break

print("skipped", skipped, "of", step + 1)

# val 预测分布
va_loader = DataLoader(QEDataset(va, tok), batch_size=16, shuffle=False, collate_fn=collate)
model.eval()
preds, probs = [], []
with torch.no_grad():
    for batch in va_loader:
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        lg = model(**batch).logits
        pr = torch.softmax(lg.float(), -1)
        preds += pr.argmax(-1).cpu().tolist()
        probs += pr.cpu().tolist()
preds = np.array(preds)
print("\nval pred dist", {CLARITY_ORDER[i]: int((preds == i).sum()) for i in range(3)})
print("val true dist", va.label.value_counts().to_dict())
print("prob example", np.array(probs[:3]).round(3).tolist())
