# -*- coding: utf-8 -*-
"""诊断 S4 微调 loss=nan：对比 fp32 / bf16 × 有无类别权重，单 batch 前反向。"""
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
sys.path.insert(0, os.path.join(BASE, "scripts"))
from s4_finetune import QEDataset, CLARITY_ORDER, MODEL_NAME, set_seed

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(BASE, "data", "hf_cache"))

device = "cuda"
MODEL = "microsoft/deberta-v3-base"
df = pd.read_csv(os.path.join(BASE, "data", "qevasion_3class.csv"))
tr = df[df.split == "train"].drop_duplicates(subset=["text_a", "text_b"]).head(16)
tok = AutoTokenizer.from_pretrained(MODEL)
ds = QEDataset(tr.reset_index(drop=True), tok)
batch = {k: v.unsqueeze(0) if v.dim() == 1 else v for k, v in ds[0].items()}
batch = {k: torch.stack([ds[i][k] for i in range(4)]).to(device) for k in ds[0].keys()}
labels = batch.pop("labels")

cnt = np.array([4, 8, 4], dtype=float)
w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float).to(device)
print("class weights", w.cpu().numpy())

for amp in [False, True]:
    for cw in [False, True]:
        set_seed(42)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, num_labels=3, id2label={i: l for i, l in enumerate(CLARITY_ORDER)},
            label2id={l: i for i, l in enumerate(CLARITY_ORDER)}).to(device)
        lossf = nn.CrossEntropyLoss(weight=w if cw else None)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(**batch).logits
            loss = lossf(logits.float(), labels)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        gnorm = torch.norm(torch.stack([torch.norm(g.detach().float()) for g in grads])).item()
        nan_par = sum(int(torch.isnan(p).sum()) for p in model.parameters())
        print(f"amp={amp!s:5s} class_weight={cw!s:5s} loss={loss.item():.6f} "
              f"logits_nan={int(torch.isnan(logits).sum())} grad_norm={gnorm:.4f} "
              f"grad_nan={any(torch.isnan(g).any() for g in grads)} param_nan={nan_par}")
        del model, opt
        torch.cuda.empty_cache()
