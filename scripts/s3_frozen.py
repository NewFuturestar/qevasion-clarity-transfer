# -*- coding: utf-8 -*-
"""
S3 基线二：预训练表示（冻结编码器）+ 逻辑回归。

对应实验报告表3「预训练表示（冻结）」一行，并用于回答
"预训练提升来自哪里" —— 冻结表示只换掉了 TF-IDF 的表面特征，
参数量与训练目标均未变化，因此两者之差即为"上下文语义表示"的净贡献。

产出：
  results/baseline_frozen.json
  results/pred_frozen.csv
  data/emb_<model>_<split>.npy   （缓存，避免重复前向）
"""
import os
import json
import time

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 512
BATCH = 8


def encode(texts, tokenizer, model, device):
    vecs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i + BATCH]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN,
                            return_tensors="pt").to(device)
            out = model(**enc)
            h = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            # 均值池化（排除 padding）
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vecs.append(v.float().cpu().numpy())
    return np.vstack(vecs)


def metrics(y_true, y_pred, labels=CLARITY_ORDER):
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_p": round(float(p.mean()), 4),
        "macro_r": round(float(r.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {lab: {"n": int(s[i]), "p": round(float(p[i]), 4),
                            "r": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}
                      for i, lab in enumerate(labels)},
    }


def main():
    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| torch", torch.__version__)
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL).to(device)

    def cache(name, texts):
        p = os.path.join(DATA, f"emb_{name}.npy")
        if os.path.exists(p):
            print("cache hit", p)
            return np.load(p)
        t0 = time.time()
        v = encode(texts, tok, mdl, device)
        np.save(p, v)
        print(f"encoded {name}: {v.shape} in {time.time()-t0:.1f}s")
        return v

    Xtr = cache("frozen_train", (tr.text_a + " [SEP] " + tr.text_b).tolist())
    Xte = cache("frozen_test", (te.text_a + " [SEP] " + te.text_b).tolist())

    runs = []
    for seed in (42, 2024, 2025):
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced",
                                 random_state=seed)
        clf.fit(Xtr, tr.label)
        pred = clf.predict(Xte)
        m = metrics(te.label.values, pred)
        m["seed"] = seed
        runs.append(m)
    keys = ["accuracy", "macro_p", "macro_r", "macro_f1"]
    agg = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
               "std": round(float(np.std([r[k] for r in runs])), 4)} for k in keys}

    out = {
        "model": MODEL, "max_len": MAX_LEN, "pooling": "mean",
        "device": device,
        "agg_3seeds": agg,
        "runs": runs,
        "per_class_seed42": runs[0]["per_class"],
        "confusion_matrix_seed42": confusion_matrix(
            te.label.values, LogisticRegression(max_iter=3000, class_weight="balanced",
                                                random_state=42).fit(Xtr, tr.label).predict(Xte),
            labels=CLARITY_ORDER).tolist(),
        "labels_order": CLARITY_ORDER,
    }
    json.dump(out, open(os.path.join(RES, "baseline_frozen.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    # 预测文件
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42).fit(Xtr, tr.label)
    pd.DataFrame({"uid": te.uid, "y_true": te.label, "y_pred": clf.predict(Xte)}).to_csv(
        os.path.join(RES, "pred_frozen.csv"), index=False, encoding="utf-8-sig")

    print("=== 冻结表示 ===")
    for k, v in agg.items():
        print(f"  {k:9s} {v['mean']:.4f} ± {v['std']:.4f}")
    for lab, v in runs[0]["per_class"].items():
        print(f"  {lab:16s} n={v['n']:4d} P={v['p']:.4f} R={v['r']:.4f} F1={v['f1']:.4f}")


if __name__ == "__main__":
    main()
