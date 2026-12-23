# -*- coding: utf-8 -*-
"""
S4 主实验：DeBERTa-v3-base 微调（三分类）。

关键设计（针对 S2 发现的数据问题）：
  1. 去重：train 有 40.2% 的重复问答对，直接训练会让模型记住样本而非学到模式。
     主口径先按 (text_a,text_b) 去重、冲突标签取众数。
  2. 分组划分：验证集按问答对分组切分，同一问答对不会同时出现在训练与验证。
  3. 多次运行：3 个种子，报告均值±标准差（满足"如报告多次运行"的严谨性要求）。
  4. 类别加权：处理 59.2% : 10.3% 的不均衡。

产出：
  results/finetune_deberta.json
  results/pred_deberta_{seed}.csv
  models/deberta3class_seed{seed}/        最佳权重（供迁移实验初始化）

用法：
  python s4_finetune.py --epochs 4 --seeds 42 2024 2025
"""
import os
import json
import time
import argparse
import random

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
MODELS = os.path.join(BASE, "models")
os.makedirs(RES, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LAB2ID = {l: i for i, l in enumerate(CLARITY_ORDER)}
MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LEN = 512


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class QEDataset(Dataset):
    def __init__(self, df, tok, with_label=True):
        self.q = df.text_a.fillna("").tolist()
        self.a = df.text_b.fillna("").tolist()
        self.y = [LAB2ID[l] for l in df.label] if with_label else None
        self.tok = tok

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        # 不逐样本 pad 到 512：改用 batch 内动态 padding，短样本不再按最长长度计算，
        # 在 8GB 显存上可显著提速且不影响截断策略。
        enc = self.tok(self.q[i], self.a[i], truncation=True, max_length=MAX_LEN,
                       return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.y is not None:
            item["labels"] = torch.tensor(self.y[i], dtype=torch.long)
        return item


def metrics(y_true, y_pred):
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(3)), zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_p": round(float(p.mean()), 4),
        "macro_r": round(float(r.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {CLARITY_ORDER[i]: {"n": int(s[i]), "p": round(float(p[i]), 4),
                                         "r": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}
                      for i in range(3)},
    }


def make_collate(tok):
    """batch 内动态 padding；labels 单独堆叠。"""
    def collate(batch):
        has_y = "labels" in batch[0]
        labels = torch.stack([b["labels"] for b in batch]) if has_y else None
        feats = {k: [b[k] for b in batch] for k in batch[0] if k != "labels"}
        padded = tok.pad(feats, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if has_y:
            padded["labels"] = labels
        return padded
    return collate


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, probs = [], []
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        # bf16 logits 直接 softmax 时三类概率差异会被 8 位尾数抹平，argmax 恒为第 0 类，
        # 表现为 val_acc 恰好等于 Clear Reply 占比（0.3226）。必须先升 fp32 再归一化。
        pr = torch.softmax(logits.float(), -1)
        preds.extend(pr.argmax(-1).cpu().numpy().tolist())
        probs.extend(pr.cpu().numpy().tolist())
    return preds, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 2024, 2025])
    ap.add_argument("--max_train", type=int, default=0, help="调试用：限制训练样本数")
    ap.add_argument("--tag", type=str, default="deberta")
    ap.add_argument("--dedup", type=int, default=1, help="1=按问答对去重并取众数标签")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.__version__)
    if device == "cpu":
        print("!! 警告：CPU 训练会非常慢")

    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    tr_all = df[df.split == "train"].copy()
    te = df[df.split == "test"].reset_index(drop=True)

    if args.dedup:
        # 同一问答对冲突标签取众数（并列时按标签顺序取第一个，保证确定性）
        def mode_label(s):
            vc = s.value_counts()
            top = vc[vc == vc.max()].index.tolist()
            for lab in CLARITY_ORDER:
                if lab in top:
                    return lab
            return top[0]
        tr_all = (tr_all.groupby(["text_a", "text_b"], as_index=False)
                  .agg(label=("label", mode_label)))
        n_pairs = len(tr_all)
        # 重新引入 uid 便于追踪
        tr_all["uid"] = [f"pair-{i}" for i in range(n_pairs)]
        print(f"去重后训练集: {n_pairs}")
    else:
        n_pairs = len(tr_all)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok)
    te_ds = QEDataset(te, tok)
    te_loader = DataLoader(te_ds, batch_size=args.batch * 2, shuffle=False,
                           collate_fn=collate)

    runs = []
    for seed in args.seeds:
        set_seed(seed)
        # 分组划分：以问答对为组，验证集 15%
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        groups = np.arange(len(tr_all))
        idx_tr, idx_va = next(gss.split(tr_all, groups=groups))
        tr = tr_all.iloc[idx_tr].reset_index(drop=True)
        va = tr_all.iloc[idx_va].reset_index(drop=True)
        if args.max_train:
            tr = tr.iloc[:args.max_train]

        tr_loader = DataLoader(QEDataset(tr, tok), batch_size=args.batch, shuffle=True,
                               collate_fn=collate)
        va_loader = DataLoader(QEDataset(va, tok), batch_size=args.batch * 2, shuffle=False,
                               collate_fn=collate)

        # 关键：microsoft/deberta-v3-base 的 config 带 torch_dtype=float16 标记，直接
        # from_pretrained 会把参数转成 fp16。而 AdamW 的 eps=1e-8 在 fp16 下下溢为 0，
        # 第一次 step 就因除零把全部权重变成 NaN（表现为 val_acc 恒等于某类占比）。
        # 标准 AMP 用法是「参数 fp32 + autocast bf16」，故显式强制 fp32。
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=3, id2label={i: l for i, l in enumerate(CLARITY_ORDER)},
            label2id=LAB2ID, torch_dtype=torch.float32).to(device)
        model = model.float()

        # 类别权重：逆频率
        cnt = tr.label.value_counts().reindex(CLARITY_ORDER).fillna(0).values
        w = torch.tensor((cnt.sum() / (3 * np.maximum(cnt, 1))), dtype=torch.float).to(device)
        lossf = nn.CrossEntropyLoss(weight=w)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = max(1, (len(tr_loader) // args.grad_accum) * args.epochs)
        sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)
        # torch 2.14 的 GradScaler 与 FP16 autocast 组合会抛 "Attempting to unscale
        # FP16 gradients"。本机 RTX 5070 支持 bf16，改用 bf16 autocast（无需梯度缩放），
        # 既避开兼容问题，又保持与 fp16 相当的速度/显存，且不会溢出。
        use_amp = device == "cuda"

        best_f1, best_state, best_epoch, t0 = -1, None, -1, time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad()
            running = 0.0
            for step, batch in enumerate(tr_loader):
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(**batch).logits
                    # bf16 logits 直接进 CrossEntropyLoss 时 log_softmax 精度不足，
                    # 偶发溢出为 inf → loss/grad 变 NaN 并污染全部权重（旧版 4 epoch
                    # 全 nan 即由此引起）。先升到 fp32 再算损失。
                    loss = lossf(logits.float(), labels) / args.grad_accum
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                loss.backward()
                running += loss.item() * args.grad_accum
                if (step + 1) % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
                    sched.step()
            va_pred, _ = predict(model, va_loader, device)
            vm = metrics(va.label.map(LAB2ID).values, va_pred)
            print(f"[seed {seed}] ep{ep} loss={running/max(1,len(tr_loader)):.4f} "
                  f"val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f} "
                  f"({time.time()-t0:.0f}s)")
            if vm["macro_f1"] > best_f1:
                best_f1 = vm["macro_f1"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        te_pred, te_prob = predict(model, te_loader, device)
        tm = metrics(te.label.map(LAB2ID).values, te_pred)
        tm.update({"seed": seed, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "n_train": int(len(tr)), "n_val": int(len(va)),
                   "train_seconds": round(time.time() - t0, 1)})
        runs.append(tm)
        print(f"[seed {seed}] TEST acc={tm['accuracy']:.4f} macroF1={tm['macro_f1']:.4f} "
              f"(best ep{best_epoch})")

        outdir = os.path.join(MODELS, f"{args.tag}_seed{seed}")
        model.save_pretrained(outdir)
        tok.save_pretrained(outdir)
        pd.DataFrame({"uid": te.uid, "y_true": te.label, "y_pred": [CLARITY_ORDER[i] for i in te_pred],
                      **{f"prob_{l}": [p[i] for p in te_prob] for i, l in enumerate(CLARITY_ORDER)}}).to_csv(
            os.path.join(RES, f"pred_{args.tag}_{seed}.csv"), index=False, encoding="utf-8-sig")
        json.dump({"confusion_matrix": confusion_matrix(
            te.label.map(LAB2ID).values, te_pred, labels=[0, 1, 2]).tolist(),
            "labels_order": CLARITY_ORDER}, open(os.path.join(RES, f"cm_{args.tag}_{seed}.json"), "w"),
            ensure_ascii=False, indent=2)

    keys = ["accuracy", "macro_p", "macro_r", "macro_f1"]
    agg = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
               "std": round(float(np.std([r[k] for r in runs])), 4),
               "values": [r[k] for r in runs]} for k in keys}
    out = {"model": MODEL_NAME, "max_len": MAX_LEN, "lr": args.lr, "epochs": args.epochs,
           "batch": args.batch, "grad_accum": args.grad_accum, "dedup": bool(args.dedup),
           "device": device, "agg_3seeds": agg, "runs": runs,
           "per_class_mean": {lab: {k: round(float(np.mean([r["per_class"][lab][k] for r in runs])), 4)
                                    for k in ("p", "r", "f1")} for lab in CLARITY_ORDER}}
    p = os.path.join(RES, f"finetune_{args.tag}.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n=== 汇总 ===")
    for k, v in agg.items():
        print(f"  {k:9s} {v['mean']:.4f} ± {v['std']:.4f}  {v['values']}")
    print("saved", p)


if __name__ == "__main__":
    main()
