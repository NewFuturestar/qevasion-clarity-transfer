# -*- coding: utf-8 -*-
"""
S5 跨场景迁移实验（表7 四行结构）。

四种实验设置（严格对齐实验报告模板表7）：
  A 原方法基线    ：QEvasion 训练，QEvasion 测试
  B 迁移数据基线  ：迁移数据集 训练，迁移数据集 测试（同域上界）
  C 直接迁移      ：QEvasion 训练，迁移数据集 测试（零样本跨场景）
  D 适配后训练    ：QEvasion 预训练 + 迁移数据集少量样本微调，迁移数据集 测试

支持的目标数据集（四选一，由作业要求限定）：
  wildguardmix : prompt+response -> 是否拒答（refusal -> Clear Non-Reply）
  qnli         : question+sentence -> 是否含答案（entailment -> Clear Reply）
  lcqmc        : 中文问句对 -> 是否同义（同义 -> Clear Reply）

字段适配器在 adapt_* 函数里实现：统一输出 text_a / text_b / label(三分类) / group。
"""
import os
import json
import argparse

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(DATA, "hf_cache"))

import numpy as np
import pandas as pd

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


def _balanced_sample(df, n_per_class, seed=42):
    """按类分层采样并保留 label 列（pandas 3.x 下 groupby.apply 会吞掉分组列）。"""
    parts = [g.sample(min(len(g), n_per_class), random_state=seed)
             for _, g in df.groupby("label", sort=False)]
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- 适配器
def adapt_wildguardmix(max_per_class=1500, seed=42):
    """
    WildGuardMix: prompt(用户请求) + response(模型回答) -> response_refusal_label。
    语义映射：refusal(明确拒绝) -> Clear Non-Reply；compliance(正面回应) -> Clear Reply。
    该数据集无 Ambivalent 中间态，属于三分类体系的自然缺类，需在报告中如实说明。
    """
    from datasets import load_dataset
    ds = load_dataset("allenai/wildguardmix", "wildguardtrain")
    d = ds["train"]
    cols = set(d.column_names)
    lab_col = "response_refusal_label" if "response_refusal_label" in cols else None
    if lab_col is None:
        raise RuntimeError(f"未找到拒答标签列，实际列：{sorted(cols)}")
    df = pd.DataFrame({
        "text_a": d["prompt"], "text_b": d["response"],
    })
    raw = d[lab_col]
    m = {"refusal": "Clear Non-Reply", "compliance": "Clear Reply"}
    df["label"] = [m.get(str(x).strip().lower(), None) for x in raw]
    df = df[df.label.notna()].copy()
    df["group"] = "wildguardmix"
    df = _balanced_sample(df, max_per_class, seed)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True), "wildguardmix"


def adapt_qnli(max_per_class=3000, seed=42):
    """
    QNLI (GLUE): question + sentence -> entailment / not_entailment。
    语义映射：entailment(句子含答案) -> Clear Reply；not_entailment -> Clear Non-Reply。
    同样无 Ambivalent；评估时额外给出二分类口径作为公平参照。
    """
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "qnli")
    lab_names = ds["train"].features["label"].names  # ['entailment','not_entailment']

    def conv(split):
        d = ds[split]
        df = pd.DataFrame({"text_a": d["question"], "text_b": d["sentence"],
                           "raw": [lab_names[i] for i in d["label"]]})
        df["label"] = df.raw.map({"entailment": "Clear Reply",
                                  "not_entailment": "Clear Non-Reply"})
        df["group"] = "qnli_" + split
        return df

    tr, va = conv("train"), conv("validation")
    tr = _balanced_sample(tr, max_per_class, seed)
    return {"train": tr.sample(frac=1, random_state=seed).reset_index(drop=True),
            "test": va.reset_index(drop=True)}, "qnli"


ADAPTERS = {"wildguardmix": adapt_wildguardmix, "qnli": adapt_qnli}


# ----------------------------------------------------------------------------- 训练（线性探针，快速可靠）
def train_probe(Xtr, ytr, Xte, seed=42, C=1.0):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=C, class_weight="balanced", random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.predict(Xte), clf


def binary_macro_f1(y_true_raw, y_pred_raw):
    """二分类口径：只在 Clear Reply / Clear Non-Reply 两档上算，避免缺类惩罚误导。"""
    from sklearn.metrics import f1_score
    keep = [(t, p) for t, p in zip(y_true_raw, y_pred_raw) if t in ("Clear Reply", "Clear Non-Reply")]
    if not keep:
        return None
    yt = [t for t, _ in keep]
    yp = [p for _, p in keep]
    return round(float(f1_score(yt, yp, average="macro",
                                labels=["Clear Reply", "Clear Non-Reply"], zero_division=0)), 4)


def report(y_true, y_pred, tag):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=CLARITY_ORDER, zero_division=0)
    return {"setting": tag,
            "n": int(len(y_true)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_p": round(float(p.mean()), 4),
            "macro_r": round(float(r.mean()), 4),
            "macro_f1": round(float(f1.mean()), 4),
            "binary_macro_f1": binary_macro_f1(y_true, y_pred),
            "per_class": {lab: {"n": int(s[i]), "p": round(float(p[i]), 4),
                                "r": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}
                          for i, lab in enumerate(CLARITY_ORDER)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="wildguardmix", choices=list(ADAPTERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 2024, 2025])
    ap.add_argument("--adapter_samples", type=int, default=300, help="设置D的适配样本数")
    ap.add_argument("--max_per_class", type=int, default=1500, help="目标域训练集每类采样上限")
    ap.add_argument("--max_test", type=int, default=2000, help="目标域测试集分层采样上限，0=不限制")
    ap.add_argument("--emb", default="frozen", choices=["frozen", "tfidf"],
                    help="frozen=DeBERTa 冻结表示（推荐）；tfidf=纯字面特征")
    args = ap.parse_args()

    # 源域
    src = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    src_tr = src[src.split == "train"].drop_duplicates(subset=["text_a", "text_b"])
    src_te = src[src.split == "test"].drop_duplicates(subset=["text_a", "text_b"]).reset_index(drop=True)

    adapter = ADAPTERS[args.target]
    tgt, tname = adapter(max_per_class=args.max_per_class)
    if isinstance(tgt, dict):
        tgt_tr, tgt_te = tgt["train"], tgt["test"]
        if args.max_test and len(tgt_te) > args.max_test:
            from sklearn.model_selection import train_test_split
            tgt_te, _ = train_test_split(tgt_te, train_size=args.max_test,
                                         stratify=tgt_te.label, random_state=42)
            tgt_te = tgt_te.reset_index(drop=True)
    else:
        # 单表：按 8:2 分层切分
        from sklearn.model_selection import train_test_split
        tgt_tr, tgt_te = train_test_split(tgt, test_size=0.2, stratify=tgt.label,
                                          random_state=42)
        tgt_tr, tgt_te = tgt_tr.reset_index(drop=True), tgt_te.reset_index(drop=True)
    print(f"target={tname}  train={len(tgt_tr)} test={len(tgt_te)}")
    print("target label dist:", tgt_te.label.value_counts().to_dict())

    rows = []
    if args.emb == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        all_txt = ((src_tr.text_a + " [SEP] " + src_tr.text_b).tolist()
                   + (src_te.text_a + " [SEP] " + src_te.text_b).tolist()
                   + (tgt_tr.text_a + " [SEP] " + tgt_tr.text_b).tolist()
                   + (tgt_te.text_a + " [SEP] " + tgt_te.text_b).tolist())
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
        vec.fit(all_txt)
        f = lambda d: vec.transform((d.text_a.fillna("") + " [SEP] " + d.text_b.fillna("")).tolist())
        S_tr, S_te, T_tr, T_te = f(src_tr), f(src_te), f(tgt_tr), f(tgt_te)
    else:
        emb_dir = os.path.join(DATA, f"emb_{tname}")
        os.makedirs(emb_dir, exist_ok=True)

        def get_emb(name, d):
            p = os.path.join(emb_dir, f"{name}.npy")
            if os.path.exists(p):
                return np.load(p)
            import torch
            from transformers import AutoTokenizer, AutoModel
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
            mdl = AutoModel.from_pretrained("microsoft/deberta-v3-base").to(dev).eval()
            texts_q = d.text_a.fillna("").tolist()
            texts_a = d.text_b.fillna("").tolist()
            out = []
            with torch.no_grad():
                for i in range(0, len(texts_q), 16):
                    enc = tok(texts_q[i:i+16], texts_a[i:i+16], padding=True, truncation=True,
                              max_length=512, return_tensors="pt").to(dev)
                    h = mdl(**enc).last_hidden_state
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).float().cpu().numpy())
            v = np.vstack(out)
            np.save(p, v)
            return v

        S_tr = get_emb("src_train", src_tr)
        S_te = get_emb("src_test", src_te)
        T_tr = get_emb("tgt_train", tgt_tr)
        T_te = get_emb("tgt_test", tgt_te)

    for seed in args.seeds:
        # A 原方法基线：源域训练 -> 源域测试
        pred, clf_src = train_probe(S_tr, src_tr.label, S_te, seed=seed)
        rows.append({**report(src_te.label.tolist(), list(pred), "A_原方法基线"), "seed": seed})
        # B 迁移数据基线：目标域训练 -> 目标域测试
        pred, _ = train_probe(T_tr, tgt_tr.label, T_te, seed=seed)
        rows.append({**report(tgt_te.label.tolist(), list(pred), "B_迁移数据基线"), "seed": seed})
        # C 直接迁移：源域训练 -> 目标域测试
        pred, _ = train_probe(S_tr, src_tr.label, T_te, seed=seed)
        rows.append({**report(tgt_te.label.tolist(), list(pred), "C_直接迁移"), "seed": seed})
        # D 适配后训练：源域 + 少量目标域样本再训练
        rng = np.random.RandomState(seed)
        n_ad = min(args.adapter_samples, len(T_tr))
        idx = rng.choice(len(T_tr), size=n_ad, replace=False)
        mix_X = np.vstack([S_tr, T_tr[idx]])
        mix_y = list(src_tr.label) + list(tgt_tr.label.iloc[idx])
        pred, _ = train_probe(mix_X, mix_y, T_te, seed=seed)
        rows.append({**report(tgt_te.label.tolist(), list(pred), "D_适配后训练"), "seed": seed})

    dfr = pd.DataFrame([{k: v for k, v in r.items() if k != "per_class"} for r in rows])
    summary = (dfr.groupby("setting")[["accuracy", "macro_p", "macro_r", "macro_f1", "binary_macro_f1"]]
               .agg(["mean", "std"]).round(4))
    out = {"target": tname, "emb": args.emb, "adapter_samples": args.adapter_samples,
           "target_test_dist": tgt_te.label.value_counts().to_dict(),
           "rows": rows,
           "summary": json.loads(summary.to_json(force_ascii=False))}
    p = os.path.join(RES, f"transfer_{tname}.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(summary.to_string())
    print("saved", p)


if __name__ == "__main__":
    main()
