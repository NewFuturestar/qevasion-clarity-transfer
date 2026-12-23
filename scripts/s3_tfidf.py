# -*- coding: utf-8 -*-
"""
S3 基线一：TF-IDF + 逻辑回归。

用途：
  - 表3 第二行（TF-IDF 文本表示）
  - 回答"TF-IDF 依赖什么表面特征"这一问：用 top 加权 n-gram 举证

产出：
  results/baseline_tfidf.json     指标 + top 特征
  results/pred_tfidf.csv          测试集预测（复现物）

口径说明：
  - 主口径：官方 train / test 划分，test 只有 3 类标签
  - 附加口径：按问答对去重后训练（避免同一问答对跨划分泄漏），用于对照
  - 多次运行：固定 3 个随机种子（LR 在 lbfgs 下确定，种子仅影响去重与划分重采样），
    报告均值±标准差
"""
import os
import json

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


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


def build_text(df):
    return (df.text_a.fillna("") + " [SEP] " + df.text_b.fillna("")).tolist()


def run(df, tag, dedup=False, seeds=(42, 2024, 2025)):
    tr = df[df.split == "train"].copy()
    te = df[df.split == "test"].copy()
    if dedup:
        tr = tr.drop_duplicates(subset=["text_a", "text_b"]).copy()
        te = te.drop_duplicates(subset=["text_a", "text_b"]).copy()
    Xtr_txt, Xte_txt = build_text(tr), build_text(te)
    results = []
    for seed in seeds:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000,
                              sublinear_tf=True, strip_accents=None, lowercase=True)
        Xtr = vec.fit_transform(Xtr_txt)
        Xte = vec.transform(Xte_txt)
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                 solver="lbfgs", random_state=seed, n_jobs=-1)
        clf.fit(Xtr, tr.label)
        pred = clf.predict(Xte)
        m = metrics(te.label.values, pred)
        m["seed"] = seed
        m["n_train"] = int(len(tr))
        m["n_test"] = int(len(te))
        m["n_features"] = int(Xtr.shape[1])
        results.append(m)
        if seed == seeds[0]:
            best = (pred, clf, vec, te)
    keys = ["accuracy", "macro_p", "macro_r", "macro_f1"]
    agg = {k: {"mean": round(float(np.mean([r[k] for r in results])), 4),
               "std": round(float(np.std([r[k] for r in results])), 4)} for k in keys}
    # top 特征（按绝对值最大的系数，取第一类的正负向各 15 个）
    vec = best[2]
    clf = best[1]
    feats = np.array(vec.get_feature_names_out())
    top = {}
    for ci, lab in enumerate(clf.classes_):
        coef = clf.coef_[ci]
        idx = np.argsort(coef)
        top[lab] = {
            "pos": [str(x) for x in feats[idx[-15:]][::-1]],
            "neg": [str(x) for x in feats[idx[:15]]],
        }
    out = {
        "tag": tag,
        "dedup": dedup,
        "agg_3seeds": agg,
        "runs": results,
        "per_class_seed42": results[0]["per_class"],
        "confusion_matrix_seed42": confusion_matrix(
            best[3].label.values, best[0], labels=CLARITY_ORDER).tolist(),
        "labels_order": CLARITY_ORDER,
        "top_features": top,
    }
    pd.DataFrame({"uid": best[3].uid.values, "y_true": best[3].label.values,
                  "y_pred": best[0]}).to_csv(
        os.path.join(RES, f"pred_tfidf{'_dedup' if dedup else ''}.csv"),
        index=False, encoding="utf-8-sig")
    return out


def main():
    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    res = {"official": run(df, "official", dedup=False),
           "dedup": run(df, "dedup", dedup=True)}
    json.dump(res, open(os.path.join(RES, "baseline_tfidf.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    for k in res:
        a = res[k]["agg_3seeds"]
        print(f"=== TF-IDF ({k}) ===")
        print("  Acc", a["accuracy"], " Macro-F1", a["macro_f1"],
              " Macro-P", a["macro_p"], " Macro-R", a["macro_r"])
        print("  n_train", res[k]["runs"][0]["n_train"], "n_test", res[k]["runs"][0]["n_test"],
              "features", res[k]["runs"][0]["n_features"])
    print("\n=== 每类（official, seed42）===")
    for lab, v in res["official"]["per_class_seed42"].items():
        print(f"  {lab:16s} n={v['n']:4d} P={v['p']:.4f} R={v['r']:.4f} F1={v['f1']:.4f}")
    print("\n=== TF-IDF 高权重特征（Clear Reply 正向 / 负向 前8）===")
    t = res["official"]["top_features"]["Clear Reply"]
    print("  pos:", t["pos"][:8])
    print("  neg:", t["neg"][:8])


if __name__ == "__main__":
    main()
