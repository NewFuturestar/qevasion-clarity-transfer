# -*- coding: utf-8 -*-
"""
S3 补充：模板要求"比较 unigram 与 unigram+bigram"。
用与 s3_tfidf.py 完全相同的配置，只改 ngram_range，产出可对照的两组数字。
产出：results/baseline_tfidf_ngram.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


def txt(d):
    return (d.text_a.fillna("") + " [SEP] " + d.text_b.fillna("")).tolist()


def main():
    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    tr, te = df[df.split == "train"], df[df.split == "test"]
    out = {}
    for name, ng in [("unigram", (1, 1)), ("unigram_bigram", (1, 2))]:
        vec = TfidfVectorizer(ngram_range=ng, min_df=2, max_features=60000,
                              sublinear_tf=True, strip_accents=None, lowercase=True)
        Xtr, Xte = vec.fit_transform(txt(tr)), vec.transform(txt(te))
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                 solver="lbfgs", random_state=42, n_jobs=-1)
        clf.fit(Xtr, tr.label)
        pred = clf.predict(Xte)
        p, r, f1, _ = precision_recall_fscore_support(
            te.label.values, pred, labels=ORDER, zero_division=0)
        out[name] = {
            "ngram_range": list(ng),
            "n_features": int(Xtr.shape[1]),
            "accuracy": round(float(accuracy_score(te.label.values, pred)), 4),
            "macro_p": round(float(p.mean()), 4),
            "macro_r": round(float(r.mean()), 4),
            "macro_f1": round(float(f1.mean()), 4),
            "per_class_f1": {lab: round(float(f1[i]), 4) for i, lab in enumerate(ORDER)},
        }
        print(name, out[name])
    out["delta_macro_f1_bigram_minus_unigram"] = round(
        out["unigram_bigram"]["macro_f1"] - out["unigram"]["macro_f1"], 4)
    with open(os.path.join(RES, "baseline_tfidf_ngram.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("delta Macro-F1:", out["delta_macro_f1_bigram_minus_unigram"])


if __name__ == "__main__":
    main()
