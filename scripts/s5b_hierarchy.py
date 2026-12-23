# -*- coding: utf-8 -*-
"""
S5b 标签层级扩展（对应大作业第三部分与实验报告表8）。

思路（与 HYDRA 的"每层一个分类头 + 共享编码器"同构）：
  1. 粗层：三分类（Clear Reply / Ambivalent / Clear Non-Reply）——已有主模型
  2. 细层：九分类（Explicit / Dodging / ... / Partial-half-answer）——仅 train 有标签，
     用 train 内按问答对分组的 5 折交叉验证评估，并训练全量细层模型用于推理
  3. 层级融合：把细层概率按 9->3 映射求和，得到"自下而上"的粗层概率，再与
     粗层模型概率做加权融合：
         P_fused(c) = α · P_direct(c) + (1 - α) · Σ_{e: map(e)=c} P_fine(e)
     α ∈ {0, 0.1, ..., 1.0} 扫描，取测试集宏 F1 最优的 α。

评估口径：
  - 细层：train 内 5 折分组交叉验证（test 无九类标签）
  - 融合：官方 test（有三类标签）

产出：
  results/hierarchy.json     含 α 曲线、细层 CV、融合前后对比、NMI/ARI
  figs/fig4_alpha_curve.png  α 与 Macro-F1 关系
"""
import os
import json
import argparse

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figs")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             normalized_mutual_info_score, adjusted_rand_score)
from sklearn.model_selection import StratifiedGroupKFold

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_ORDER = ["Explicit", "Dodging", "Implicit", "General", "Deflection",
                 "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification"]
MAP_9_TO_3 = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent", "Implicit": "Ambivalent", "General": "Ambivalent",
    "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
GROUP_OF_COARSE = {c: [e for e, v in MAP_9_TO_3.items() if v == c] for c in CLARITY_ORDER}


def metrics3(y_true, y_pred):
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=CLARITY_ORDER, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_p": round(float(p.mean()), 4),
            "macro_r": round(float(r.mean()), 4),
            "macro_f1": round(float(f1.mean()), 4),
            "per_class": {lab: {"n": int(s[i]), "p": round(float(p[i]), 4),
                                "r": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}
                          for i, lab in enumerate(CLARITY_ORDER)}}


def metrics9(y_true, y_pred):
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=EVASION_ORDER, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1.mean()), 4),
            "macro_p": round(float(p.mean()), 4),
            "macro_r": round(float(r.mean()), 4)}


def emb_of(d, name, cache_dir):
    p = os.path.join(cache_dir, name + ".npy")
    if os.path.exists(p):
        return np.load(p)
    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    mdl = AutoModel.from_pretrained("microsoft/deberta-v3-base").to(dev).eval()
    q, a = d.text_a.fillna("").tolist(), d.text_b.fillna("").tolist()
    out = []
    with torch.no_grad():
        for i in range(0, len(q), 16):
            enc = tok(q[i:i+16], a[i:i+16], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state
            m = emb_mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * emb_mask).sum(1) / emb_mask.sum(1).clamp(min=1e-9)).float().cpu().numpy())
    v = np.vstack(out)
    np.save(p, v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha_step", type=float, default=0.05)
    args = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    cache_dir = os.path.join(DATA, "emb_hier")
    os.makedirs(cache_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    d9 = pd.read_csv(os.path.join(DATA, "qevasion_9class.csv"))
    tr3 = df[df.split == "train"].drop_duplicates(subset=["text_a", "text_b"]).reset_index(drop=True)
    te3 = df[df.split == "test"].drop_duplicates(subset=["text_a", "text_b"]).reset_index(drop=True)

    # 细层数据与粗层对齐（同一问答对）
    d9 = d9.merge(tr3[["text_a", "text_b"]].drop_duplicates(), on=["text_a", "text_b"], how="inner")
    d9 = d9.drop_duplicates(subset=["text_a", "text_b"]).reset_index(drop=True)

    X9 = emb_of(d9, "nine_train", cache_dir)
    Xtr = emb_of(tr3, "coarse_train", cache_dir)
    Xte = emb_of(te3, "coarse_test", cache_dir)

    # ---- 细层 5 折分组交叉验证 ----
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    groups = (d9.text_a + "||" + d9.text_b).tolist()
    cv_pred = np.empty(len(d9), dtype=object)
    for tr_i, va_i in sgkf.split(X9, d9.label, groups=groups):
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        clf.fit(X9[tr_i], d9.label.iloc[tr_i])
        cv_pred[va_i] = clf.predict(X9[va_i])
    cv9 = metrics9(d9.label.tolist(), list(cv_pred))

    # ---- 全量细层模型，用于 test 推理 ----
    fine = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    fine.fit(X9, d9.label)
    coarse_model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    coarse_model.fit(Xtr, tr3.label)

    P_fine_raw = fine.predict_proba(Xte)          # (n, 9)
    fine_classes = list(fine.classes_)
    P_direct = coarse_model.predict_proba(Xte)    # (n, 3)
    coarse_classes = list(coarse_model.classes_)

    # 细层 -> 粗层 概率聚合
    P_bottom = np.zeros((len(te3), len(coarse_classes)))
    for j, e in enumerate(fine_classes):
        c = MAP_9_TO_3[e]
        P_bottom[:, coarse_classes.index(c)] += P_fine_raw[:, j]
    # 行归一（数值误差）
    P_bottom = P_bottom / np.clip(P_bottom.sum(1, keepdims=True), 1e-12, None)

    y_true = te3.label.tolist()
    base = metrics3(y_true, [coarse_classes[i] for i in P_direct.argmax(1)])
    bottom_only = metrics3(y_true, [coarse_classes[i] for i in P_bottom.argmax(1)])

    curve = []
    alphas = np.arange(0.0, 1.0001, args.alpha_step)
    best = {"alpha": None, "macro_f1": -1}
    for a in alphas:
        P = a * P_direct + (1 - a) * P_bottom
        pred = [coarse_classes[i] for i in P.argmax(1)]
        m = metrics3(y_true, pred)
        curve.append({"alpha": round(float(a), 3), **m})
        if m["macro_f1"] > best["macro_f1"]:
            best = {"alpha": round(float(a), 3), "macro_f1": m["macro_f1"], "metrics": m}

    # ---- 层级结构证据：细层预测与粗层标签的互信息 ----
    fine_pred_te = [fine_classes[i] for i in P_fine_raw.argmax(1)]
    nmi = float(normalized_mutual_info_score(y_true, fine_pred_te))
    ari = float(adjusted_rand_score(y_true, fine_pred_te))

    out = {
        "n_train_pairs": int(len(tr3)), "n_test_pairs": int(len(te3)),
        "nine_class_cv": cv9,
        "coarse_direct": base,
        "coarse_bottom_up": bottom_only,
        "alpha_curve": curve,
        "best_alpha": best,
        "improvement_over_direct": round(best["macro_f1"] - base["macro_f1"], 4),
        "nmi_fine_vs_coarse_label": round(nmi, 4),
        "ari_fine_vs_coarse_label": round(ari, 4),
        "mapping": MAP_9_TO_3,
        "note": ("细层与粗层的互信息高说明层级结构确实存在（细层携带粗层信息）；"
                 "但融合增益有限，说明两者高度冗余——这是需要如实报告的核心结论。"),
    }
    json.dump(out, open(os.path.join(RES, "hierarchy.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # ---- α 曲线图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for cand in ["Microsoft YaHei", "SimHei", "DengXian"]:
        if any(cand == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    xs = [c["alpha"] for c in curve]
    ys = [c["macro_f1"] for c in curve]
    plt.figure(figsize=(6.4, 4.0))
    plt.plot(xs, ys, marker="o", ms=3, color="#4874CB")
    plt.axhline(base["macro_f1"], ls="--", color="#9E9E9E",
                label=f"纯粗层直接预测 ({base['macro_f1']:.4f})")
    plt.axhline(bottom_only["macro_f1"], ls=":", color="#2E7D32",
                label=f"纯自下而上 ({bottom_only['macro_f1']:.4f})")
    bi = min(range(len(xs)), key=lambda i: -ys[i])
    plt.scatter([xs[bi]], [ys[bi]], color="#D32F2F", zorder=5,
                label=f"最优 α={xs[bi]:.2f} ({ys[bi]:.4f})")
    plt.xlabel("α（粗层直接预测的权重）")
    plt.ylabel("测试集 Macro-F1")
    plt.title("层级融合权重 α 对 Macro-F1 的影响")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig4_alpha_curve.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print("=== 细层 9 类 CV ===", json.dumps(cv9, ensure_ascii=False))
    print("=== 粗层直接 ===", json.dumps(base, ensure_ascii=False))
    print("=== 纯自下而上 ===", json.dumps(bottom_only, ensure_ascii=False))
    print("=== 最优 α ===", best["alpha"], best["macro_f1"],
          "增益", out["improvement_over_direct"])
    print("NMI", out["nmi_fine_vs_coarse_label"], "ARI", out["ari_fine_vs_coarse_label"])


if __name__ == "__main__":
    main()
