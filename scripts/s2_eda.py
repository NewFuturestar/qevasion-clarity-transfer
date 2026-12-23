# -*- coding: utf-8 -*-
"""
S2 探索性数据分析（EDA）：产出实验报告所需的全部统计数字与三张图。

产出：
  results/eda_report.json          所有 EDA 数字（表1、EDA 段落取数来源）
  results/eda_field_profile.csv    字段类型/缺失比例
  figs/fig1_label_dist.png         图1 类别分布（3 类 + 9 类）
  figs/fig2_length_dist.png        图2 长度分布（按 clarity 比较）
  figs/fig3_confusion_placeholder.txt  图3 待训练完成后生成

关键分析点（对齐模板必做项）：
  1. 类别不均衡度量与 Macro-F1 为主的理由
  2. 按总统分组统计
  3. 同源泄漏检查
  4. 标注噪声天花板（重复问答对的标签冲突率 → 可达性能上界）
  5. 数据处理三问：哪个类别最难 / TF-IDF 依赖什么表面特征 / 预训练提升来自哪里
"""
import os
import json
import collections

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体（Windows 自带）
for cand in ["Microsoft YaHei", "SimHei", "DengXian"]:
    if any(cand == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_ORDER = ["Explicit", "Dodging", "Implicit", "General", "Deflection",
                 "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification"]
COLORS = {"Clear Reply": "#2E7D32", "Ambivalent": "#F9A825", "Clear Non-Reply": "#1565C0"}

# 9 类 -> 3 类（由 train 交叉表实证：3448/3448 纯映射）
MAP_9_TO_3 = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent", "Implicit": "Ambivalent", "General": "Ambivalent",
    "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}


def entropy(counts):
    p = np.array(counts, dtype=float)
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def load():
    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv"))
    d9 = pd.read_csv(os.path.join(DATA, "qevasion_9class.csv"))
    return df, d9


def field_profile(df):
    rows = []
    for col in ["uid", "split", "text_a", "text_b", "label", "group", "q_words", "a_words", "ann1", "ann2", "ann3"]:
        s = df[col]
        rows.append({
            "字段": col,
            "类型": str(s.dtype),
            "缺失数": int(s.isna().sum()),
            "缺失比例": round(float(s.isna().mean()), 4),
            "唯一值数": int(s.nunique()),
        })
    prof = pd.DataFrame(rows)
    prof.to_csv(os.path.join(RES, "eda_field_profile.csv"), index=False, encoding="utf-8-sig")
    return rows


def noise_ceiling(tr):
    """标注噪声天花板：同一 (问题,回答) 若标注不一致，任何确定性模型都不可能全部答对。"""
    g = tr.groupby(["text_a", "text_b"]).label
    nun = g.nunique()
    n_pairs = len(nun)
    # 按众数作答时能答对的行数（行级口径）
    maj_correct = 0
    for (q, a), sub in tr.groupby(["text_a", "text_b"]):
        maj_correct += sub.label.value_counts().iloc[0]
    return {
        "n_rows": int(len(tr)),
        "n_unique_pairs": int(n_pairs),
        "duplicate_rows": int(len(tr) - n_pairs),
        "dup_ratio": round(1 - n_pairs / len(tr), 4),
        "conflict_groups": int((nun > 1).sum()),
        "conflict_ratio_of_groups": round(float((nun > 1).mean()), 4),
        "groups_3way_conflict": int((nun == 3).sum()),
        "ceiling_acc_row_level": round(maj_correct / len(tr), 4),
        "ceiling_acc_pair_level": 1.0,
        "note": ("同一问答对存在多标签，等价于不可约标注噪声。行级上限=按众数作答的准确率；"
                 "对唯一问答对去重后，任何确定性模型理论上可 100% 复现众数标签，故 pair 级上限为 1.0。"),
    }


def analyze(df, d9):
    rep = {"field_profile": field_profile(df)}
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    # --- 类别分布与不均衡 ---
    dist = {}
    for name, g in [("train", tr), ("test", te)]:
        vc = g.label.value_counts().reindex(CLARITY_ORDER).fillna(0).astype(int)
        dist[name] = {k: int(v) for k, v in vc.items()}
    imbalance = {}
    for name, g in [("train", tr), ("test", te)]:
        vc = g.label.value_counts()
        imbalance[name] = {
            "max_min_ratio": round(float(vc.max() / vc.min()), 2),
            "majority_share": round(float(vc.max() / vc.sum()), 4),
            "entropy_bits": round(entropy(vc.values), 4),
            "max_entropy_bits": round(float(np.log2(len(vc))), 4),
        }
    rep["clarity_dist"] = dist
    rep["nine_class_dist"] = {k: int(v) for k, v in d9.label.value_counts().items()}
    rep["imbalance"] = imbalance

    # --- 多数类基线（表3 第一行，可直接复算） ---
    maj = te.label.value_counts().idxmax()
    acc = float((te.label == maj).mean())
    # 全预测多数类时：该类的 P=share, R=1, F1=2PR/(P+R)
    p = acc
    f1_maj = 2 * p * 1.0 / (p + 1.0)
    rep["majority_baseline"] = {
        "predict": maj,
        "accuracy": round(acc, 4),
        "macro_p": round(p / 3, 4),
        "macro_r": round(1.0 / 3, 4),
        "macro_f1": round(f1_maj / 3, 4),
        "note": "3 类中仅 1 类非零，另外两类 P/R/F1 均为 0。",
    }

    # --- 长度统计（表1 取数） ---
    lenstats = {}
    for name, g in [("train", tr), ("test", te)]:
        lenstats[name] = {
            "q_words_mean": round(float(g.q_words.mean()), 1),
            "q_words_median": round(float(g.q_words.median()), 1),
            "q_words_p95": round(float(g.q_words.quantile(0.95)), 1),
            "a_words_mean": round(float(g.a_words.mean()), 1),
            "a_words_median": round(float(g.a_words.median()), 1),
            "a_words_p95": round(float(g.a_words.quantile(0.95)), 1),
            "a_words_max": int(g.a_words.max()),
            "missing_q": int((g.text_a.str.len() == 0).sum()),
            "missing_a": int((g.text_b.str.len() == 0).sum()),
        }
    rep["length_stats"] = lenstats

    # --- 按类别比较长度（回答"哪个类别最难"） ---
    by_class = {}
    for lab in CLARITY_ORDER:
        g = tr[tr.label == lab]
        by_class[lab] = {
            "n": int(len(g)),
            "a_words_mean": round(float(g.a_words.mean()), 1),
            "a_words_median": round(float(g.a_words.median()), 1),
            "q_words_mean": round(float(g.q_words.mean()), 1),
        }
    rep["length_by_class"] = by_class

    # --- 按总统分组 ---
    by_pres = {}
    for p_, g in tr.groupby("group"):
        vc = g.label.value_counts()
        by_pres[p_] = {
            "n": int(len(g)),
            "ambivalent_share": round(float(vc.get("Ambivalent", 0) / len(g)), 4),
            "dist": {k: int(v) for k, v in vc.items()},
        }
    rep["by_president"] = by_pres

    # --- 泄漏 / 噪声 ---
    rep["noise_ceiling_train"] = noise_ceiling(tr)
    rep["noise_ceiling_test"] = noise_ceiling(te)
    tr_pairs = set(zip(tr.text_a, tr.text_b))
    te_pairs = set(zip(te.text_a, te.text_b))
    rep["leakage"] = {
        "cross_split_identical_pairs": len(tr_pairs & te_pairs),
        "test_duplicate_rows": int(len(te) - len(te_pairs)),
        "test_group_field_missing": bool((te.group == "UNKNOWN").all()),
        "train_presidents": sorted(tr.group.unique().tolist()),
        "note": ("跨划分无完全相同样本；但 train 内部重复率极高，随机划分会把同一问答对"
                 "分到训练与验证两侧，必须按问答对分组划分或先去重。test 缺总统字段，"
                 "无法做总统层面重叠检查，改用 train 内留一总统验证近似衡量同源风险。"),
    }

    # --- 标注员一致性（test 有三人投票，投的是 9 类，需先映射到 3 类再比） ---
    sub = te.dropna(subset=["ann1"]).copy()
    if len(sub):
        for c in ["ann1", "ann2", "ann3"]:
            sub[c + "_3"] = sub[c].map(lambda x: MAP_9_TO_3.get(x, None) if isinstance(x, str) else None)

        def resolve(row):
            votes = [v for v in (row.ann1_3, row.ann2_3, row.ann3_3) if isinstance(v, str)]
            if not votes:
                return None
            c = collections.Counter(votes)
            top = c.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                return "TIE"
            return top[0][0]

        sub["vote_major"] = sub.apply(resolve, axis=1)
        unanimous = sub[(sub.ann1_3 == sub.ann2_3) & (sub.ann2_3 == sub.ann3_3)]
        valid = sub[sub.vote_major.notna()]
        rep["annotator"] = {
            "n_with_votes": int(len(sub)),
            "n_valid_mapped": int(len(valid)),
            "unanimous_rate": round(float(len(unanimous) / len(sub)), 4),
            "tie_count": int((sub.vote_major == "TIE").sum()),
            "tie_ratio": round(float((sub.vote_major == "TIE").sum() / len(sub)), 4),
            "agreement_with_final": round(float((valid.vote_major == valid.label).mean()), 4),
            "note": ("三人投票映射到 3 类后，一致率与并列率反映主观任务本身的不确定性；"
                     "并列（TIE）比例即三人各执一词的样本占比。"),
        }
    return rep


def fig1(df, d9):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tr = df[df.split == "train"]
    vc = tr.label.value_counts().reindex(CLARITY_ORDER)
    axes[0].barh(CLARITY_ORDER, vc.values, color=[COLORS[c] for c in CLARITY_ORDER])
    for i, v in enumerate(vc.values):
        axes[0].text(v + 20, i, f"{v} ({v/len(tr)*100:.1f}%)", va="center", fontsize=9)
    axes[0].set_title("三分类清晰度标签分布（train, n=3448）")
    axes[0].set_xlabel("样本数")
    axes[0].set_xlim(0, max(vc.values) * 1.25)

    v9 = d9.label.value_counts().reindex(EVASION_ORDER)
    axes[1].barh(range(len(EVASION_ORDER)), v9.values, color="#546E7A")
    axes[1].set_yticks(range(len(EVASION_ORDER)))
    axes[1].set_yticklabels(EVASION_ORDER, fontsize=8)
    axes[1].invert_yaxis()
    for i, v in enumerate(v9.values):
        axes[1].text(v + 10, i, str(int(v)), va="center", fontsize=8)
    axes[1].set_title("九分类回避策略标签分布（train）")
    axes[1].set_xlabel("样本数")
    axes[1].set_xlim(0, max(v9.values) * 1.22)
    plt.tight_layout()
    p = os.path.join(FIGS, "fig1_label_dist.png")
    plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close()
    return p


def fig2(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tr = df[df.split == "train"]
    bins = np.linspace(0, 800, 41)
    for lab in CLARITY_ORDER:
        g = tr[tr.label == lab]
        axes[0].hist(g.a_words, bins=bins, alpha=0.55, label=f"{lab} (中位 {g.a_words.median():.0f})",
                     color=COLORS[lab])
    axes[0].set_xlabel("回答词数")
    axes[0].set_ylabel("样本数")
    axes[0].set_title("回答长度分布（按清晰度标签）")
    axes[0].legend(fontsize=8)

    data = [tr[tr.label == lab].a_words.values for lab in CLARITY_ORDER]
    bp = axes[1].boxplot(data, tick_labels=["Clear\nReply", "Ambivalent", "Clear\nNon-Reply"],
                         patch_artist=True, showfliers=False)
    for patch, lab in zip(bp["boxes"], CLARITY_ORDER):
        patch.set_facecolor(COLORS[lab])
        patch.set_alpha(0.7)
    axes[1].set_ylabel("回答词数")
    axes[1].set_title("回答长度箱线图（去除离群点，便于比较主体分布）")
    plt.tight_layout()
    p = os.path.join(FIGS, "fig2_length_dist.png")
    plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close()
    return p


def main():
    df, d9 = load()
    rep = analyze(df, d9)
    p1 = fig1(df, d9)
    p2 = fig2(df)
    rep["figures"] = {"fig1": p1, "fig2": p2,
                      "fig3": "训练完成后由 s5_eval.py 生成混淆矩阵"}
    json.dump(rep, open(os.path.join(RES, "eda_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("=== S2 EDA 完成 ===")
    print(json.dumps({k: rep[k] for k in ["clarity_dist", "imbalance", "majority_baseline",
                                          "length_stats", "length_by_class", "noise_ceiling_train",
                                          "annotator", "leakage"]}, ensure_ascii=False, indent=2))
    print("\n图:", p1, p2)


if __name__ == "__main__":
    main()
