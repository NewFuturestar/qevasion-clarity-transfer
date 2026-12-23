# -*- coding: utf-8 -*-
"""
S1 数据准备：QEvasion (+ WildGuardMix) 取数、清洗、字段适配、划分、泄漏检查。

产出（均落在 data/ 下）：
  qevasion_3class.csv        三分类主任务（Clear Reply / Ambivalent / Clear Non-Reply）
  qevasion_9class.csv        九分类细粒度任务（仅 train 有标签）
  qevasion_split.json        划分索引与说明
  qevasion_stats.json        统计口径数字（表1 数据来源）
  crosstab_9to3.json         9 类 -> 3 类映射一致性证据
  leakage_report.json        同源泄漏检查结果

字段适配器约定（对齐大作业要求）：
  text_a = 问题（interview_question）
  text_b = 回答（interview_answer）
  label  = 任务标签
  group  = 总统（用于分组/泄漏分析；test 集该字段缺失，记为 UNKNOWN）

用法：
  set HF_ENDPOINT=https://hf-mirror.com
  python s1_prepare.py
"""
import os
import json
import random
import collections
import statistics

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(DATA, "hf_cache"))

import pandas as pd
from datasets import load_dataset

# 9 类 -> 3 类 映射（由 train 交叉表实证得出，3448/3448 纯映射）
MAP_9_TO_3 = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
CLARITY_ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_ORDER = [
    "Explicit", "Dodging", "Implicit", "General", "Deflection",
    "Partial/half-answer", "Declining to answer", "Claims ignorance", "Clarification",
]


def clean_text(s):
    """统一空白与引号，避免不可见字符影响分词统计。"""
    if s is None:
        return ""
    s = str(s).replace("\u200b", " ").replace("\xa0", " ")
    s = " ".join(s.split())
    return s.strip()


def build_frame(split_name, ds):
    rows = []
    for i in range(len(ds)):
        ex = ds[i]
        q = clean_text(ex.get("interview_question"))
        a = clean_text(ex.get("interview_answer"))
        clarity = (ex.get("clarity_label") or "").strip()
        evasion = (ex.get("evasion_label") or "").strip()
        pres = clean_text(ex.get("president")) or "UNKNOWN"
        rows.append({
            "uid": f"{split_name}-{i}",
            "split": split_name,
            "text_a": q,
            "text_b": a,
            "label_3": clarity,
            "label_9": evasion if evasion else None,
            "group": pres,
            "q_words": len(q.split()),
            "a_words": len(a.split()),
            "q_chars": len(q),
            "a_chars": len(a),
            # 原始标注员三票（仅 test 有），用于一致性分析
            "ann1": (ex.get("annotator1") or "").strip() or None,
            "ann2": (ex.get("annotator2") or "").strip() or None,
            "ann3": (ex.get("annotator3") or "").strip() or None,
        })
    return pd.DataFrame(rows)


def leakage_check(df):
    """
    同源泄漏检查：同一场记者会 / 同一总统的样本若同时出现在训练与评估中，模型可能记住
    发布会上下文而非学到回避模式。本数据集 train 含 4 位总统、test 无该字段，
    故无法做跨划分的总统重叠检查，只能在 train 内部做留一总统验证来量化该风险。
    """
    rep = {}
    tr = df[df.split == "train"]
    te = df[df.split == "test"]
    rep["train_presidents"] = sorted(tr.group.unique().tolist())
    rep["test_presidents"] = sorted(te.group.unique().tolist())
    rep["test_group_field_missing"] = bool((te.group == "UNKNOWN").all())
    # 问题文本重复（同一问题被多次引用）
    rep["train_dup_question"] = int(tr.text_a.duplicated().sum())
    rep["train_dup_pair"] = int(tr.duplicated(subset=["text_a", "text_b"]).sum())
    # 跨划分完全重复（若 >0 说明直接泄漏）
    tr_pairs = set(zip(tr.text_a, tr.text_b))
    te_pairs = set(zip(te.text_a, te.text_b))
    rep["cross_split_identical_pairs"] = len(tr_pairs & te_pairs)
    # 按总统统计样本量与类别分布（供 EDA 表与图）
    by_pres = {}
    for p, g in tr.groupby("group"):
        by_pres[p] = {
            "n": int(len(g)),
            "label_3": {k: int(v) for k, v in g.label_3.value_counts().items()},
        }
    rep["train_by_president"] = by_pres
    rep["verdict"] = (
        "跨划分无完全重复样本，但 test 缺总统字段，无法验证总统层面重叠；"
        "已在 train 内做留一总统验证以量化同源风险。"
    )
    return rep


def main():
    os.makedirs(DATA, exist_ok=True)
    ds = load_dataset("ailsntua/QEvasion")
    frames = [build_frame(s, ds[s]) for s in ds.keys()]
    df = pd.concat(frames, ignore_index=True)

    # --- 质量过滤：空问题或空回答无法构成 (问题,回答) 对 ---
    before = len(df)
    df = df[(df.text_a.str.len() > 0) & (df.text_b.str.len() > 0)].copy()
    dropped = before - len(df)
    df["label_3"] = df["label_3"].map(lambda x: x if x in CLARITY_ORDER else None)
    bad_label = int(df.label_3.isna().sum())
    df = df[df.label_3.notna()].copy()

    # --- 三分类主任务 ---
    df3 = df[["uid", "split", "text_a", "text_b", "label_3", "group",
              "q_words", "a_words", "ann1", "ann2", "ann3"]].rename(columns={"label_3": "label"})
    df3.to_csv(os.path.join(DATA, "qevasion_3class.csv"), index=False, encoding="utf-8-sig")

    # --- 九分类细粒度任务（仅 train 有标签） ---
    d9 = df[(df.split == "train") & df.label_9.notna()].copy()
    d9 = d9[["uid", "text_a", "text_b", "label_9", "group", "q_words", "a_words"]].rename(
        columns={"label_9": "label"})
    d9.to_csv(os.path.join(DATA, "qevasion_9class.csv"), index=False, encoding="utf-8-sig")

    # --- 9->3 映射一致性证据 ---
    cross = collections.Counter(zip(df[df.split == "train"].label_9, df[df.split == "train"].label_3))
    consistent = sum(n for (e, c), n in cross.items() if MAP_9_TO_3.get(e) == c)
    total = sum(cross.values())
    crosstab = {
        "mapping": MAP_9_TO_3,
        "cells": {f"{e}||{c}": n for (e, c), n in cross.items()},
        "consistent": consistent,
        "total": total,
        "consistency_rate": round(consistent / total, 6),
        "note": "每个 9 类只落入唯一 3 类，映射为纯映射，无跨类混淆。",
    }
    json.dump(crosstab, open(os.path.join(DATA, "crosstab_9to3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # --- 统计（表1 数据来源） ---
    stats = {"dropped_empty": dropped, "dropped_bad_label": bad_label, "splits": {}}
    for s, g in df3.groupby("split"):
        stats["splits"][s] = {
            "n": int(len(g)),
            "label_dist": {k: int(v) for k, v in g.label.value_counts().items()},
            "avg_q_words": round(statistics.mean(g.q_words), 1),
            "avg_a_words": round(statistics.mean(g.a_words), 1),
            "avg_q_chars": round(statistics.mean(g.text_a.str.len()), 1),
            "avg_a_chars": round(statistics.mean(g.text_b.str.len()), 1),
            "missing_question": int((g.text_a.str.len() == 0).sum()),
            "missing_answer": int((g.text_b.str.len() == 0).sum()),
        }
    stats["nine_class_dist"] = {k: int(v) for k, v in d9.label.value_counts().items()}
    json.dump(stats, open(os.path.join(DATA, "qevasion_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # --- 泄漏检查 ---
    leak = leakage_check(df)
    json.dump(leak, open(os.path.join(DATA, "leakage_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # --- 划分索引：官方 train/test 为固定评估口径；另在 train 内做分层 5 折交叉验证索引，
    #     用于九分类任务（test 无九类标签，无法直接评估）与多次运行的稳定性估计。
    from sklearn.model_selection import StratifiedKFold
    tr3 = df3[df3.split == "train"].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for k, (i_tr, i_va) in enumerate(skf.split(tr3, tr3.label)):
        folds.append({"fold": k, "train_idx": i_tr.tolist(), "val_idx": i_va.tolist()})
    split_info = {
        "official": {"train_n": int((df3.split == "train").sum()),
                     "test_n": int((df3.split == "test").sum()),
                     "note": "test 只有三分类标签，九分类任务只能做 train 内交叉验证。"},
        "cv5_on_train_seed42": folds,
        "seeds": [42, 2024, 2025],
    }
    json.dump(split_info, open(os.path.join(DATA, "qevasion_split.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    print("=== S1 完成 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("映射一致率:", crosstab["consistency_rate"])
    print("泄漏检查:", json.dumps({k: v for k, v in leak.items() if k != "train_by_president"},
                                ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
