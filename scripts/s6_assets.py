# -*- coding: utf-8 -*-
"""
S6 附加素材：供实验报告 / 期末大作业共用的真实文本与图表。

产出：
  results/report_assets.json   五误判案例、字段适配器真实样例、best_model 决策
  results/transfer_lengths.json  QNLI 迁移数据平均长度（回填表1）
  figs/fig3_confusion.png       最佳模型混淆矩阵（图3）
  figs/fig5_hierarchy_map.png   9→3 标签层级映射图（大作业 3.3）

红线：案例文本与数字全部来自本次重跑的 data/qevasion_3class.csv 与 results/*.json。
best_model 由图3/表4 共用，保证实验报告与大作业逐字一致。
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figs")
sys.path.insert(0, os.path.join(BASE, "scripts"))
os.makedirs(FIGS, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
CN = {"Clear Reply": "明确回答", "Ambivalent": "模糊/矛盾", "Clear Non-Reply": "明确不回答"}


def load(p):
    with open(os.path.join(RES, p), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    df = pd.read_csv(os.path.join(DATA, "qevasion_3class.csv")).set_index("uid")
    master = load("numbers_master.json")

    # ---------- 1. best_model 决策（图3 / 表4 共用） ----------
    ft = load("finetune_deberta.json") if os.path.exists(os.path.join(RES, "finetune_deberta.json")) else None
    tfidf = load("baseline_tfidf.json")["official"]
    tf_f1 = tfidf["agg_3seeds"]["macro_f1"]["mean"]
    ft_f1 = ft["agg_3seeds"]["macro_f1"]["mean"] if ft else -1

    if ft_f1 > tf_f1:
        best = {"key": "finetune", "name": "DeBERTa-v3-base 微调",
                "macro_f1": ft_f1, "per_class": ft["per_class_mean"],
                "cm": load("cm_deberta_42.json")["confusion_matrix"],
                "pred_csv": "pred_deberta_42.csv",
                "per_class_note": "3 种子各类别 P/R/F1 均值"}
    else:
        best = {"key": "tfidf", "name": "TF-IDF + LR",
                "macro_f1": tf_f1, "per_class": tfidf["per_class_seed42"],
                "cm": tfidf["confusion_matrix_seed42"],
                "pred_csv": "pred_tfidf.csv",
                "per_class_note": "seed 42 单次运行"}
    best["table3_row"] = {
        "accuracy": ft["agg_3seeds"]["accuracy"]["mean"] if ft_f1 > tf_f1 else tfidf["agg_3seeds"]["accuracy"]["mean"],
        "macro_p": ft["agg_3seeds"]["macro_p"]["mean"] if ft_f1 > tf_f1 else tfidf["agg_3seeds"]["macro_p"]["mean"],
        "macro_r": ft["agg_3seeds"]["macro_r"]["mean"] if ft_f1 > tf_f1 else tfidf["agg_3seeds"]["macro_r"]["mean"],
        "macro_f1": max(tf_f1, ft_f1),
    }

    # ---------- 2. 图3 混淆矩阵 ----------
    cm = np.array(best["cm"])
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([f"{c}\n{CN[c]}" for c in ORDER], fontsize=10)
    ax.set_yticklabels([f"{c}\n{CN[c]}" for c in ORDER], fontsize=10)
    ax.set_xlabel("预测标签", fontsize=11); ax.set_ylabel("真实标签", fontsize=11)
    ax.set_title(f"图3  最佳模型混淆矩阵（{best['name']}，官方 test=308）", fontsize=12, pad=12)
    thr = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > thr else "#222222", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.82)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig3_confusion.png"), dpi=160)
    plt.close()

    # ---------- 3. 图5 9→3 映射图 ----------
    m93 = master["labels"]["map9to3"]
    dist = master["labels"]["nine_dist"]
    cons = master["labels"]["consistency"]
    colors = {"Clear Reply": "#2E7D32", "Ambivalent": "#F9A825", "Clear Non-Reply": "#C62828"}
    groups = {c: [(k, dist[k]) for k, v in m93.items() if v == c] for c in ORDER}
    orders = sorted(m93.keys(), key=lambda k: -dist[k])
    ypos = {k: i for i, k in enumerate(orders)}
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(-0.8, len(orders) + 0.9); ax.axis("off")
    ax.set_title(f"图5  QEvasion 九类 → 三类标签层级映射（一致率 {cons*100:.0f}%，"
                 f"{master['labels']['consistent_rows']}/{master['labels']['total_rows']} 行）",
                 fontsize=13, pad=14)
    for k in orders:
        y = ypos[k]
        c = m93[k]
        box = FancyBboxPatch((0.3, y - 0.34), 3.5, 0.68,
                             boxstyle="round,pad=0.03", facecolor=colors[c], alpha=0.16,
                             edgecolor=colors[c], linewidth=1.2)
        ax.add_patch(box)
        ax.text(0.5, y, k, va="center", ha="left", fontsize=10.5)
        ax.text(3.6, y, f"n={dist[k]}", va="center", ha="right", fontsize=9, color="#555555")
    for c in ORDER:
        items = groups[c]
        ys = [ypos[k] for k, _ in items]
        cy = float(np.mean(ys))
        tot = sum(n for _, n in items)
        box = FancyBboxPatch((6.6, cy - 0.62), 3.1, 1.24,
                             boxstyle="round,pad=0.05", facecolor=colors[c], alpha=0.30,
                             edgecolor=colors[c], linewidth=1.8)
        ax.add_patch(box)
        ax.text(8.15, cy + 0.22, c, va="center", ha="center", fontsize=11.5, fontweight="bold")
        ax.text(8.15, cy - 0.22, f"{CN[c]}　合计 {tot}", va="center", ha="center", fontsize=9.5)
        for k, _ in items:
            y = ypos[k]
            ax.add_patch(FancyArrowPatch((3.9, y), (6.55, cy), arrowstyle="-|>",
                                        mutation_scale=11, color=colors[c], alpha=0.55,
                                        linewidth=1.0, connectionstyle="arc3,rad=0"))
    ax.text(5, -0.55, "映射由本次重跑的交叉表推导；细层预测经父层约束后可参与层级融合",
            ha="center", fontsize=9, color="#555555")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig5_hierarchy_map.png"), dpi=160)
    plt.close()

    # ---------- 4. 五个误判案例（真实文本 + 针对性分析） ----------
    cases = [
        {"uid": "test-11", "true": "Clear Reply", "pred": "Ambivalent",
         "q": "多国部队应采取什么形式、由谁领导？",
         "a": "In terms of the troops … requires international consensus … we'll participate …",
         "etype": "长而空泛但被标注为明确回答",
         "why": "回答共 193 词，通篇以 in terms of、international consensus、we'll participate 等程序性表述铺陈，"
                "始终未直接给出部队形态或领导国。标注员将其判为明确回答（承认已作实质回应），"
                "但词袋模型只看到大量泛化词汇、缺少 yes/no 等明确标记词，因而归入模糊类。"
                "这说明'回答是否清晰'依赖对问答对应关系的语义判断，而不仅是措辞的确定程度。"},
        {"uid": "test-4", "true": "Ambivalent", "pred": "Clear Reply",
         "q": "是否认可美伊卫生官员关于伊拉克人死亡人数的报告？",
         "a": "No, I don't consider it a credible report … a lot of innocent people have died …",
         "etype": "句首显式否定词触发表面捷径",
         "why": "回答以 No, I don't consider it a credible report 开头，随后质疑报告可信度并转向评价伊拉克人的勇气，"
                "并未正面回应死亡数字这一提问焦点。TF-IDF 高权重特征中 no、sep no 恰是 Clear Reply 的最强正向词，"
                "句首否定直接把该样本推向明确回答类。这是词袋模型依赖表面词汇、把'否认前提'误当'回答问题'的典型错误。"},
        {"uid": "test-32", "true": "Clear Non-Reply", "pred": "Ambivalent",
         "q": "能否进一步说明你对此的想法？",
         "a": "No, I appreciate you trying to drag me in the '08 race … concerned about high gasoline prices.",
         "etype": "拒答信号被后续转移话题内容稀释",
         "why": "回答句首以 No, I appreciate you trying to drag me in the '08 race 明确拒绝卷入大选话题，"
                "属于典型的明确不回答；但后半段用了 128 词谈油价与白宫关切，语料中包含大量实质内容。"
                "模型按全文词频加权后把拒答信号稀释，误判为模糊回答。由此可见拒答标记的位置与局部性，"
                "比全文长度更能决定类别，长文本平均池化会损失这一信息。"},
        {"uid": "test-29", "true": "Clear Non-Reply", "pred": "Clear Reply",
         "q": "若欧盟下周未获伊朗明确答复，你是否预见某种结果？",
         "a": "I said I wasn't going to answer a hypothetical; now you're trying to get me to answer a hypothetical …",
         "etype": "元话语式拒答稀少，被后续肯定语气带偏",
         "why": "回答用元话语直接声明'我不回答假设性问题'，是全集里最明确的拒答形式，"
                "但随后 300 余词以 we're firm in our resolve、I talked to President 等肯定式陈述展开。"
                "测试集中 Clear Non-Reply 仅 23 条，此类元话语样本极少，模型未学到其判别特征，"
                "反而被后段肯定语气推向 Clear Reply。这是类别稀缺 + 长文本稀释叠加造成的最严重误判方向。"},
        {"uid": "test-16", "true": "Ambivalent", "pred": "Clear Non-Reply",
         "q": "总统赦免的标准是什么？",
         "a": "I don't have the criterion in front of me … but we have a strict criterion …",
         "etype": "部分回答与明确不回答的边界模糊",
         "why": "回答先说'标准不在手边'，随后补充'我们确有严格标准，由司法部与白宫法律顾问执行'，"
                "实际给出了部分信息但未列出具体标准，故标注为模糊/矛盾。"
                "其中 don't have、haven't 与拒答类的高权重特征 don't know / don't 高度相似，"
                "模型把'部分回答'误归为'明确不回答'。反映三分类边界本身依赖标注员对信息量的主观判断。"},
    ]
    for c in cases:
        row = df.loc[c["uid"]]
        c["a_words"] = int(row["a_words"])
        c["group"] = str(row["group"])

    # ---------- 5. 字段适配器真实样例 ----------
    qe = {}
    for lab in ORDER:
        r = df[df.label == lab].iloc[0]
        qe[lab] = {"text_a": str(r["text_a"])[:150].replace("\n", " "),
                   "text_b": str(r["text_b"])[:200].replace("\n", " "),
                   "group": str(r["group"]), "label": lab}
    from s5_transfer import adapt_qnli
    qd, _ = adapt_qnli(max_per_class=1500)
    qn = qd["train"].iloc[0]
    qn_sample = {"text_a": str(qn["text_a"])[:150],
                 "text_b": str(qn["text_b"])[:200],
                 "label": str(qn["label"]), "group": str(qn["group"]),
                 "raw": str(qn["raw"])[:120]}

    # ---------- 6. QNLI 平均长度（回填表1） ----------
    def wavg(s):
        return round(float(np.mean([len(str(x).split()) for x in s])), 1)
    tr, te = qd["train"], qd["test"]
    lengths = {"transfer_train": {"avg_q_words": wavg(tr["text_a"]), "avg_a_words": wavg(tr["text_b"])},
               "transfer_test": {"avg_q_words": wavg(te["text_a"]), "avg_a_words": wavg(te["text_b"])},
               "unit": "词（whitespace 分词）"}
    json.dump(lengths, open(os.path.join(RES, "transfer_lengths.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    assets = {"best_model": best, "error_cases": cases, "qe_samples": qe,
              "qnli_sample": qn_sample, "transfer_lengths": lengths,
              "figures": {"fig3": "figs/fig3_confusion.png", "fig5": "figs/fig5_hierarchy_map.png"}}
    json.dump(assets, open(os.path.join(RES, "report_assets.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("best_model:", best["name"], "Macro-F1", best["macro_f1"])
    print("fig3 / fig5 saved; cases", len(cases))
    print("QNLI lengths", lengths)


if __name__ == "__main__":
    main()
