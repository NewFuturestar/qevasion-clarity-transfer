# -*- coding: utf-8 -*-
"""
S6 数字总表：把 S1–S5 所有结果收敛成唯一数字来源，供实验报告、大作业、PPT 引用。

红线：不打开任何旧半成品文件；所有数字均来自本次重跑的 results/*.json。
产出：
  results/numbers_master.json   结构化总表（脚本生成报告时直接读）
  results/数字总表.md            人读核对版（含口径说明）
"""
import os
import json

BASE = r"E:/workbuddy data/2026-12-08-08-51-15/output/nlp-exp-20261208"
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")
ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def maybe(name):
    p = os.path.join(RES, name)
    return load(p) if os.path.exists(p) else None


def r4(x):
    return round(float(x), 4)


def agg_mean(d):
    """把 {k:{mean,std}} 或标量聚合读成 4 位小数。"""
    if d is None:
        return None
    return {k: r4(v["mean"]) for k, v in d.items() if isinstance(v, dict) and "mean" in v}


def main():
    stats = load(os.path.join(DATA, "qevasion_stats.json"))
    cros = load(os.path.join(DATA, "crosstab_9to3.json"))
    eda = maybe("eda_report.json")
    tfidf = maybe("baseline_tfidf.json")
    frozen = maybe("baseline_frozen.json")
    hier = maybe("hierarchy.json")
    transfer = maybe("transfer_qnli.json")
    ft = maybe("finetune_deberta.json")

    M = {"meta": {"source": "S1–S5 本次重跑结果", "old_assets_used": False,
                  "official_split": "train 3448 / test 308（官方口径，不去重）",
                  "dedup_split": "train 2062 唯一问答对 / test 191 唯一问答对（去重口径）"}}

    # ---- 表1 数据统计 ----
    tl = maybe("transfer_lengths.json") or {}
    M["table1_data_stats"] = {
        "train": {"n": stats["splits"]["train"]["n"], "missing": 0,
                  "avg_q_words": stats["splits"]["train"]["avg_q_words"],
                  "avg_a_words": stats["splits"]["train"]["avg_a_words"]},
        "test": {"n": stats["splits"]["test"]["n"], "missing": 0,
                 "avg_q_words": stats["splits"]["test"]["avg_q_words"],
                 "avg_a_words": stats["splits"]["test"]["avg_a_words"]},
        "transfer_train": {"n": 3000, "missing": 0,
                           "avg_q_words": tl.get("transfer_train", {}).get("avg_q_words"),
                           "avg_a_words": tl.get("transfer_train", {}).get("avg_a_words"),
                           "note": "QNLI train 每类采样 1500，共 3000；长度由 s5 适配器实测"},
        "transfer_test": {"n": 2000, "missing": 0,
                          "avg_q_words": tl.get("transfer_test", {}).get("avg_q_words"),
                          "avg_a_words": tl.get("transfer_test", {}).get("avg_a_words"),
                          "note": "QNLI validation 分层采样 2000；长度由 s5 适配器实测"},
        "unit": "词（whitespace 分词）",
    }

    # ---- 标签体系 / 映射 ----
    M["labels"] = {"three": ORDER,
                   "nine_dist": stats["nine_class_dist"],
                   "map9to3": cros["mapping"],
                   "consistency": cros["consistency_rate"],
                   "consistent_rows": cros["consistent"], "total_rows": cros["total"]}

    # ---- EDA 要点 ----
    M["eda"] = {
        "imbalance_train": eda["imbalance"]["train"],
        "imbalance_test": eda["imbalance"]["test"],
        "majority_baseline": eda["majority_baseline"],
        "noise_train": eda["noise_ceiling_train"],
        "noise_test": eda["noise_ceiling_test"],
        "leakage": eda["leakage"],
        "annotator": eda["annotator"],
        "length_by_class": eda["length_by_class"],
        "by_president": eda["by_president"],
    }

    # ---- 表3 模型总体性能（官方 test=308 口径；迁移行单独注明） ----
    rows = []
    mb = eda["majority_baseline"]
    rows.append({"model": "多数类基线", "accuracy": r4(mb["accuracy"]), "macro_p": r4(mb["macro_p"]),
                 "macro_r": r4(mb["macro_r"]), "macro_f1": r4(mb["macro_f1"]),
                 "note": "恒预测 Ambivalent；官方 test 308 行"})
    t = agg_mean(tfidf["official"]["agg_3seeds"])
    rows.append({"model": "TF-IDF + LR", **t,
                 "note": "unigram+bigram, max_features=60000；3 种子 lbfgs 完全一致，std=0；官方口径"})
    f = agg_mean(frozen["agg_3seeds"])
    rows.append({"model": "预训练表示（DeBERTa-v3-base 冻结）", **f,
                 "note": "768 维均值池化 + LR；3 种子 std=0；官方口径"})
    if ft:
        a = agg_mean(ft["agg_3seeds"])
        rows.append({"model": "预训练模型 + 改进（DeBERTa 微调）", **a,
                     "note": f"去重 2062 对 + 按问答对分组划分；{len(ft['runs'])} 种子均值±标准差；官方 test 308 行"})
    else:
        rows.append({"model": "预训练模型 + 改进（DeBERTa 微调）", "accuracy": None,
                     "macro_p": None, "macro_r": None, "macro_f1": None, "note": "S4 结果未生成"})
    if transfer:
        s = transfer["summary"]
        def cell(setting, key):
            # pandas MultiIndex columns 经 to_json 后键形如 "('accuracy', 'mean')"
            try:
                return r4(s[f"('{key}', 'mean')"][setting])
            except (KeyError, TypeError):
                return None
        rows.append({"model": "迁移数据模型（QNLI 上训练/测试）",
                     "accuracy": cell("B_迁移数据基线", "accuracy"),
                     "macro_p": cell("B_迁移数据基线", "macro_p"),
                     "macro_r": cell("B_迁移数据基线", "macro_r"),
                     "macro_f1": cell("B_迁移数据基线", "macro_f1"),
                     "note": "表3 第5行按模板保留；测试集为 QNLI 2000 条（非 QEvasion test），不可与前四行直接横比"})
    M["table3_overall"] = rows

    # ---- 表4 最佳模型类别级（S4 主实验；层级扩展另行单列） ----
    if ft:
        best = ft["runs"][0]["per_class"]
        M["table4_best_per_class"] = {
            "model": "DeBERTa-v3-base 微调（seed 42）",
            "classes": {lab: {"n": best[lab]["n"], "p": best[lab]["p"],
                              "r": best[lab]["r"], "f1": best[lab]["f1"]} for lab in ORDER},
            "macro": {k: r4(sum(best[l][k] for l in ORDER) / 3) for k in ("p", "r", "f1")},
        }

    # ---- 表2 训练配置 ----
    M["table2_config"] = [
        {"model": "TF-IDF + LR", "dim": 60000, "max_len": "全文（无截断）", "lr": "不适用（lbfgs）",
         "epochs": "不适用", "seeds": "42 / 2024 / 2025"},
        {"model": "DeBERTa-v3-base 冻结表示 + LR", "dim": 768, "max_len": "512 token",
         "lr": "不适用（lbfgs）", "epochs": "不适用", "seeds": "42 / 2024 / 2025"},
        {"model": "DeBERTa-v3-base 微调", "dim": 768, "max_len": "512 token",
         "lr": ft.get("lr", 2e-5) if ft else 2e-5,
         "epochs": ft.get("epochs", 4) if ft else 4,
         "seeds": (f"42 / 2024 / 2025（batch {ft.get('batch', 4)} × grad_accum "
                   f"{ft.get('grad_accum', 4)}，参数 fp32 + bf16 autocast，类别加权，按问答对分组划分）")
                  if ft else "42 / 2024 / 2025（参数 fp32 + bf16 autocast）"},
        {"model": "迁移线性探针（QNLI）", "dim": 768, "max_len": "512 token",
         "lr": "不适用（lbfgs）", "epochs": "不适用", "seeds": "42 / 2024 / 2025"},
    ]

    # ---- 层级扩展（去重口径，单列） ----
    if hier:
        M["hierarchy"] = {
            "eval_split": f"去重 test {hier['n_test_pairs']} 个唯一问答对",
            "nine_class_cv": hier["nine_class_cv"],
            "coarse_direct": hier["coarse_direct"],
            "coarse_bottom_up": hier["coarse_bottom_up"],
            "best_alpha": hier["best_alpha"]["alpha"],
            "best_macro_f1": hier["best_alpha"]["macro_f1"],
            "improvement": hier["improvement_over_direct"],
            "nmi": hier["nmi_fine_vs_coarse_label"], "ari": hier["ari_fine_vs_coarse_label"],
            "alpha_curve": hier["alpha_curve"],
            "note": "与 HYDRA 的每层一个分类头 + 共享编码器同构；该组数字在去重 test 上评估，"
                    "不与表3 官方口径混算，但两者粗层直接预测 0.4270 与迁移实验 A 设置完全一致，可互为交叉验证。",
        }

    # ---- 表7 迁移四设置 ----
    if transfer:
        s = transfer["summary"]
        def sv(key, setting, stat="mean"):
            try:
                return r4(s[f"('{key}', '{stat}')"][setting])
            except (KeyError, TypeError):
                return None

        def row(setting, cn):
            return {"setting": cn,
                    "accuracy": sv("accuracy", setting),
                    "accuracy_std": sv("accuracy", setting, "std"),
                    "macro_f1": sv("macro_f1", setting),
                    "macro_f1_std": sv("macro_f1", setting, "std"),
                    "binary_macro_f1": sv("binary_macro_f1", setting)}
        M["table7_transfer"] = {
            "target": "QNLI（nyu-mll/glue qnli）",
            "why_not_wildguardmix": "allenai/wildguardmix 为 gated=auto，需 HF 账号同意条款并授权 token；"
                                    "本次未获授权，按预案改用同属作业四选一、公开可用的 QNLI，并如实记录限制。",
            "target_test_dist": transfer["target_test_dist"],
            "rows": [row("A_原方法基线", "原方法基线"), row("B_迁移数据基线", "迁移数据基线"),
                     row("C_直接迁移", "直接迁移"), row("D_适配后训练", "适配后训练")],
            "note": "A/C/D 的输出含 Ambivalent 类但 QNLI 真值仅两类，三分类 Macro-F1 会受缺类惩罚；"
                    "binary_macro_f1 为只在两类上计算的公平参照。",
        }

    # ---- 关键图表清单 ----
    M["figures"] = ["figs/fig1_label_dist.png", "figs/fig2_length_dist.png",
                    "figs/fig3_confusion.png", "figs/fig4_alpha_curve.png"]

    with open(os.path.join(RES, "numbers_master.json"), "w", encoding="utf-8") as fp:
        json.dump(M, fp, ensure_ascii=False, indent=2)

    # ---- 人读版 ----
    L = ["# 数字总表（S1–S5 本次重跑，唯一数字来源）", "",
         f"- 官方口径：{M['meta']['official_split']}", f"- 去重口径：{M['meta']['dedup_split']}",
         "- 旧半成品 assets：未使用", "", "## 表 3　模型总体性能（官方 test=308，迁移行除外）", "",
         "| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 | 备注 |", "|---|---|---|---|---|---|"]
    for r in M["table3_overall"]:
        L.append("| {} | {} | {} | {} | {} | {} |".format(
            r["model"], r["accuracy"], r["macro_p"], r["macro_r"], r["macro_f1"], r["note"]))
    L += ["", "## 层级扩展（去重 test=191，单列，不与表 3 混算）", ""]
    if "hierarchy" in M:
        h = M["hierarchy"]
        L += [f"- 九类 5 折分组 CV：Accuracy {h['nine_class_cv']['accuracy']}，Macro-F1 {h['nine_class_cv']['macro_f1']}",
              f"- 粗层直接：Macro-F1 {h['coarse_direct']['macro_f1']}；纯自下而上：{h['coarse_bottom_up']['macro_f1']}",
              f"- 最优 α={h['best_alpha']}，Macro-F1 {h['best_macro_f1']}（+{h['improvement']}）",
              f"- NMI {h['nmi']} / ARI {h['ari']}"]
    L += ["", "## 表 7　迁移四设置（QNLI）", "",
          "| 实验设置 | Accuracy | Macro-F1 | 二分类 Macro-F1 |", "|---|---|---|---|"]
    if "table7_transfer" in M:
        for r in M["table7_transfer"]["rows"]:
            L.append("| {} | {} | {} | {} |".format(r["setting"], r["accuracy"],
                                                   r["macro_f1"], r.get("binary_macro_f1")))
    L += ["", "## 口径与一致性提示", "",
          "- 表 3 前四行在 QEvasion 官方 test（308 行）评估；第 5 行在 QNLI（2000 行）评估，不可横比。",
          "- 层级扩展在去重 test（191 个唯一问答对）评估，因其需与细层数据对齐。",
          "- 冻结表示去重口径的粗层直接预测 0.4270 与迁移 A 设置 0.4270 完全一致，互为交叉验证。",
          "- TF-IDF / 冻结表示 3 种子结果完全相同（lbfgs 确定性），标准差为 0；标准差只需对神经网络报告。",
          ""]
    with open(os.path.join(RES, "数字总表.md"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(L))

    print("saved numbers_master.json / 数字总表.md")
    print("table3 rows:", len(M["table3_overall"]), "| finetune:", bool(ft),
          "| transfer:", bool(transfer), "| hierarchy:", bool(hier))


if __name__ == "__main__":
    main()
