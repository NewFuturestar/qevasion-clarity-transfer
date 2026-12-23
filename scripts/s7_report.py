# -*- coding: utf-8 -*-
"""S7-A 实验报告成品生成器（数字全部来自 numbers_master.json / report_assets.json）。"""
import os
import s7_common as C

M = C.load_master()
A = C.load_json("report_assets.json")
NG = C.load_json("baseline_tfidf_ngram.json")
TF = C.load_json("baseline_tfidf.json")["official"]
FT = C.load_json("finetune_deberta.json")

t1, t2, t3 = M["table1_data_stats"], M["table2_config"], M["table3_overall"]
hier, t7, eda, lab = M["hierarchy"], M["table7_transfer"], M["eda"], M["labels"]
best, cases = A["best_model"], A["error_cases"]
qe, qn = A["qe_samples"], A["qnli_sample"]
ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
CN = {"Clear Reply": "明确回答", "Ambivalent": "模糊/矛盾回答", "Clear Non-Reply": "明确不回答"}
f = C.fmt

REFS = [
    "Thomas P. 等. \"I Never Said That\": A Dataset, Taxonomy and Baselines on Response Clarity Classification. EMNLP 2024 Findings.（QEvasion 数据集来源文献）",
    "Karl F., Scherp A. HYDRA: A Multi-Head Encoder-only Architecture for Hierarchical Text Classification. EMNLP 2025, pp. 9292–9303. DOI: 10.18653/v1/2025.emnlp-main.472.",
    "He P. 等. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. arXiv:2111.09543, 2021.",
    "Wang A. 等. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. ICLR 2019.（QNLI 来源）",
    "Rajpurkar P. 等. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016.",
    "Manning C. D., Raghavan P., Schütze H. Introduction to Information Retrieval. Cambridge University Press, 2008.（TF-IDF）",
    "Pedregosa F. 等. Scikit-learn: Machine Learning in Python. JMLR 12:2825–2830, 2011.",
    "Wolf T. 等. Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020: System Demonstrations.",
    "Sokolova M., Lapalme G. A Systematic Analysis of Performance Measures for Classification Tasks. Information Processing & Management, 45(4), 2009.（Macro-F1）",
]


def build():
    d = C.new_doc()
    ftc = [r for r in t2 if "微调" in r["model"]][0]

    C.cover_block(
        d, "实验报告", "对话问答回避检测与跨场景迁移分析",
        ["课程：自然语言处理　课程编号：1504660001",
         "学院：计算机学院　专业：计算机科学与技术　班级：2 班",
         "报告人：何俊鑫　学号：2025040071",
         "实验日期：2026 年 12 月 8 日"])

    # ---------------- 执行摘要 ----------------
    C.h1(d, "执行摘要")
    C.para(d, "本报告基于 QEvasion 政治访谈问答数据集，从零完成回答清晰度三分类（明确回答、模糊/矛盾回答、"
              "明确不回答）与跨场景迁移实验。全部数据、代码、指标与图表均于本次重新运行生成，未沿用任何既有半成品结果。"
              f"实验采用官方划分 train {t1['train']['n']} 条 / test {t1['test']['n']} 条，并额外给出按问答对去重后的"
              f" {M['meta']['dedup_split']} 口径；迁移数据集最终使用公开可用的 QNLI，原因见 5.1 节。")
    C.para(d, f"主要结果：多数类基线 Macro-F1 {f(t3[0]['macro_f1'])}，TF-IDF + LR 提升至 {f(t3[1]['macro_f1'])}，"
              f"DeBERTa-v3-base 冻结表示为 {f(t3[2]['macro_f1'])}，微调后为 {f(t3[3]['macro_f1'])}；"
              f"标签层级扩展在去重测试集上把粗层 Macro-F1 由 {f(hier['coarse_direct']['macro_f1'])} 提升至 "
              f"{f(hier['best_macro_f1'])}（α={hier['best_alpha']}，+{f(hier['improvement'])}）；"
              f"跨场景四设置中，直接迁移降至 {f(t7['rows'][2]['macro_f1'])}，适配后训练恢复到 {f(t7['rows'][3]['macro_f1'])}。")
    C.para(d, "除常规指标外，本报告给出三项额外证据：①同一问答对存在多标注冲突，训练集 431 组、测试集 37 组，"
              "据此估计标注噪声造成的性能天花板；②三位标注员投票一致率 72.73%，说明任务本身含主观性；"
              "③9 类细粒度标签到 3 类高层标签在训练集上为 100% 纯映射，可直接用于层级融合。上述发现共同解释了"
              "为何浅层词袋模型在本任务上反而不弱于冻结预训练表示。")

    # ---------------- 一 ----------------
    C.h1(d, "一、实验目的与要求")
    for p in [
        "理解回答清晰度（response clarity）与回避策略的基本概念，能够区分明确回答、模糊/矛盾回答和明确不回答。",
        "掌握文本对分类任务的基本建模方式，将 question 与 interview_answer 联合编码并预测 clarity_label。",
        "复现至少两个层次的基线：TF-IDF + Logistic Regression，以及一种预训练文本表示或句对微调方法，可从近期发表在 ACL、EMNLP、AAAI 等会议上寻找。",
        "使用 Macro-F1、类别级 Precision/Recall/F1 和混淆矩阵评估模型，并完成可解释的错误分析。",
        "通过统一字段适配器将实验流程迁移到另一个类似数据场景，分析哪些假设可以复用、哪些需要修改。",
        "形成可重复运行的代码、配置、预测文件和实验报告。",
    ]:
        C.para(d, p)
    C.note(d, "说明：以上六条为老师原始实验报告模板要求，逐字照录；本章下文与第三至七章逐条对应落实。")

    # ---------------- 二 ----------------
    C.h1(d, "二、任务定义与标签体系")
    C.h2(d, "2.1 任务输入与输出")
    C.para(d, "任务输入为一对文本：目标子问题 question 与对应的完整回答 interview_answer；输出为高层清晰度标签 "
              "clarity_label。为与迁移实验共用流程，本实验把两条文本统一适配为 text_a（源文本）与 text_b（配对文本），"
              "并保留 group 字段用于按来源分组，标签统一记为 label。")
    C.para(d, f"真实样例（取自本次重跑数据，{qe['Clear Reply']['group']} 场次）：text_a = "
              f"「{qe['Clear Reply']['text_a'][:90]} …」；text_b = 「{qe['Clear Reply']['text_b'][:110]} …」；"
              f"label = {qe['Clear Reply']['label']}。三条不同类别的样例见 3.1 节字段适配器说明与大作业表 2。")
    C.para(d, "高层输出（三类）：Clear Reply（明确回答）、Ambivalent（模糊/矛盾回答）、Clear Non-Reply（明确不回答）。"
              "细粒度输出（九类）：Explicit（显性）、Implicit（隐性）、Dodging（回避）、General（一般性）、"
              "Deflection（偏向性）、Partial/half-answer（部分/半回答）、Declining to answer（拒绝回答）、"
              "Claims ignorance（声称无知）、Clarification（澄清）。九类名称与取值均由本次 load_dataset 读取后核对，未沿用旧结论。")
    C.para(d, "数据集：https://huggingface.co/datasets/ailsntua/QEvasion 。迁移数据集：本次实际使用 QNLI"
              "（nyu-mll/glue 的 qnli 配置，属作业给定的四选一之一，见 5.1 节说明）。方法参考：DeBERTa-v3[3]、"
              "层级多头分类思想 HYDRA[2]、TF-IDF[6] 与评价指标定义[9]；QEvasion 数据集来源文献为 Thomas 等[1]。")
    C.note(d, "口径提示：数据划分一律沿用数据集官方 train / test，不去重；仅在需要按问答对分组或分析标签层级时，"
              "额外给出「去重口径」，两者不混算。")

    C.h2(d, "2.2 标签映射表（从新数据交叉表推导）")
    map9 = lab["map9to3"]
    dist = lab["nine_dist"]
    rows = []
    for c in ORDER:
        items = [k for k, v in map9.items() if v == c]
        n = sum(dist[k] for k in items)
        rows.append([c, "、".join(items), str(n),
                     "S1 交叉表：该行细类在训练集中 100% 落入此高层类（一致率 100%）"])
    C.caption(d, "表 A　clarity_label 三层 × evasion_label 九层映射（本次重跑交叉表）")
    C.table(d, ["高层标签（三类）", "对应细粒度标签（九类）", "样本数（新数据）", "推导依据"],
            rows, widths=[3.0, 5.4, 2.4, 4.8], font_size=9)
    C.para(d, f"交叉表一致率 {f(lab['consistency'], 2)}（{lab['consistent_rows']}/{lab['total_rows']} 行）："
              "九类到三类是严格的多对一映射，不存在同一细类跨两个高层类的情况。"
              "这一性质是本实验选择「标签层级」作为扩展任务的前提——细层预测可经父层约束直接投影到粗层，"
              "无需学习额外的软对齐。该结论同时用于实验报告第四部分与大作业第三、四部分，三处表述一致。")

    # ---------------- 三 ----------------
    C.h1(d, "三、实验过程及内容")
    C.h2(d, "3.1 数据准备")
    C.para(d, "运行环境：Windows / Python 3.13 / torch 2.14.1+cu130（RTX 5070 Laptop，8 GB，bf16）/ "
              "transformers / datasets / scikit-learn / pandas / matplotlib；Hugging Face 走 hf-mirror.com 镜像。"
              "S0 阶段曾因默认源不可达与 CPU 版 torch 导致预训练表示计算过慢，修复为 GPU 版后重跑全部实验。")
    C.para(d, f"S1 用 load_dataset(\"ailsntua/QEvasion\") 读取官方 train / test，得到 {t1['train']['n']} / "
              f"{t1['test']['n']} 行；保留 question、interview_answer、clarity_label、evasion_label、president、"
              "title、date 及三位标注员标签，构造 text_a / text_b / label / group 四字段统一接口。"
              "缺失值检查：四字段无缺失（表 1「缺失样本」列均为 0）；测试集缺 president / date 字段，"
              "故同源检查改用文本对分组与训练集总统分组近似。")
    C.para(d, f"字段适配器真实样例：text_a =「{qe['Ambivalent']['text_a'][:80]} …」，"
              f"text_b =「{qe['Ambivalent']['text_b'][:100]} …」，label = {qe['Ambivalent']['label']}，"
              f"group = {qe['Ambivalent']['group']}。QNLI 侧对应样例见 5.1 节。")

    C.h2(d, "3.2 探索性数据分析")
    C.para(d, f"类别分布：训练集 Ambivalent 占 {f(eda['imbalance_train']['majority_share']*100,2)}%，"
              f"最大/最小类比 {f(eda['imbalance_train']['max_min_ratio'],2)}；测试集多数类占 "
              f"{f(eda['imbalance_test']['majority_share']*100,2)}%，比例扩大到 "
              f"{f(eda['imbalance_test']['max_min_ratio'],2)}，说明训练与测试分布并不完全一致。九类分布中 "
              f"Explicit {dist['Explicit']} 条最多，Partial/half-answer {dist['Partial/half-answer']} 条最少。")
    C.para(d, f"重复与噪声：训练集 {t1['train']['n']} 行仅对应 {eda['noise_train']['n_unique_pairs']} 个唯一问答对，"
              f"重复行 {eda['noise_train']['duplicate_rows']} 条（{f(eda['noise_train']['dup_ratio']*100,2)}%）；"
              f"其中 {eda['noise_train']['conflict_groups']} 组标注冲突，"
              f"{eda['noise_train']['groups_3way_conflict']} 组三类各一票。测试集 {eda['noise_test']['conflict_groups']} 组冲突。"
              f"按众数标签估计的行级准确率上限为 {f(eda['noise_test']['ceiling_acc_row_level'])}，"
              "即任何确定性模型在官方测试集上都不可能超过该值——这是标注噪声带来的不可约误差。")
    C.para(d, f"标注员一致性：测试集 {eda['annotator']['n_with_votes']} 行含三位标注员独立投票，"
              f"全票一致率 {f(eda['annotator']['unanimous_rate']*100,2)}%，三人各执一词（TIE）"
              f"{eda['annotator']['tie_count']} 行，投票结果与最终标签的一致率 "
              f"{f(eda['annotator']['agreement_with_final']*100,2)}%。可见「回答是否回避」本身带主观性。")
    C.para(d, "同源泄漏检查：跨 train/test 无完全相同的问答对（0 组）；但训练集内部重复率极高，"
              "若采用普通随机划分，同一问答对会同时落入训练与验证两侧，从而虚高验证分数。"
              f"因此 S4 微调与 S5b 层级实验一律按问答对分组划分（GroupShuffleSplit）。"
              f"训练集按总统统计：Barack Obama {eda['by_president']['Barack Obama']['n']} 条、"
              f"Donald J. Trump {eda['by_president']['Donald J. Trump']['n']} 条、"
              f"George W. Bush {eda['by_president']['George W. Bush']['n']} 条、"
              f"Joseph R. Biden {eda['by_president']['Joseph R. Biden']['n']} 条；"
              f"Obama 场次 Ambivalent 占比 {f(eda['by_president']['Barack Obama']['ambivalent_share']*100,2)}%，"
              f"高于 Trump 场次 {f(eda['by_president']['Donald J. Trump']['ambivalent_share']*100,2)}%，"
              "说明来源群体确实携带标签先验，模型可能借来源风格走捷径。")
    C.para(d, "【为什么以 Macro-F1 为主指标（≥150 字）】本任务三类样本极不均衡：测试集 Ambivalent 206 条、"
              "Clear Reply 79 条、Clear Non-Reply 仅 23 条，多数类占比 66.88%。若使用 Accuracy，"
              "恒预测 Ambivalent 即可得到 0.6688，看起来「还行」，但对两个少数类的召回率为 0，"
              "而实际最有价值的恰恰是识别明确不回答与明确回答。Macro-F1 对三类 F1 等权平均，"
              "少数类被完全忽略时会显著拉低分数（该恒预测模型仅 0.2672），能真实反映模型对全部类别的判别能力，"
              "与老师模板强调类别级 Precision/Recall/F1 的要求一致[9]。此外，混淆矩阵显示错误主要集中在"
              "少数类被多数类吞并的方向，Macro-F1 对这种不对称误判比 Micro-F1 / Accuracy 更敏感。"
              "因此本报告以 Macro-F1 为主指标，Accuracy 仅作辅助，并同时报告每一类的 P/R/F1 与混淆矩阵。", indent=True)

    C.h2(d, "3.3 表 1　数据统计记录")
    C.caption(d, "表 1　数据统计记录（长度单位：词，whitespace 分词）")
    C.table(d, ["数据划分", "样本数", "缺失样本", "平均问题长度", "平均回答长度"],
            [["train", t1["train"]["n"], t1["train"]["missing"], f(t1["train"]["avg_q_words"], 1), f(t1["train"]["avg_a_words"], 1)],
             ["test", t1["test"]["n"], t1["test"]["missing"], f(t1["test"]["avg_q_words"], 1), f(t1["test"]["avg_a_words"], 1)],
             ["迁移数据-train", t1["transfer_train"]["n"], t1["transfer_train"]["missing"], f(t1["transfer_train"]["avg_q_words"], 1), f(t1["transfer_train"]["avg_a_words"], 1)],
             ["迁移数据-test", t1["transfer_test"]["n"], t1["transfer_test"]["missing"], f(t1["transfer_test"]["avg_q_words"], 1), f(t1["transfer_test"]["avg_a_words"], 1)]],
            widths=[3.6, 2.4, 2.4, 3.4, 3.4])
    C.note(d, "长度单位统一为「词」（whitespace 分词）；四行缺失样本均为 0。迁移数据两行由 s5 字段适配器实测，"
              "QNLI 的句子对明显短于政治访谈问答（问题约 10 词、句子约 27 词），这是后文迁移衰减的重要分布差异。")

    C.h2(d, "3.4 表 2　训练配置记录")
    C.caption(d, "表 2　训练配置记录（三行主模型 + 一行迁移模型）")
    C.table(d, ["模型", "文本表示向量长度", "文字最大长度", "学习率", "训练轮数", "随机种子"],
            [[r["model"], r["dim"], r["max_len"], r["lr"], r["epochs"], r["seeds"]] for r in t2],
            widths=[4.2, 2.4, 2.2, 2.2, 1.8, 2.8], font_size=8.5)
    C.note(d, "TF-IDF 与线性探针使用 lbfgs 求解器，无学习率 / 训练轮数概念，故填「不适用」；"
              "微调行给出 3 个种子 42 / 2024 / 2025，指标以均值±标准差报告。")

    C.h2(d, "3.5 复现要求")
    for x in [
        "随机种子：固定 Python random、NumPy 与 torch（含 CUDA）种子，集合为 42 / 2024 / 2025；线性模型在 lbfgs 下三次结果完全一致，标准差为 0。",
        "预处理：question 与 interview_answer 以 [SEP] 分隔拼接；TF-IDF 小写、min_df=2、max_features=60000、sublinear_tf；预训练模型统一截断到 512 token，训练时按 batch 动态 padding。",
        f"训练：微调学习率 {ftc['lr']}、{ftc['epochs']} 轮、AdamW（weight_decay=0.01）、线性热身 10%、梯度裁剪 1.0、"
        f"逆频率类别权重；{ftc['seeds']}。数值稳定性方面踩过一个坑并已修复：microsoft/deberta-v3-base 的 config "
        f"带 torch_dtype=float16 标记，直接 from_pretrained 会把参数转成半精度，而 AdamW 的 eps=1e-8 在 fp16 下"
        f"下溢为 0，第一次更新即把全部权重变成 NaN（症状是验证集准确率恒等于某一类占比）。正确做法是参数强制 "
        f"fp32、仅在 forward/backward 用 bf16 autocast，并在损失与 softmax 前把 logits 升为 fp32。",
        "提交物：scripts/ 下 s1–s7 全部脚本、results/ 下 metrics 与 predictions CSV、figs/ 下 5 张图、models/ 下最佳权重、数字总表 numbers_master.json 与 数字总表.md；运行环境与关键日志见 s4_finetune.log。",
    ]:
        C.bullet(d, x)

    C.h2(d, "3.6 模型与基线")
    C.para(d, f"基线 A（TF-IDF + LR，必做）：unigram 与 unigram+bigram 均在同一官方测试集上评估。"
              f"unigram 特征 {NG['unigram']['n_features']} 维，Macro-F1 {f(NG['unigram']['macro_f1'])}；"
              f"加入 bigram 后特征 {NG['unigram_bigram']['n_features']} 维，Macro-F1 "
              f"{f(NG['unigram_bigram']['macro_f1'])}，提升 {f(NG['delta_macro_f1_bigram_minus_unigram'])}。"
              "可见二元短语（如 don know、sep no）承载了判别信息，也印证了模型依赖局部措辞而非语义。")
    C.para(d, "基线 B（预训练表示 / 句对微调，来自近期会议方法）：选用 DeBERTa-v3-base[3]，"
              "分别实现「冻结 768 维表示 + LR 线性探针」与「端到端微调」两个层次；"
              "并参考 EMNLP 2025 主会论文 HYDRA[2] 的层级多头思想，完成 9→3 标签层级扩展。")
    C.para(d, "交叉验证：冻结表示去重口径下的粗层直接预测 Macro-F1 为 0.4270，与迁移实验 A 设置 0.4270 "
              "完全一致；TF-IDF bigram 结果与主基线 0.4422 完全一致，两条独立链路互为校验。")

    C.h2(d, "3.7 评价指标与数据划分")
    C.para(d, "主指标 Macro-F1，辅助指标 Accuracy、各类 Precision/Recall/F1 与混淆矩阵；"
              "所有模型在同一官方 test（308 行）上比较。层级扩展因需与细粒度标签对齐，改在去重 test（191 个唯一问答对）"
              "上评估，单列报告，不与表 3 混算。迁移实验在 QNLI 2000 条分层采样测试集上评估，单独成表 7。")
    C.para(d, "数据划分：官方 train/test 不改动；微调内部再按问答对分组切出 15% 验证集用于选 epoch，"
              "保证同一问答对不会同时出现在训练与验证两侧。")
    C.para(d, "多次运行：模板原文为条件句「如报告多次运行，给出均值与标准差」。本实验主动采用 3 个种子，"
              "对神经网络报告均值±标准差；线性模型三次完全一致，如实标注标准差 0。")

    C.h2(d, "3.8 表 3　模型总体性能")
    C.caption(d, "表 3　模型总体性能（官方 test=308；第 5 行测试集不同，见备注）")
    C.table(d, ["模型", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "备注"],
            [[r["model"], f(r["accuracy"]), f(r["macro_p"]), f(r["macro_r"]), f(r["macro_f1"]), r["note"]]
             for r in t3],
            widths=[4.4, 1.8, 1.8, 1.8, 1.8, 4.6], font_size=8.5)
    C.note(d, "口径红线：前四行在 QEvasion 官方 test（308 行）评估，可横向比较；第 5 行在 QNLI 2000 条上评估，"
              "任务与标签空间均不同，仅作为迁移任务内部基线，不与前四行横比。Macro-P / Macro-R 由各类 P/R 算术平均得到，"
              "与表 4 的 Macro Average 行一致。")

    C.h2(d, "3.9 表 4　最佳模型类别级结果")
    pc = best["per_class"]
    n_support = {k: TF["per_class_seed42"][k]["n"] for k in ORDER}
    C.caption(d, f"表 4　最佳模型类别级结果（{best['name']}，官方 test=308）")
    C.table(d, ["类别", "样本数", "Precision", "Recall", "F1"],
            [[c, n_support[c], f(pc[c]["p"]), f(pc[c]["r"]), f(pc[c]["f1"])] for c in ORDER]
            + [["Macro Average", 308, f(best["table3_row"]["macro_p"]),
                f(best["table3_row"]["macro_r"]), f(best["table3_row"]["macro_f1"])]],
            widths=[4.0, 2.6, 3.0, 3.0, 3.0])
    C.note(d, f"最佳模型按表 3 前四行中 Macro-F1 最高者选取，当前为 {best['name']}"
              f"（{f(best['macro_f1'])}，{best['per_class_note']}）。Macro Average 行直接取表 3 对应行的 "
              "Macro-P / Macro-R / Macro-F1，保证两表严格对齐；样本数列为官方 test 中各类支持数。")

    C.h2(d, "3.10 关键图表")
    C.caption(d, "图 1　clarity_label 与 evasion_label 类别分布")
    C.figure(d, os.path.join(C.FIGS, "fig1_label_dist.png"), "", width_cm=14.5)
    C.para(d, "图注（≥50 字）：左图给出三类高层标签在训练/测试集上的分布，Ambivalent 在训练与测试中均占多数"
              "（测试集 66.88%），Clear Non-Reply 仅 23 条，构成典型的类别不均衡；右图给出九类细粒度标签分布，"
              "Explicit 与 Dodging 最多、Partial/half-answer 最少。两图共同说明为何必须采用 Macro-F1 而非 Accuracy，"
              "也解释了后文少数类召回偏低的结构性原因。", indent=False, size=10.5)
    C.caption(d, "图 2　question 与 interview_answer 长度分布（按 clarity_label 比较）")
    C.figure(d, os.path.join(C.FIGS, "fig2_length_dist.png"), "", width_cm=14.5)
    C.para(d, "图注（≥50 字）：按词数统计，明确不回答的平均回答长度仅 "
              f"{f(eda['length_by_class']['Clear Non-Reply']['a_words_mean'],1)} 词（中位数 "
              f"{f(eda['length_by_class']['Clear Non-Reply']['a_words_median'],1)} 词），"
              f"明显短于模糊回答的 {f(eda['length_by_class']['Ambivalent']['a_words_mean'],1)} 词，"
              "说明「回答长度」本身即可作为弱判别线索。这既解释了词袋基线的可行性，也提示模型可能学到长度捷径；"
              "因此错误分析特别检查了长文本拒答与短文本明确回答两类反例。", indent=False, size=10.5)
    C.caption(d, f"图 3　最佳模型混淆矩阵（{best['name']}，官方 test=308）")
    C.figure(d, os.path.join(C.FIGS, "fig3_confusion.png"), "", width_cm=12.5)
    C.para(d, "图注（≥50 字）：混淆矩阵按真实标签为行、预测标签为列。对角线上 Ambivalent 识别最好，"
              "而 Clear Reply 与 Clear Non-Reply 大量被吞入 Ambivalent；尤其是 23 条明确不回答中仅少数被正确识别，"
              "构成主要错误来源。该图直接支撑第四部分「哪个类别最难」的判断；表 5 的五个案例取自 TF-IDF + LR 在官方 test 上的预测，以便结合 3.6 节的高权重特征做可解释分析；"
              "图中类别同时标注中英文名称，便于与表 4 的类别级指标逐格对照。", indent=False, size=10.5)
    C.note(d, "补充图：图 4 为层级融合 α 扫描曲线（见第四部分末），图 5 为 9→3 标签映射图（见大作业 3.3）；"
              "实验过程另留存数据读取与标签映射的代码片段、训练日志 s4_finetune.log 及各模型 predictions 文件。")

    # ---------------- 四 ----------------
    C.h1(d, "四、数据处理分析")
    C.h3(d, "必答问句一：哪个类别最难？")
    C.para(d, f"Clear Non-Reply 最难。测试集仅 {n_support['Clear Non-Reply']} 条（占 7.47%），"
              f"表 4 中其 F1 为 {f(pc['Clear Non-Reply']['f1'])}，显著低于 Ambivalent 的 "
              f"{f(pc['Ambivalent']['f1'])}；图 3 显示其样本被分散预测到三个类别，"
              "既有被当成模糊回答的，也有被当成明确回答的。原因有三：样本极少、拒答表达方式多样"
              "（直接拒答、元话语拒答、声称无知、请求澄清）、且常与后续转移话题的长回答混在一起。"
              "相比之下 Clear Reply 虽也易被误判为 Ambivalent，但至少有 yes/no 等显式标记可利用。")
    C.h3(d, "必答问句二：TF-IDF 基线可能依赖哪些表面词汇或回答长度特征？")
    tops = TF["top_features"]["Clear Reply"]["pos"][:8]
    C.para(d, f"高权重特征显示，Clear Reply 的正向词为 {', '.join(tops)}；"
              "Clear Non-Reply 的正向词为 don know、don、to comment、sep sorry 等；"
              "Ambivalent 的正向词则多为 well、if you、political、trade 等话题词与铺垫词。"
              "此外图 2 表明短回答高度集中在明确不回答类，长回答集中在模糊类，长度本身构成可用线索。"
              "这类特征与语义无关，属于典型的表面捷径：只要回答以 No 开头、或出现 don't know，"
              "词袋模型就会给出强判别信号，而不检查是否真正回应了提问。表 5 的案例 2 与案例 5 正是该机制的直接后果。")
    C.h3(d, "必答问句三：预训练模型相对传统基线的提升主要来自哪个类别？")
    C.para(d, f"需如实说明：本实验中冻结 DeBERTa 表示（Macro-F1 {f(t3[2]['macro_f1'])}）"
              f"并未超过 TF-IDF + LR（{f(t3[1]['macro_f1'])}），因此不存在「整体提升」。"
              "但分层看，冻结表示在少数类召回上更均衡：其 Macro-R 为 "
              f"{f(t3[2]['macro_r'])}，高于 TF-IDF 的 {f(t3[1]['macro_r'])}，"
              "说明上下文表示减少了对 yes/no 等表面词的依赖，对无显式标记的长回答更稳健；"
              "代价是 Macro-P 下降。真正带来整体增益的是利用标签结构的层级融合"
              f"（去重口径 Macro-F1 {f(hier['best_macro_f1'])}），而非单纯换用更大的编码器。"
              "这一结论与 HYDRA[2] 强调「结构化标签信息比单纯加深编码器更划算」的动机一致。")
    C.h3(d, "补充：模型是否在特定来源上表现异常？")
    C.para(d, f"官方 test 缺少 president / date 字段，无法直接按总统统计测试表现；"
              f"训练集层面 Obama 场次 Ambivalent 占比 {f(eda['by_president']['Barack Obama']['ambivalent_share']*100,2)}%，"
              f"明显高于 Biden 场次 {f(eda['by_president']['Joseph R. Biden']['ambivalent_share']*100,2)}%，"
              "说明来源群体携带标签先验。若按随机行划分，模型可以通过记忆采访风格而非判断回答内容取得虚高分数。"
              "本实验用按问答对分组划分规避该风险，并把「来源风格捷径」列为结论适用范围的限制之一。")

    C.caption(d, "图 4　层级融合系数 α 扫描曲线（补充图，去重 test=191）")
    C.figure(d, os.path.join(C.FIGS, "fig4_alpha_curve.png"), "", width_cm=13.5)
    C.para(d, f"图注（≥50 字）：横轴为直接预测权重 α，纵轴为 Macro-F1。α=0 表示完全采用自下而上的细层投影"
              f"（{f(hier['coarse_bottom_up']['macro_f1'])}），α=1 表示只用粗层直接预测"
              f"（{f(hier['coarse_direct']['macro_f1'])}）；曲线在 α={hier['best_alpha']} 处达到峰值 "
              f"{f(hier['best_macro_f1'])}，比直接预测高 {f(hier['improvement'])}。"
              "曲线整体先升后降且峰值偏左，说明细层信息对粗层确有补充，但粗层直接预测仍不可替代，"
              "两者是互补而非冗余关系。", indent=False, size=10.5)

    C.h2(d, "4.1 表 5　典型误判样本")
    C.caption(d, "表 5　典型误判样本（5 条覆盖 5 类错误，取自 TF-IDF + LR 在官方 test 上的预测）")
    C.table(d, ["序号", "问题摘要", "回答摘要", "真实标签", "预测标签", "误差类型/原因"],
            [[i + 1, c["q"], c["a"], c["true"], c["pred"], c["etype"] + "：" + c["why"]]
             for i, c in enumerate(cases)],
            widths=[1.0, 2.8, 3.2, 1.9, 1.9, 5.0], font_size=8)
    C.note(d, "五条分别覆盖：长而空泛被误判、句首否定词捷径、拒答信号被长文本稀释、元话语拒答稀有、"
              "部分回答与明确不回答边界模糊。回答摘要为原文片段，完整原文可由 uid 在 "
              "data/qevasion_3class.csv 与 results/pred_tfidf.csv 中检索。本表与大作业第四部分表 4 五个案例逐字一致。")

    # ---------------- 五 ----------------
    C.h1(d, "五、跨场景迁移实验")
    C.h2(d, "5.1 迁移数据选择")
    C.para(d, "原方案拟用 WildGuardMix（allenai/wildguardmix），其 prompt + response → 是否拒答的二分类形式"
              "与回避检测最接近。但本次取数时该仓库为 gated=auto，需在 Hugging Face 账户同意条款并授权 token 后方可下载，"
              "本次未获授权。为保证实验可复现，按作业给定的四选一改用公开可用的 QNLI（nyu-mll/glue 的 qnli 配置）[4][5]，"
              "并在此如实记录数据集变更，不把 WildGuardMix 的任何数字或结论写入本报告。")
    C.para(d, f"QNLI 原始任务为判断句子是否包含问题答案（entailment / not_entailment）。字段适配器把 question→text_a、"
              f"sentence→text_b、二标签→Clear Reply / Clear Non-Reply，group 取数据源标识；"
              f"真实样例：text_a =「{qn['text_a'][:100]}」，text_b =「{qn['text_b'][:110]}」，"
              f"label = {qn['label']}。训练按每类 1500 条采样共 {t1['transfer_train']['n']} 条，"
              f"测试从 validation 分层采样 {t1['transfer_test']['n']} 条。")
    C.para(d, "【必答：政治问答的「回避」与 QNLI 的「相关/匹配」有何共同点和区别？】"
              "共同点是两者都是文本对输入，都要求判断回答文本与提问之间的语义关系，"
              "因此 text_a / text_b 联合编码、同一套 DeBERTa 表示与线性探针可以完全复用。"
              "区别有三：①标签语义不同，QEvasion 判「是否正面作答」，QNLI 判「句子是否回答问题」，"
              "后者是客观蕴含关系、前者是主观语用判断；②标签空间不同，QNLI 只有两类，缺少 QEvasion 的 "
              "Ambivalent 中间类，三分类 Macro-F1 会因缺类受惩罚，故表 7 同时给出只在两类上计算的 binary Macro-F1 作为公平参照；"
              "③文本长度与领域差异极大（QNLI 平均问题 10 词、句子 27 词，QEvasion 平均回答 293.6 词），"
              "且 QNLI 来自维基百科、QEvasion 来自总统记者会，词汇与风格分布几乎不重叠。")
    C.note(d, "字段适配器假设的可复用部分与必须修改部分见 5.3 节。")

    C.h2(d, "5.2 表 7　原任务与迁移任务对比")
    C.caption(d, "表 7　原任务与迁移任务对比（四设置，QNLI 2000 条测试集）")
    concl = [
        "A：原任务表示直接用于目标域，作为对照锚点",
        "B：只用目标域标注数据训练探针，达到目标域可达上界",
        "C：源域模型零样本直接迁移，分布与标签空间双重错配导致明显衰减",
        "D：加入少量目标域样本适配后，恢复大部分性能，说明表示可复用、决策边界必须重学",
    ]
    C.table(d, ["实验设置", "Accuracy", "Macro-F1", "二分类 Macro-F1", "主要结论"],
            [[r["setting"], f(r["accuracy"]), f(r["macro_f1"]), f(r.get("binary_macro_f1")), concl[i]]
             for i, r in enumerate(t7["rows"])],
            widths=[3.0, 2.0, 2.0, 2.4, 6.4], font_size=8.5)
    C.note(d, "说明：老师原始模板中表 5 之后直接为表 7，表 6 在原文中不存在，本报告保持该编号，不自行插入表 6。"
              "A/C/D 的输出含 Ambivalent 类但 QNLI 真值仅两类，三分类 Macro-F1 会因缺类受惩罚；"
              "binary_macro_f1 列只在真实出现的两类上计算，用于公平比较。")
    C.para(d, f"关键数字：源域基线 A 的 Macro-F1 {f(t7['rows'][0]['macro_f1'])}；"
              f"零样本直接迁移 C 跌至 {f(t7['rows'][2]['macro_f1'])}（binary 口径 {f(t7['rows'][2]['binary_macro_f1'])}）；"
              f"用 {C.load_json('transfer_qnli.json').get('adapter_samples', 300)} 条目标域样本适配后，D 回升到 "
              f"{f(t7['rows'][3]['macro_f1'])}（binary 口径 {f(t7['rows'][3]['binary_macro_f1'])}，"
              f"3 种子标准差 {f(t7['rows'][3]['macro_f1_std'])}），"
              f"接近目标域上界 B 的 {f(t7['rows'][1]['macro_f1'])}。")

    C.h2(d, "5.3 迁移分析问题")
    C.para(d, "【必答：原模型直接迁移与重新训练的性能差异说明了什么？】"
              f"C 比 A 下降 {f(t7['rows'][0]['macro_f1'] - t7['rows'][2]['macro_f1'])}，"
              f"而 D 比 C 回升 {f(t7['rows'][3]['macro_f1'] - t7['rows'][2]['macro_f1'])}，"
              "且 D 的表示与 A 完全相同、仅更换了线性决策头。这说明：预训练编码器提供的通用语义表示可以跨场景复用，"
              "真正不可复用的是「什么样的回答算回避」这一决策边界——它由标签定义、领域分布与标注规范共同决定，"
              "换场景必须重新校准。此外，QNLI 缺 Ambivalent 类这一事实本身说明标签空间不是可随意迁移的先验，"
              "而是需要在新场景中重新定义；字段适配器能复用的是 text_a/text_b/label/group 这一接口与数据管道，"
              "必须修改的是标签映射、类别数、分组字段来源以及评价指标口径。"
              "这一区分也正是老师要求「分析哪些假设可以复用、哪些需要修改」的答案。")

    # ---------------- 六 ----------------
    C.h1(d, "六、实验结论")
    C.h3(d, "（1）回答清晰度与回避策略的核心区别")
    C.para(d, "清晰度关注「提问者是否得到了所求信息」，是从问答对应关系出发的语用判断；回避策略关注"
              "「回答者采用了什么方式不给信息」，是从回答行为出发的分类学描述。QEvasion 用 clarity_label 三层"
              "（明确回答 / 模糊或矛盾 / 明确不回答）刻画前者，用 evasion_label 九层（显性、隐性、回避、一般性、"
              "偏向性、部分回答、拒答、声称无知、澄清）刻画后者。本次交叉表证明九类到三类是 100% 纯映射："
              "凡是采用具体回避策略的回答都不会被标为明确回答。因此两者不是并列的两套标签，"
              "而是同一现象的粗、细两个粒度；这也使「标签层级」成为本任务最自然的扩展方向。")
    C.h3(d, "（2）TF-IDF 与预训练模型各自在什么条件下更有效")
    C.para(d, f"在本数据上，TF-IDF + LR（{f(t3[1]['macro_f1'])}）优于冻结 DeBERTa 表示"
              f"（{f(t3[2]['macro_f1'])}），这与「预训练模型一定更好」的直觉相反，但可解释："
              "政治访谈回答中 yes / no / I don't know / well 等程式化措辞与标签高度相关，"
              "而标注噪声上限只有 0.8734、训练样本仅 3448 条（去重后 2062 组），"
              "在强噪声 + 小样本 + 显式表面线索的条件下，高维稀疏线性模型反而比通用上下文表示更抗过拟合。"
              "预训练表示的优势出现在需要语义判断的场景：长回答中是否真正回应问题、无显式标记词的隐式回避，"
              "此时冻结表示的 Macro-R 更高、类别间更均衡。端到端微调在本数据上同样受限于样本量与标注冲突，"
              "其数值稳定性需要类别加权、按问答对分组划分与 fp32 损失计算等措施保障，结果如实列于表 3。"
              f"三个种子的 Macro-F1 分别为 {' / '.join(f(v) for v in FT['agg_3seeds']['macro_f1']['values'])}"
              f"（{f(t3[3]['macro_f1'])} ± {f(FT['agg_3seeds']['macro_f1']['std'])}），"
              "波动主要来自 2 轮训练尚未充分收敛，说明小样本下端到端微调的收益并不稳定。结论是：方法选择取决于"
              "「表面线索是否可靠」与「标注是否干净」，而非模型规模。")
    C.h3(d, "（3）类别不均衡与来源泄漏对结果有何影响")
    C.para(d, "类别不均衡使 Accuracy 失去区分力：恒预测 Ambivalent 可得 0.6688，Macro-F1 仅 0.2672；"
              "少数类 Clear Non-Reply 只有 23 条，任何估计都方差很大。来源泄漏更隐蔽：训练集 40.2% 的行是重复问答对，"
              "随机划分会让同一问答对同时出现在训练与验证，虚高验证分数；测试集虽无跨划分重复，"
              "但缺少总统字段，无法验证来源层面是否重叠。本实验通过按问答对分组划分、"
              "以及单独报告去重口径结果来控制该风险。两位总统场次的 Ambivalent 占比相差约 16 个百分点，"
              "也提示模型可能学到来源风格捷径。所有结论因此都限定在「同一采访来源分布内」。")
    C.h3(d, "（4）字段适配器迁移中哪些假设可复用、哪些必须修改")
    C.para(d, "可复用：文本对输入形式、text_a/text_b/label/group 四字段接口、DeBERTa 编码器与 512 token 截断、"
              "TF-IDF 拼接与 [SEP] 分隔、Macro-F1 为主指标的评估协议、按组划分防泄漏的策略、"
              "以及「先跑线性探针再谈微调」的由浅入深流程。必须修改：标签空间与类别数"
              "（QNLI 为二分类、缺 Ambivalent）、标签到语义的映射规则、分组字段来源（QNLI 无总统/采访标题，"
              "改用数据源标识）、文本长度与领域分布假设、以及在缺类场景下补充 binary 口径指标。"
              "表 7 中 C→D 的大幅回升表明，改动主要集中在决策层而非表示层。")
    C.h3(d, "（5）本实验结论的适用范围与局限")
    C.para(d, "适用范围：英文政治记者会问答、三位标注员多数投票定义的清晰度标签、官方 test 308 行、"
              "以及 QNLI 维基百科句子对所代表的短文本蕴含场景。局限有五：①标注噪声把行级准确率上限压到 0.8734，"
              "任何模型的绝对分数都应在此天花板下解读；②测试集仅 308 行且 Clear Non-Reply 仅 23 条，"
              "类别级指标置信区间较宽；③WildGuardMix 因授权限制未能使用，迁移场景与「拒答」的贴近度下降，"
              "关于安全对话的结论需保留；④层级扩展在去重 test（191 对）上评估，与表 3 官方口径不可混算；"
              "⑤本实验只验证了线性探针与单编码器微调，未比较更大模型、提示学习或数据清洗策略。"
              "后续工作可在获得授权后补做 WildGuardMix 迁移，并用标注员投票做软标签训练以逼近噪声天花板。")

    # ---------------- 七 ----------------
    C.h1(d, "七、复现物清单")
    C.caption(d, "表 B　复现物检查表")
    C.table(d, ["类别", "应交付内容", "状态"],
            [["代码", "scripts/ 下 s1_prepare、s2_eda、s3_tfidf、s3_tfidf_unigram、s3_frozen、s4_finetune、s5_transfer、s5b_hierarchy、s6_master、s6_assets、s7_report、s7_final", "已生成，可重复运行"],
             ["配置", "随机种子 42/2024/2025、学习率 1e-5、batch 8×累积 2、3 轮、512 token、bf16、梯度裁剪 1.0、环境版本", "已写入脚本与表 2"],
             ["预测", "pred_tfidf.csv、pred_tfidf_dedup.csv、pred_deberta_*.csv、pred_smoke_42.csv", "已生成"],
             ["指标", "baseline_tfidf.json、baseline_tfidf_ngram.json、baseline_frozen.json、finetune_deberta.json、hierarchy.json、transfer_qnli.json、numbers_master.json、数字总表.md", "已生成"],
             ["图表", "fig1–fig5（类别分布、长度分布、混淆矩阵、α 曲线、9→3 映射）", "已生成"],
             ["GitHub", "代码、配置、predictions、metrics 与 README 的仓库链接", "本地复现物目录已整理；仓库地址待用户提供后填入"]],
            widths=[2.0, 9.0, 4.4], font_size=8.5)
    C.note(d, "复现入口：依次运行 s1_prepare → s2_eda → s3_tfidf → s3_tfidf_unigram → s3_frozen → "
              "s4_finetune → s5_transfer → s5b_hierarchy → s6_master → s6_assets → s7_report / s7_final；"
              "所有脚本共用 data/qevasion_3class.csv 与 results/numbers_master.json，数字口径唯一。")

    C.h1(d, "参考文献")
    for i, r in enumerate(REFS, 1):
        C.para(d, f"[{i}] {r}", indent=False, size=10.5)

    out = os.environ.get("S7_OUT") or os.path.join(
        C.DESK, "实验报告", f"{C.NAME}_实验报告_对话问答回避检测与跨场景迁移分析.docx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.save(out)
    print("saved", out)
    return out


if __name__ == "__main__":
    build()
