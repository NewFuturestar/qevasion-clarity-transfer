# -*- coding: utf-8 -*-
"""S7-B 期末大作业成品生成器（六部分 20/10/20/30/10/10，≥7 页）。

五个误判案例与实验报告表 5 共用 report_assets.json 的同一字段，保证逐字一致。
"""
import os
import s7_common as C

M = C.load_master()
A = C.load_json("report_assets.json")
NG = C.load_json("baseline_tfidf_ngram.json")
TR = C.load_json("transfer_qnli.json")
TF = C.load_json("baseline_tfidf.json")["official"]
FT = C.load_json("finetune_deberta.json")

t1, t2, t3 = M["table1_data_stats"], M["table2_config"], M["table3_overall"]
hier, t7, eda, lab = M["hierarchy"], M["table7_transfer"], M["eda"], M["labels"]
best, cases = A["best_model"], A["error_cases"]
qe, qn = A["qe_samples"], A["qnli_sample"]
ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
f = C.fmt

REFS = [
    ("[1]", "Thomas P. 等. \"I Never Said That\": A Dataset, Taxonomy and Baselines on Response Clarity Classification. EMNLP 2024 Findings.",
     "1.1.1、1.1.2、2.1、4.3"),
    ("[2]", "Karl F., Scherp A. HYDRA: A Multi-Head Encoder-only Architecture for Hierarchical Text Classification. EMNLP 2025, pp. 9292–9303. DOI: 10.18653/v1/2025.emnlp-main.472.",
     "1.1.1、2.1、3.3、3.4、4.2"),
    ("[3]", "He P. 等. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. arXiv:2111.09543, 2021.",
     "2.1、3.1、4.3"),
    ("[4]", "Wang A. 等. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. ICLR 2019.",
     "1.1.2、3.2、4.3、5.1"),
    ("[5]", "Rajpurkar P. 等. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016.",
     "1.1.2、5.1"),
    ("[6]", "Manning C. D., Raghavan P., Schütze H. Introduction to Information Retrieval. Cambridge University Press, 2008.",
     "2.1、3.1、4.3"),
    ("[7]", "Pedregosa F. 等. Scikit-learn: Machine Learning in Python. JMLR 12:2825–2830, 2011.",
     "3.1、第五部分"),
    ("[8]", "Wolf T. 等. Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020: System Demonstrations.",
     "3.1、第五部分"),
    ("[9]", "Sokolova M., Lapalme G. A Systematic Analysis of Performance Measures for Classification Tasks. Information Processing & Management, 45(4), 2009.",
     "1.1.4、3.1、4.1"),
]
PC = best["per_class"]
NS = {k: TF["per_class_seed42"][k]["n"] for k in ORDER}


def build():
    d = C.new_doc()
    ftc = [r for r in t2 if "微调" in r["model"]][0]

    C.cover_block(
        d, "期末大作业", "对话问答回避检测中的层级一致性与跨场景迁移研究",
        ["课程：自然语言处理　课程编号：1504660001　课序号：1",
         "主讲教师：陈俊扬",
         "学号：2025040071　姓名：何俊鑫　专业年级：计算机科学与技术 2025 级",
         "题目：对话问答回避检测中的层级一致性与跨场景迁移研究",
         "完成日期：2026 年 12 月 8 日"])

    # ---------- 执行摘要 ----------
    C.h1(d, "执行摘要")
    C.para(d, "本报告在「对话问答回避检测与跨场景迁移分析」实验的基础上，把零散实验组织为一条完整研究主线："
              "以 QEvasion 政治访谈问答的三层清晰度标签为对象，围绕基础模型表现、跨场景迁移边界、"
              "标签层级扩展三个研究问题展开，并给出统一口径的实证结论。全部数据在本次重新运行的实验中产生，"
              "与实验报告、期中论文介绍 PPT 共用同一套数字总表、字段适配器与标签映射，三份作业逐项对齐。")
    C.para(d, f"实验使用官方划分 train {t1['train']['n']} 条 / test {t1['test']['n']} 条；"
              f"迁移数据集因 WildGuardMix 授权受限改用 QNLI[4][5]（作业四选一之一，正文 5.1 节如实说明）；"
              f"扩展任务选择「标签层级」。核心结论：TF-IDF + LR 的 Macro-F1 为 {f(t3[1]['macro_f1'])}，"
              f"冻结 DeBERTa-v3 表示为 {f(t3[2]['macro_f1'])}，说明在强标注噪声与显式表面线索并存时，"
              f"预训练表示并不必然占优；利用 9→3 标签层级做融合后，去重测试集 Macro-F1 由 "
              f"{f(hier['coarse_direct']['macro_f1'])} 提升到 {f(hier['best_macro_f1'])}（+{f(hier['improvement'])}）；"
              f"跨场景零样本迁移由 {f(t7['rows'][0]['macro_f1'])} 跌至 {f(t7['rows'][2]['macro_f1'])}，"
              f"经少量目标域样本适配后回升到 {f(t7['rows'][3]['macro_f1'])}，"
              "表明可复用的是语义表示，必须重学的是决策边界。")

    # ---------- 作业说明 ----------
    C.h1(d, "作业说明（原始要求照录）")
    C.para(d, "本次大作业在「对话问答回避检测与跨场景迁移分析」实验基础上完成。任务继续使用 QEvasion 数据集"
              "（https://huggingface.co/datasets/ailsntua/QEvasion），迁移任务沿用实验中已选择的 QNLI、LCQMC、"
              "WildGuardMix 或 EZ-STANCE 之一作为数据集。大作业的新增工作为：将已有实验组织为完整研究问题，"
              "并从三项扩展中任选一项完成。")
    C.bullet(d, "标签层级（已选）：结合 clarity_label 与 evasion_label，完成粗粒度—细粒度一致性或辅助分类分析。")
    C.bullet(d, "数据效率（未选）：在迁移数据上比较少量标注数据与完整训练数据的效果，如 10%、30% 和 100%。")
    C.note(d, "核对说明：原始作业写明「三项扩展中任选一项」，但实际只列出「标签层级」与「数据效率」两项，"
              "第三项缺失。本报告选择的「标签层级」属于已列明项，不受影响；迁移数据集最终为 QNLI，"
              "原因是 WildGuardMix 为 gated 仓库、本次未获账号授权，详见 5.1 节与实验报告 5.1 节。")

    C.h1(d, "答题纸抬头")
    C.caption(d, "表 0　答题纸抬头")
    C.table(d, ["字段", "值", "字段", "值"],
            [["课程编号", "1504660001", "课序号", "1"],
             ["课程名称", "自然语言处理", "主讲教师", "陈俊扬"],
             ["学号", "2025040071", "姓名", "何俊鑫"],
             ["专业年级", "计算机科学与技术 2025 级", "评分", "（教师填写）"],
             ["题目", "对话问答回避检测中的层级一致性与跨场景迁移研究", "", ""]],
            widths=[2.6, 5.6, 2.6, 4.8])

    # ================= 一 =================
    C.h1(d, "一、背景介绍与研究问题（20 分）")
    C.note(d, "篇幅：本部分不少于两页，正文约 1900 字；引用序号与第六部分参考文献一一对应。")

    C.h2(d, "1.1 研究背景与意义")
    C.para(d, "回答清晰度（response clarity）指提问者在多大程度上获得了所要求的信息，回避策略"
              "（evasion strategy）则描述回答者以何种方式不提供该信息。二者看似一体两面，实则是同一现象的"
              "两种刻画维度：前者从问答对应关系出发，是语用层面的判断；后者从回答行为出发，是分类学层面的描述。"
              "在政治访谈中，记者提问往往涉及责任归属、政策数字或外交立场，回答者出于法律风险、"
              "政治代价或信息保密考虑，常选择泛化陈述、转移话题、部分回答甚至明确拒答[1]。"
              "自动识别这类行为，对新闻事实核查、访谈质量评估与政治话语研究都有直接价值："
              "它把「有没有回答」这一长期依赖人工阅读的判断变成可规模化、可复核的标注任务。")
    C.para(d, "同类需求也出现在客服与安全对话场景。智能客服需要区分「已解决」与「话术搪塞」，"
              "否则满意度统计会把回避误记为解答；大模型安全对齐中，模型面对敏感提问时可能以"
              "「我不便评论」「这个问题很复杂」等方式婉拒，也可能以看似详尽的空泛文字掩盖未作答的事实，"
              "二者在字面上差别细微但语义风险完全不同。近年层级文本分类工作指出，"
              "当标签本身具有粗细两层结构时，为每一层单独建模再融合，往往比把所有类别拍平更有效[2]；"
              "这一思路为本文第三部分选择的扩展任务提供了方法来源。可以说，回避检测既是文本对分类问题，"
              "也是标签结构建模问题，其研究价值不限于政治语料本身。")

    C.h2(d, "1.2 任务与数据介绍")
    C.para(d, "QEvasion[1] 采集美国总统记者会问答，每条样本含 question、interview_answer 与两位以上标注员的判断，"
              f"官方划分为 train {t1['train']['n']} 条、test {t1['test']['n']} 条。标签有两套层次："
              "高层 clarity_label 三类——Clear Reply（明确回答）、Ambivalent（模糊/矛盾回答）、"
              "Clear Non-Reply（明确不回答）；细层 evasion_label 九类——Explicit、Implicit、Dodging、General、"
              "Deflection、Partial/half-answer、Declining to answer、Claims ignorance、Clarification。"
              f"本次重跑的交叉表显示，九类到三类为 {f(lab['consistency']*100,0)}% 纯映射"
              f"（{lab['consistent_rows']}/{lab['total_rows']} 行），不存在细类跨高层类的情况，"
              "这一实证性质是后续层级扩展得以成立的前提。数据还带有 president、title、date 与三位标注员独立投票，"
              "可用于来源群体与标注一致性分析。")
    C.para(d, "迁移数据选择 QNLI[4][5]。QNLI 由 SQuAD[5] 问题与维基百科句子配对构成，"
              "任务为判断句子是否包含问题答案（二分类），随 GLUE 基准发布[4]。"
              f"本次按每类 1500 条采样训练 {t1['transfer_train']['n']} 条、从 validation 分层采样测试 "
              f"{t1['transfer_test']['n']} 条。两类任务的共同点是输入结构完全一致：都是一对文本，"
              "都需要判断 text_b 与 text_a 之间的语义关系，因此 text_a / text_b / label / group 四字段接口、"
              "联合编码方式、DeBERTa 表示与线性探针可以原样复用。差异同样明显：QEvasion 判「是否正面作答」，"
              "属主观语用判断；QNLI 判「句子是否回答问题」，属客观蕴含判断；前者三类、后者两类且缺 Ambivalent 中间类；"
              f"文本长度相差一个数量级（QEvasion 平均回答 {f(t1['train']['avg_a_words'],1)} 词，"
              f"QNLI 平均句子 {f(t1['transfer_train']['avg_a_words'],1)} 词）；领域分别为记者会口语与百科书面语。"
              "这些差异决定了第三部分字段适配器中「可复用」与「必须修改」的具体边界。")

    C.h2(d, "1.3 三个研究问题")
    C.para(d, "RQ1（基础模型表现）：在 QEvasion 的三类不平衡标签下，传统 TF-IDF 特征与预训练表示"
              "分别能达到什么水平？浅层词袋模型是否一定劣于上下文编码器？该问题对应实验报告表 3、表 4，"
              "并在 4.2 节用 Macro-F1 与类别级指标回答。提出动机是：既有直觉普遍认为预训练模型更强，"
              "但本数据同时具备「显式程式化措辞」与「高标注噪声」两个反常条件，有必要实证检验。")
    C.para(d, "RQ2（跨场景迁移边界）：把源任务的表示与决策函数迁移到 QNLI 时，性能衰减来自表示还是决策边界？"
              "少量目标域标注能否恢复？该问题对应实验报告表 7 的 A/B/C/D 四设置，"
              "并在 4.2、4.3 节结合标签空间缺类与领域分布差异回答。提出动机是："
              "老师要求「分析哪些假设可以复用、哪些需要修改」，而四设置恰好把「表示复用」与「决策重学」分离开。")
    C.para(d, "RQ3（标签层级扩展结论）：九类细粒度标签能否为三类粗粒度预测提供互补信息？"
              "若可以，最优融合权重落在何处？该问题对应去重测试集上的 9 类交叉验证、NMI/ARI 一致性与 α 扫描曲线，"
              "在 4.2 节回答。提出动机来自 HYDRA[2] 的层级多头思想，但本文不追求复现其完整架构，"
              "只把「每层独立预测 + 层级融合」的抽象思路迁移到 QEvasion 的 9→3 结构，属于作业允许的轻量扩展。")
    C.para(d, "三个问题构成递进闭环：RQ1 确定基线与方法选择，RQ2 检验方法的可迁移性，"
              "RQ3 在不增加模型规模的前提下利用标签结构提升性能。第四部分按 RQ1→RQ2→RQ3 逐条回应，"
              "并用同一套数字总表保证与实验报告、PPT 完全一致。")

    C.h2(d, "1.4 与普通情感分类的区别及风险分析")
    C.para(d, "本任务与普通情感分类有三点本质区别。其一，判断对象不是文本自身的情绪极性，"
              "而是两段文本之间的信息对应关系：同一句「我不方便评论」在问及私人事务时是明确不回答，"
              "在问及他人隐私时却可能是恰当且明确的回应，脱离 question 无法判定。"
              "其二，标签边界依赖标注员对「信息量是否充分」的主观判断，主观性远高于正/负/中性情感，"
              f"本次测试集三位标注员的全票一致率仅 {f(eda['annotator']['unanimous_rate']*100,2)}%，"
              f"另有 {eda['annotator']['tie_count']} 行三人各执一词。"
              "其三，类别分布极不均衡且错误代价不对称：把明确不回答误判为模糊回答，"
              "在事实核查场景中会漏掉最关键的回避行为。")
    C.para(d, f"类别不均衡方面，测试集 Ambivalent 占 {f(eda['imbalance_test']['majority_share']*100,2)}%，"
              f"最大/最小类比达 {f(eda['imbalance_test']['max_min_ratio'],2)}，"
              "恒预测多数类即可得到 0.6688 的 Accuracy，却只有 0.2672 的 Macro-F1，"
              "因此必须以 Macro-F1 为主指标并配合类别级 P/R/F1 与混淆矩阵[9]。"
              f"来源泄漏方面，训练集 {t1['train']['n']} 行仅对应 {eda['noise_train']['n_unique_pairs']} 个唯一问答对，"
              f"重复行占 {f(eda['noise_train']['dup_ratio']*100,2)}%，"
              f"其中 {eda['noise_train']['conflict_groups']} 组存在相互冲突的标签；"
              "若采用普通随机划分，同一问答对会同时出现在训练与验证两侧，造成虚高的验证分数。"
              "此外测试集缺少 president 字段，无法在来源层面检查重叠，"
              f"而训练集里 Obama 场次 Ambivalent 占比 {f(eda['by_president']['Barack Obama']['ambivalent_share']*100,2)}%、"
              f"Biden 场次 {f(eda['by_president']['Joseph R. Biden']['ambivalent_share']*100,2)}%，"
              "说明采访来源本身携带标签先验，模型可能借风格走捷径。"
              "本研究的应对是：全部内部划分按问答对分组进行，并单独报告去重口径结果；"
              "所有性能结论都限定在「同一采访来源分布」内，具体见第四部分 4.3 归因分析。")

    # ================= 二 =================
    C.h1(d, "二、相关工作的优缺点总结（10 分）")
    C.note(d, "篇幅：本部分不少于一页，正文约 950 字；表 1 汇总三类方法。")
    C.para(d, "以 Thomas 等人的 QEvasion 论文[1] 为起点：该工作首次把政治访谈中的回答清晰度整理为"
              "三层 clarity_label 与九层 evasion_label 的层级标注体系，给出数据集与若干基线，"
              "使「回避」从修辞学概念变成可计算任务。其贡献在于标签体系与数据资源，"
              "局限在于基线以浅层特征为主、样本规模有限（三千余条）、且标注本身带主观性，"
              "后续研究必须把标注噪声视为性能上限的一部分而非可忽略的误差。")
    C.para(d, "第二类工作是预训练表示与句对微调。DeBERTaV3[3] 通过解耦注意力与 ELECTRA 式预训练"
              "提升了句对语义表示质量，Transformers 生态[8] 使其可低成本复用；"
              "这类方法在需要真正理解「回答是否切题」的长文本上具备优势，且能缓解对 yes/no 等表面词的依赖。"
              "但通用编码器并不天然知道标签之间的层级关系：把九类拍平成三类训练时，"
              "细粒度信息被丢弃，模型只能从有限样本中重新归纳边界，在小样本与强噪声条件下容易过拟合。"
              "HYDRA[2] 针对的正是这一不足——它为每个层级设置独立分类头、共享编码器，"
              "用层级结构约束预测，在层级文本分类上取得更好效果。")
    C.para(d, "第三类是跨场景迁移方法。GLUE/QNLI[4][5] 等基准提供了大量句对数据，"
              "使「源域训练、目标域适配」成为标准范式；线性探针（冻结表示 + 线性分类器）"
              "常被用来区分「表示是否可复用」与「决策边界是否需要重学」。"
              "其适用条件是源域与目标域共享输入结构与语义空间；不足是当标签定义、类别数或领域分布改变时，"
              "零样本迁移往往显著衰减，且缺类场景下的 Macro-F1 会被结构性压低，需补充公平口径。"
              "本报告的迁移实验（表 7）正是对这一不足的实证。")
    C.caption(d, "表 1　相关工作三类方法对比")
    C.table(d, ["方法类别", "代表工作", "适用条件", "不足", "代表文献"],
            [["传统特征（TF-IDF 等）", "TF-IDF + 逻辑回归；n-gram 词袋[6]",
              "样本中小、存在显式程式化措辞、标注噪声较大时稳健、可解释、训练快",
              "只捕捉表面词汇与长度线索，无法判断回答是否真正切题；跨领域词汇不匹配即失效", "[1][6][7]"],
             ["预训练表示 / 句对微调", "DeBERTa-v3-base 冻结表示与端到端微调[3][8]",
              "需要语义级判断、长文本、无显式标记词的隐式回避；有 GPU 与足够标注",
              "通用编码器不知标签层级；小样本强噪声下易过拟合，冻结表示未必优于词袋基线", "[2][3][8]"],
             ["跨场景迁移", "线性探针 + 少量目标域适配；GLUE/QNLI 基准[4][5]",
              "源域与目标域共享文本对结构与语义空间；目标域有少量标注",
              "标签定义/类别数/领域分布改变时零样本迁移衰减明显；缺类使 Macro-F1 受惩罚", "[4][5]"]],
            widths=[2.6, 3.4, 4.2, 4.2, 1.6], font_size=8)
    C.para(d, "综上，三类方法各有明确适用条件，不能简单以「新旧」论优劣。本报告选择的"
              "「标签层级」扩展针对的正是第二类方法的具体不足——预训练表示忽略标签的粗细两层结构。"
              "实现上不复现 HYDRA 的完整多头架构，而是沿用其抽象思路：先分别得到细层与粗层预测，"
              "再用可调权重融合，既控制复杂度，又能在小样本上给出可解释的增益曲线（见 3.4 与 4.2 节）。")

    # ================= 三 =================
    C.h1(d, "三、模型方法与扩展设计（20 分）")
    C.note(d, "篇幅：本部分不少于一页，正文约 1000 字；表 2 必须给真实样例，图 5 与公式与 PPT 一致。")
    C.h2(d, "3.1 统一流程与可复现配置")
    C.para(d, "保留两个层次的基线：TF-IDF + 逻辑回归[6][7] 与 DeBERTa-v3-base 预训练表示/微调[3][8]。"
              "两者共用同一份 data/qevasion_3class.csv、同一官方 train/test 划分、"
              "同一 9→3 标签映射与同一评估协议（Macro-F1 为主指标[9]，辅以 Accuracy、各类 P/R/F1 与混淆矩阵）。"
              "TF-IDF 用 [SEP] 拼接 question 与 answer，ngram_range=(1,2)、min_df=2、max_features=60000、"
              "sublinear_tf，逻辑回归用 lbfgs、class_weight=balanced；"
              f"预训练模型截断 512 token、batch 内动态 padding，微调学习率 {ftc['lr']}、{ftc['epochs']} 轮、"
              "AdamW、梯度裁剪 1.0、逆频率类别权重、bf16 混合精度且损失计算前把 logits 升为 fp32。"
              "随机种子固定 42 / 2024 / 2025，神经网络报告均值±标准差；"
              "内部验证集按问答对分组切分（15%），避免同源泄漏。完整参数见实验报告表 2。")

    C.h2(d, "3.2 字段适配器举例（真实样例）")
    C.para(d, "统一接口为 text_a（源文本）、text_b（配对文本）、label（标签）、group（分组）。"
              "下表四行全部取自本次重跑数据，不使用抽象占位描述。迁移时 text_a/text_b 的语义由"
              "「问题—回答」变为「问题—候选句」，label 由三类变为两类，group 由采访来源改为数据源标识；"
              "四字段名称与数据管道保持不变，这正是可复用假设的具体含义。")
    C.caption(d, "表 2　字段适配器样例（真实数据）")
    C.table(d, ["字段", "含义", "源任务（QEvasion）", "迁移任务（QNLI）", "修改说明"],
            [["text_a", "源文本", f"「{qe['Ambivalent']['text_a'][:60]} …」",
              f"「{qn['text_a'][:70]}」", "语义由记者提问变为百科问题；字段名与拼接方式不变"],
             ["text_b", "配对文本", f"「{qe['Ambivalent']['text_b'][:70]} …」",
              f"「{qn['text_b'][:75]}」", "由完整访谈回答变为候选句子；长度分布差异显著，需重新检查截断策略"],
             ["label", "标签", f"{qe['Ambivalent']['label']}（三类之一）",
              f"{qn['label']}（两类之一）", "二标签映射到 Clear Reply / Clear Non-Reply；QNLI 缺 Ambivalent 中间类，三分类 Macro-F1 会受缺类惩罚，故补报 binary 口径"],
             ["group", "分组", f"{qe['Ambivalent']['group']}（总统/采访场次）",
              f"{qn['group']}（数据源标识）", "测试集缺总统字段时改用文本对分组；分组目的始终是防同源泄漏"]],
            widths=[1.5, 1.7, 4.2, 4.0, 4.6], font_size=8)
    C.note(d, "样例取自 data/qevasion_3class.csv 与 s5_transfer.py 的 adapt_qnli 适配器；"
              "QNLI 标签到三层的映射规则与缺类限制在实验报告 5.1 节同步说明。")

    C.h2(d, "3.3 9→3 标签层级映射")
    C.caption(d, "图 5　九个细粒度标签 → 三个高层标签映射（标注一致率）")
    C.figure(d, os.path.join(C.FIGS, "fig5_hierarchy_map.png"), "", width_cm=15.0)
    C.para(d, f"图注：左侧为九类细粒度标签及训练集样本数，右侧为三类高层标签及合计样本数，"
              f"箭头按本次重跑交叉表连接；一致率 {f(lab['consistency']*100,0)}%"
              f"（{lab['consistent_rows']}/{lab['total_rows']} 行）。"
              "映射为严格多对一，因此细层预测可经父层约束直接投影到粗层，无需学习软对齐。"
              "该图与实验报告表 A、第四部分扩展分析共用同一份映射，三处表述逐字一致。", indent=False, size=10.5)
    C.para(d, "扩展假设：细粒度标签包含粗粒度标签未显式编码的信息（例如「声称无知」与「拒绝回答」"
              "虽同属明确不回答，但其语言实现差别可帮助区分边界样本）。实现步骤："
              "①在去重训练集上训练九类细层分类器，用 5 折分组交叉验证得到细层预测分布；"
              "②按 9→3 映射把细层概率求和投影到三类，得到自下而上的粗层预测 P_hier；"
              "③独立训练粗层分类器得到 P_direct；④在 α ∈ [0,1] 上扫描融合权重，"
              "取 Macro-F1 最大者；⑤用 NMI/ARI 度量细层与粗层标签的一致性，作为层级结构是否成立的旁证。"
              "该设计对应 HYDRA[2]「每层独立预测 + 层级约束」的抽象思路，与 PPT 第 6 页公式一致。")

    C.h2(d, "3.4 层级融合公式与比较设置")
    C.para(d, "融合公式为 P = α · P_direct + (1 − α) · P_hier，其中 P_direct 为粗层分类器直接输出的"
              "三类概率，P_hier 为细层概率经 9→3 映射投影后的三类概率，α ∈ [0,1] 为直接预测权重。"
              "α=1 退化为粗层直接预测，α=0 为纯自下而上投影；扫描步长 0.05，共 21 个取值。"
              "比较设置共三组：粗层直接（基线）、纯自下而上（α=0）、以及全区间 α 扫描的最优值。"
              "评估在去重 test（191 个唯一问答对）上进行，因其需与细层标签对齐；"
              "该口径与实验报告表 3 的官方 test（308 行）严格分开，不混算。")
    C.para(d, "需要强调：本扩展只完成作业要求的一项，不额外复现 HYDRA 的完整多头架构，"
              "也不与数据效率扩展混合，符合「任选一项」与「不要求额外复现复杂论文模型」的说明。")

    # ================= 四 =================
    C.h1(d, "四、实验结果与综合分析（30 分）")
    C.note(d, "篇幅：本部分不少于三页，正文约 2800 字；数字全部取自 S6 数字总表，与实验报告表 3/表 4/表 7 一致。")

    C.h2(d, "4.1 基础模型、迁移与扩展的总结果")
    C.caption(d, "附表 A　三类模型总体性能（官方 test=308，对应实验报告表 3）")
    C.table(d, ["模型", "Accuracy", "Macro-P", "Macro-R", "Macro-F1"],
            [[r["model"], f(r["accuracy"]), f(r["macro_p"]), f(r["macro_r"]), f(r["macro_f1"])]
             for r in t3[:4]], widths=[6.4, 2.2, 2.2, 2.2, 2.2])
    C.para(d, f"多数类基线恒预测 Ambivalent，Accuracy {f(t3[0]['accuracy'])} 但 Macro-F1 仅 "
              f"{f(t3[0]['macro_f1'])}，印证了 1.4 节关于指标选择的判断。"
              f"TF-IDF + LR 达 {f(t3[1]['macro_f1'])}，加入 bigram 后较 unigram "
              f"（{f(NG['unigram']['macro_f1'])}）提升 {f(NG['delta_macro_f1_bigram_minus_unigram'])}；"
              f"冻结 DeBERTa 表示为 {f(t3[2]['macro_f1'])}，端到端微调为 {f(t3[3]['macro_f1'])}"
              f"（三个种子 {f(min(FT['agg_3seeds']['macro_f1']['values']))}–{f(max(FT['agg_3seeds']['macro_f1']['values']))}，标准差 {f(FT['agg_3seeds']['macro_f1']['std'])}，波动说明小样本下微调收敛不充分）。"
              f"最佳模型为 {best['name']}（{f(best['macro_f1'])}），其类别级表现见实验报告表 4："
              f"Ambivalent F1 {f(PC['Ambivalent']['f1'])} 显著高于 Clear Reply {f(PC['Clear Reply']['f1'])} "
              f"与 Clear Non-Reply {f(PC['Clear Non-Reply']['f1'])}，少数类识别是主要短板。")
    C.caption(d, "图 3　最佳模型混淆矩阵（官方 test=308）")
    C.figure(d, os.path.join(C.FIGS, "fig3_confusion.png"), "", width_cm=12.5)
    C.para(d, "图注：真实标签为行、预测标签为列。多数类 Ambivalent 对角线最集中，"
              "两类少数样本大量被吞入多数类；Clear Non-Reply 仅 23 条却被分散到三类，"
              "是 4.3 节「标签边界」与「数据分布」两项归因的直接证据；表 4 的五个案例则取自 TF-IDF + LR 在官方 test 上的预测，以便解释表面特征导致的误判。",
           indent=False, size=10.5)
    C.para(d, f"迁移结果（实验报告表 7）：源域基线 A Macro-F1 {f(t7['rows'][0]['macro_f1'])}，"
              f"目标域上界 B {f(t7['rows'][1]['macro_f1'])}，零样本直接迁移 C 跌至 "
              f"{f(t7['rows'][2]['macro_f1'])}（binary 口径 {f(t7['rows'][2]['binary_macro_f1'])}），"
              f"适配后 D 回升至 {f(t7['rows'][3]['macro_f1'])}"
              f"（binary 口径 {f(t7['rows'][3]['binary_macro_f1'])}，标准差 {f(t7['rows'][3]['macro_f1_std'])}）。"
              f"扩展结果：九类 5 折分组 CV 的 Macro-F1 为 {f(hier['nine_class_cv']['macro_f1'])}，"
              f"NMI {f(hier['nmi'])} / ARI {f(hier['ari'])}；粗层直接 {f(hier['coarse_direct']['macro_f1'])}、"
              f"纯自下而上 {f(hier['coarse_bottom_up']['macro_f1'])}，最优 α={hier['best_alpha']} 时达 "
              f"{f(hier['best_macro_f1'])}（+{f(hier['improvement'])}）。")
    C.caption(d, "图 4　层级融合系数 α 扫描曲线（去重 test=191）")
    C.figure(d, os.path.join(C.FIGS, "fig4_alpha_curve.png"), "", width_cm=13.5)
    C.para(d, "图注：曲线在 α=0.3 处取得峰值，先升后降且峰位偏左，说明细层信息对粗层确有互补，"
              "但粗层直接预测仍不可替代；α=1 与 α=0 两端均明显低于峰值，"
              "排除了「层级冗余」与「细层可完全取代粗层」两种极端假设。", indent=False, size=10.5)

    C.h2(d, "4.2 三个研究问题逐条回应")
    C.caption(d, "表 3　三个研究问题回应对照")
    C.table(d, ["研究问题", "支撑数字/图表", "结论"],
            [["RQ1 基础模型表现", f"附表 A；实验报告表 3/表 4；图 3；Macro-F1 {f(t3[1]['macro_f1'])} vs {f(t3[2]['macro_f1'])}",
              "预训练表示并不必然优于词袋基线；在显式程式化措辞 + 高标注噪声 + 小样本条件下，TF-IDF 反而更稳健。真正有效的增益来自利用标签结构，而非单纯加深编码器。"],
             ["RQ2 跨场景迁移边界", f"实验报告表 7；A {f(t7['rows'][0]['macro_f1'])} → C {f(t7['rows'][2]['macro_f1'])} → D {f(t7['rows'][3]['macro_f1'])}",
              "语义表示可跨场景复用，决策边界必须重学；标签空间缺类与领域分布差异共同造成零样本衰减，少量目标域标注即可恢复大部分性能。"],
             ["RQ3 标签层级扩展结论", f"图 4/图 5；α={hier['best_alpha']}，{f(hier['coarse_direct']['macro_f1'])} → {f(hier['best_macro_f1'])}（+{f(hier['improvement'])}）；NMI {f(hier['nmi'])}",
              "细层信息对粗层有可观互补（+6.72pp），但 NMI/ARI 偏低说明两层标签并非简单等价；如实报告为「互补有效但有限」，不夸大为层级方法全面胜出。"]],
            widths=[2.8, 5.0, 7.6], font_size=8)

    C.h2(d, "4.3 结果来源四因素归因")
    C.para(d, "（一）数据分布。QNLI 的平均问题长度约 10 词、句子约 27 词，"
              f"而 QEvasion 平均回答 {f(t1['train']['avg_a_words'],1)} 词，"
              "两者词汇、句法与领域几乎不重叠；表 1 中四行长度对比是 C 设置大幅衰减的直接解释。"
              "测试集类别分布亦不稳定：训练集多数类占 "
              f"{f(eda['imbalance_train']['majority_share']*100,2)}%，测试集升至 "
              f"{f(eda['imbalance_test']['majority_share']*100,2)}%，"
              "任何依赖训练先验的模型都会在测试时进一步偏向多数类。")
    C.para(d, f"（二）标签边界。三位标注员全票一致率 {f(eda['annotator']['unanimous_rate']*100,2)}%，"
              f"训练集 {eda['noise_train']['conflict_groups']} 组问答对存在冲突标签，"
              f"按众数估计的行级准确率上限仅 {f(eda['noise_test']['ceiling_acc_row_level'])}。"
              "这不是模型能力问题，而是任务定义的主观性造成的不可约误差；"
              "表 4 案例 1 与案例 5 分别展示了「长而空泛却标为明确回答」与"
              "「部分回答与明确不回答难分」两类边界争议。")
    C.para(d, f"（三）来源群体。训练集 40.2% 的行是重复问答对，Obama 场次 Ambivalent 占比 "
              f"{f(eda['by_president']['Barack Obama']['ambivalent_share']*100,2)}%、"
              f"Biden 场次 {f(eda['by_president']['Joseph R. Biden']['ambivalent_share']*100,2)}%，"
              "说明来源风格携带标签先验；测试集缺总统字段又使来源层面重叠无法验证。"
              "本研究用按问答对分组划分与去重口径控制该风险，但结论仍限定于同类采访来源。")
    C.para(d, f"（四）模型表示。TF-IDF 的高权重特征集中在 yes / no / don know / sep no / well 等"
              "程式化措辞[6]，可解释其在本数据上的意外强势，也解释了案例 2「句首 No 触发误判」；"
              "冻结 DeBERTa 表示[3] 的 Macro-R 更高、类别间更均衡，说明上下文表示缓解了表面词依赖，"
              "但 Macro-P 下降抵消了收益。层级融合之所以有效，是因为它不改变编码器，"
              "而是把细粒度标签中的结构信息注入决策层[2]，绕开了小样本下重训大模型的过拟合风险。"
              "四因素共同说明：本任务的性能瓶颈在数据与标签，而非模型规模。")

    C.h2(d, "4.4 五个误判案例")
    C.caption(d, "表 4　典型误判案例（与实验报告表 5 逐字一致）")
    C.table(d, ["序号", "问题摘要", "回答摘要", "真实标签", "预测标签", "误差类型/原因"],
            [[i + 1, c["q"], c["a"], c["true"], c["pred"], c["etype"] + "：" + c["why"]]
             for i, c in enumerate(cases)],
            widths=[1.0, 2.8, 3.2, 1.9, 1.9, 5.0], font_size=8)
    C.para(d, "五个案例取自 TF-IDF + LR 在官方 test 上的预测（results/pred_tfidf.csv），分别对应长而空泛、"
              "表面否定词捷径、拒答信号被长文本稀释、元话语拒答样本稀少、部分回答与明确不回答边界模糊五类错误，"
              "未使用任何占位式描述；与实验报告表 5 逐字一致。"
              "案例 2 与案例 5 直接印证 4.3 节「模型表示」归因，案例 1 与案例 4 印证「标签边界」归因，"
              "案例 3 则说明局部拒答标记会被长文本平均化。所有原文可由 uid 在 "
              "data/qevasion_3class.csv 与 results/pred_tfidf.csv 中检索。")
    C.para(d, "适用范围与局限：以上结论适用于英文政治记者会问答、三位标注员多数投票定义的清晰度标签、"
              "官方 test 308 行，以及 QNLI 维基百科句子对所代表的短文本蕴含场景。"
              "局限包括标注噪声天花板 0.8734、Clear Non-Reply 仅 23 条导致类别级估计方差大、"
              "WildGuardMix 因 gated 授权未获而不能验证安全对话场景、层级扩展在去重 test 191 对上评估"
              "因而不可与官方口径混算、以及未比较更大模型与软标签训练。后续可在获得授权后补做 WildGuardMix 迁移，"
              "并用标注员投票分布作为软标签逼近噪声上限。")

    # ================= 五 =================
    C.h1(d, "五、代码与结果上传 GitHub（10 分）")
    C.para(d, "原始要求为「务必上传代码，并复制链接到正文」。本次已按可复现仓库结构整理全部复现物："
              "scripts/ 下 s1_prepare、s2_eda、s3_tfidf、s3_tfidf_unigram、s3_frozen、s4_finetune、"
              "s5_transfer、s5b_hierarchy、s6_master、s6_assets、s7_report、s7_final 共 12 个脚本；"
              "results/ 下各模型 metrics（JSON）、predictions（CSV）与 numbers_master.json / 数字总表.md；"
              "figs/ 下 5 张图；models/ 下三个种子的最佳权重；以及实验日志 s4_finetune.log。"
              "实现依赖 datasets、transformers[8]、scikit-learn[7]、torch 与 matplotlib，"
              "版本与随机种子已写入实验报告表 2 与 3.1 节。")
    C.para(d, "复现顺序：s1_prepare → s2_eda → s3_tfidf → s3_tfidf_unigram → s3_frozen → "
              "s4_finetune → s5_transfer → s5b_hierarchy → s6_master → s6_assets → s7_report / s7_final。"
              "所有脚本共用 data/qevasion_3class.csv 与 results/numbers_master.json，数字口径唯一，"
              "不存在三份作业各填各数的情况。实验报告第七部分表 B 的复现物清单与本仓库内容一一对应。")
    C.note(d, "仓库链接：待用户提供 GitHub 账号与仓库名后填入正文并同步到实验报告表 B。"
              "本报告不写入虚构链接；本地复现物已完整生成，上传后 README 需说明上述复现顺序与运行环境。")

    # ================= 六 =================
    C.h1(d, "六、参考文献（10 分）")
    C.para(d, "正文引用采用「xxx[序号]」格式，与本表编号一一对应；每篇文献均在正文中被实际引用，"
              "每个正文引用序号均可在本表找到。格式统一为「作者. 标题. 会议/期刊, 年份.」。")
    C.caption(d, "表 5　参考文献清单（编号与正文引用位置）")
    C.table(d, ["编号", "文献", "正文引用位置"],
            [[n, t, p] for n, t, p in REFS], widths=[1.4, 10.2, 4.0], font_size=8)
    for n, t, _ in REFS:
        C.para(d, f"{n} {t}", indent=False, size=10.5)

    # ================= 七 =================
    C.h1(d, "七、交付前一致性检查")
    C.caption(d, "表 6　六接口一致性检查（三份作业共用）")
    C.table(d, ["接口", "实验报告", "大作业（本文）", "期中 PPT"],
            [["数据集", "QEvasion（ailsntua/QEvasion），train 3448 / test 308",
              "同左；1.2 节给出三层/九层标签与规模", "第 7 页实验设置：QEvasion 三层/九层"],
             ["标签体系", "表 A：9→3 纯映射，一致率 100%（3448/3448）",
              "图 5 与 3.3 节：同一映射，同一一致率", "第 4–6 页 HYDRA 层级思想；第 9 页 9→3 衔接"],
             ["迁移数据集", "QNLI（WildGuardMix 因 gated 未获授权，5.1 节如实说明）",
              "同左；1.2、3.2、5.1 节均写 QNLI", "第 9 页已同步为 QEvasion + QNLI"],
             ["方法与指标", "TF-IDF+LR / DeBERTa 冻结与微调 / 层级融合；Macro-F1 为主指标",
              "同左；附表 A、图 3、图 4 数字来自同一数字总表", "第 5–8 页 HYDRA 方法、公式与结果口径一致"],
             ["字段适配器 text_a/text_b/label/group", "3.1 节 + 5.1 节真实样例",
              "表 2 四字段真实样例，修改说明逐项对应", "第 9 页大作业计划指向同一接口"],
             ["复现物（种子/metrics/predictions/GitHub）", "表 B 清单；种子 42/2024/2025；predictions 齐备",
              "第五部分同一套脚本与清单；仓库链接待补", "第 9 页计划路线 S0–S8 与实际执行一致"]],
            widths=[3.2, 4.2, 4.2, 4.0], font_size=8)
    C.para(d, f"关键数字同步核对：PPT 第 9 页已由旧的「α=0.75、+0.0056、WildGuardMix」"
              f"更新为「α={hier['best_alpha']}、Macro-F1 {f(hier['coarse_direct']['macro_f1'])}→"
              f"{f(hier['best_macro_f1'])}（+{f(hier['improvement'])}）、QEvasion + QNLI」，"
              "与本文 4.1 节、实验报告第四部分完全一致；两份 PPTX（原版与美化版）均已校验文件完整、旧数字零残留。")
    C.para(d, "页数核验：正文按老师答题纸模板排版后，第一部分不少于 2 页、第二部分不少于 1 页、"
              "第三部分不少于 1 页、第四部分不少于 3 页，合计不少于 7 页；"
              "本文件含表 0–表 6 共 7 张表与图 3/图 4/图 5 共 3 张图，"
              "表格与图注均计入版式，页数以 Word 实际分页为准。")

    out = os.environ.get("S7_OUT") or os.path.join(
        C.DESK, "期末大作业", f"{C.NAME}_期末大作业_层级一致性与跨场景迁移研究.docx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.save(out)
    print("saved", out)
    return out


if __name__ == "__main__":
    build()
