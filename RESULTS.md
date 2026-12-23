# RESULTS：冻结结果与修订口径

> 本文件所有数字均来自 `results/` 的冻结 JSON/CSV 或 `artifacts/hierarchy_recheck.json`。`results/` 为原实验冻结存档，其中旧版 `hierarchy.json` 的 α=0.30、0.4942 来自在测试集上扫描融合权重，**不用于结论**；层级扩展一律以 `artifacts/hierarchy_recheck.json` 为准。

## 1. 数据审计

| 项目 | 训练集 | 测试集 |
|---|---:|---:|
| 官方行数 | 3448 | 308 |
| 标签分布（三类） | Ambivalent 2040 / Clear Reply 1052 / Clear Non-Reply 356 | Ambivalent 206 / Clear Reply 79 / Clear Non-Reply 23 |
| 唯一问答对 | 2062 | 191 |
| 重复行占比 | 40.20% | 37.99% |
| 重复问答对冲突组 | 431 | 37 |
| 行级标签准确率上限 | 0.8619 | 0.8734 |

标签映射经数据交叉表核验，3448/3448 行（100%）为纯映射：Explicit→Clear Reply（1052 行）；Implicit、Dodging、General、Deflection、Partial/half-answer→Ambivalent（488+706+386+381+79=2040 行）；Declining to answer、Claims ignorance、Clarification→Clear Non-Reply（145+119+92=356 行）。跨 split 相同问答对为 0；训练行与测试行存在重复，因此另设去重口径（2062 / 191）做训练内分组交叉验证与层级扩展。

## 2. 主任务（官方 test=308，按行评估）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---:|---:|---:|---:|
| 多数类基线（恒 Ambivalent） | 0.6688 | 0.2229 | 0.3333 | 0.2672 |
| TF-IDF + LR（uni+bigram） | 0.5779 | 0.4666 | 0.4330 | **0.4422** |
| DeBERTa-v3-base 冻结表示 + LR | 0.4221 | 0.3849 | 0.4455 | 0.3852 |
| DeBERTa-v3-base 微调（3 seeds） | 0.5606 ± 0.1371 | 0.4096 ± 0.0371 | 0.3966 ± 0.0151 | 0.3602 ± 0.0210 |

- 微调均值±标准差为 3 个种子；去重后按问答对分组划分 1752/310；测试仍为官方 308 行。
- TF-IDF/冻结表示在同一种子配置下重复结果完全一致（确定性 L-BFGS），标准差不作为模型稳定性证据。
- 单字模型 Macro-F1 0.4120 → 加 bigram 0.4422（+0.0302）。

TF-IDF 分类型（seed 42）：Clear Reply P .3069 / R .3924 / F1 .3444；Ambivalent P .7358 / R .6893 / F1 .7118；Clear Non-Reply P .3571 / R .2174 / F1 .2703。混淆矩阵（行真、列预测，标签顺序 CR/Amb/CNR）`[[31,43,5],[60,142,4],[10,8,5]]`，准确 178/308。

## 3. 跨场景迁移（QNLI，官方 test 行）

| 设置 | n_test | Accuracy | 三类 Macro-F1 | 二分类 Macro-F1 |
|---|---:|---:|---:|---:|
| A 源域基线（QEvasion 零样本） | 191 | 0.4293 | 0.4270 | 0.6022 |
| B 迁移数据基线（目标域全监督 3000 条） | 2000 | 0.8085 | 0.5390 | 0.8085 |
| C 直接迁移（零样本） | 2000 | 0.2635 | 0.2422 | 0.3633 |
| D 适配后训练（300 条目标样本，3 种子） | 2000 | 0.6987 ± 0.0133 | 0.4638 ± 0.0086 | 0.6958 ± 0.0129 |

四行测试集大小与监督量不同，不能作同条件排名。D 相对 C 有大幅恢复，但三类与二分类 Macro-F1 仍低于 B（B 的 0.5390 是在目标域仅两类标签的测试集上按三类宏平均；二分类口径 0.8085）。A 的 0.4270 与去重口径粗层直接基线一致，互为交叉验证。适配层为冻结 DeBERTa 表示的线性探针，不更新预训练权重。

## 4. 层级扩展修订结论（去重，OOF 选参，测试只评一次）

- 九类 5 折问答对分组 OOF：Accuracy 0.3036，Macro-F1 0.2701（原冻结 JSON 为 0.2536，重跑有随机性，二者均说明九类直接分类困难）。
- 去重测试（n=191）：粗层直接 Macro-F1 **0.4270**；纯自下而上概率聚合 **0.4917**；用训练 OOF 选定 α=0.85 的融合 **0.4325**，较直接粗层仅 **+0.0055**。
- 配对 bootstrap（2000 次，seed 2026）：Δ 均值 +0.0056，95% CI **[-0.0386, +0.0421]**，含 0 → 无稳定证据称融合优于粗层直接预测。
- 旧稿 α=0.30、Macro-F1 0.4942 是测试集扫描的乐观结果；仅作方法学教训，不进入结论。测试集 oracle-best 0.4987 同样仅诊断。
- 标签层级结构（真值）：NMI 0.6961、ARI 0.5801，细→粗映射纯度 100%；预测级 NMI 0.0749、ARI 0.0389 仅描述预测九类分布与粗类真值的对应，不是标签层级一致性证明。

## 5. 图表清单

- `figures/fig1_label_dist.png`：三类标签分布。
- `figures/fig2_length_dist.png`：问答长度分布。
- `figures/fig3_confusion.png`：TF-IDF 官方 308 混淆矩阵。
- `figures/fig4_alpha_curve.png`：旧版曲线（含测试集扫描，**已废弃**）；终稿仅用 `assets_fixed/fig4_alpha_curve_fixed.png` 或 `artifacts/fig4_alpha_curve_fixed.png`（二者同一修订图）。
- `figures/fig5_hierarchy_map.png`：九类→三类映射。
