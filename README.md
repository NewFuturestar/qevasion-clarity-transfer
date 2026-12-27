# QEvasion 对话问答回避检测：复现材料

本仓库是自然语言处理期末大作业的**离线审计与复现包**，对应报告《对话问答回避检测中的层级一致性与跨场景迁移研究》。  
所有性能数字均取自 `results/` 下的冻结原始 JSON；2026-12-23 新增的层级复核结果单独放在 `artifacts/`，未覆盖原始实验。

公开仓库：<https://github.com/NewFuturestar/qevasion-clarity-transfer>

## 1. 环境与数据

- Python 3.12（开发环境为 Windows 11 + CUDA GPU；CPU 也可运行数据分析与复核）。
- 依赖见 `requirements.txt`。
- 原始数据为公开数据集 [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion)；迁移实验使用 [QNLI](https://huggingface.co/datasets/glue)（GLUE 配置 `qnli`）。
- 为控制仓库体积并避免再分发限制，本仓库只保留派生统计、预测与结果文件。重新训练需自行下载数据并准备本地路径。

## 2. 目录

```
repro/
├── README.md / RESULTS.md / requirements.txt
├── scripts/                 # 冻结的原始实验脚本（存档；含本机绝对路径，不是一键运行入口）
├── results/                 # 冻结的原始 JSON、预测 CSV、日志与数字总表
├── figures/                 # 原始五张图（图 4 的修订版见 assets_fixed/）
├── data_audit/              # 高层交叉表、泄漏审计、数据统计 JSON
├── artifacts/               # 2026-12-23 独立复核：OOF/测试预测与校正后指标
└── assets_fixed/            # 修订后的 α 曲线图
```

## 3. 已执行的复核

新增的层级分析复核使用去重后的官方训练/测试问答对（训练 2062、测试 191）：在训练集内做问答对分组 5 折交叉验证得到九类 OOF 概率，在此 OOF 上扫描融合权重 α，之后仅在官方去重测试集评估一次。

```bash
python -m pip install -r requirements.txt
# 需要另行准备数据与嵌入目录；参数示例：
python verify_artifacts.py
```

当前包内已附本次实际运行生成的 `artifacts/hierarchy_recheck.json`、`hierarchy_oof.csv` 与 `hierarchy_test_predictions.csv`。轻量复核脚本只读取随包 CSV，即可独立重算九类 OOF Macro-F1、直接/融合预测的 Macro-F1、混淆矩阵与配对 bootstrap；无需重新训练。`verify_artifacts.py` 的随机流与训练时保存的 JSON 可能有 ±0.002 量级的蒙特卡洛差异，两者均显示 95% CI 含 0。

## 4. 核心结果（与终稿一致）

主任务使用官方划分 train 3448 / test 308，测试集三类为 Ambivalent 206、Clear Reply 79、Clear Non-Reply 23。

| 模型 | Accuracy | Macro-F1 | 说明 |
|---|---:|---:|---|
| 多数类基线 | 0.6688 | 0.2672 | 恒预测 Ambivalent，仅作对照 |
| TF-IDF + LR | 0.5779 | **0.4422** | 主任务最佳 Macro-F1 |
| DeBERTa-v3 冻结表示 + 线性探针 | 0.4221 | 0.3852 | 三个随机种子结果相同 |
| DeBERTa-v3 微调 | 0.5606 ± 0.1371 | 0.3602 ± 0.0210 | 3 个种子；训练集去重后 1752/310 划分 |

跨场景迁移（QNLI）：A 源域基线 Macro-F1 0.4270（n=191）；B 目标域全监督 3000 条 0.5390（binary 0.8085）；C 零样本 0.2422（binary 0.3633）；D 300 条目标样本适配 0.4638（binary 0.6958，标准差 0.0086；Accuracy 0.6987 ± 0.0133）。四行测试集大小与监督量不同，不能直接当作同条件排名。

**层级扩展的修正结论**：按训练 OOF 选出的 α=0.85，在去重测试集上 Macro-F1 为 0.4325（粗层直接 0.4270、纯自下而上 0.4917），增益 +0.0055，配对 bootstrap 95% CI [-0.0386, +0.0421] 含 0，**没有稳定证据表明融合优于直接粗层**。原稿由测试集扫描得到的 α=0.30、0.4942 属于乐观偏差，仅作为方法学教训，不进入结论。

## 5. 可复现范围与限制（如实声明）

- 原始 `scripts/` 与 `results/` 完整保留了本次实验的代码与产出，用于逐项溯源；脚本中路径、数据和预训练权重未随包分发，未验证跨机器一键重跑。
- 已独立重算并核对的是：标签映射、数据统计、口径汇总与层级融合复核；原始主模型运行记录以冻结日志和 JSON 为准。
- 本仓库已公开托管于 GitHub，可直接通过页面浏览源码、冻结结果与复核材料；若需重新运行，请按上文的离线复核说明准备环境。
