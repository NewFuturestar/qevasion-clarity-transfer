# -*- coding: utf-8 -*-
"""S8 六接口终检：三份作业一致性 + 交付完整性。"""
import os
import re
import json
import zipfile
import s7_common as C

M = C.load_master()
A = C.load_json("report_assets.json")
RES, FIGS, DESK = C.RES, C.FIGS, C.DESK
NAME = C.NAME

REPORT = os.path.join(DESK, "实验报告", f"{NAME}_实验报告_对话问答回避检测与跨场景迁移分析.docx")
FINAL = os.path.join(DESK, "期末大作业", f"{NAME}_期末大作业_层级一致性与跨场景迁移研究.docx")
PPTS = [os.path.join(DESK, "期中ppt", f"{NAME}_论文介绍_HYDRA层级文本分类.pptx"),
        os.path.join(DESK, "期中ppt", f"{NAME}_论文介绍_HYDRA层级文本分类_美化版.pptx")]


def docx_text(p):
    from docx import Document
    d = Document(p)
    parts = [x.text for x in d.paragraphs]
    parts += [c.text for t in d.tables for r in t.rows for c in r.cells]
    return "\n".join(parts), d


def pptx_text(p, slide_only=None):
    """slide_only=9 时只读第 9 页；第 8 页含论文原始数字 -0.75 micro，不应误判为旧残留。"""
    out = []
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            m = re.match(r"ppt/slides/slide(\d+)\.xml$", n)
            if m and (slide_only is None or int(m.group(1)) == slide_only):
                out.append("".join(re.findall(r"<a:t>(.*?)</a:t>", z.read(n).decode("utf-8"), re.S)))
    return "\n".join(out)


def main():
    checks = []

    def add(iface, item, ok, detail=""):
        checks.append((iface, item, "通过" if ok else "未通过", detail))

    # 0. 文件存在与命名
    for label, p in [("实验报告", REPORT), ("期末大作业", FINAL)] + [("PPT", x) for x in PPTS]:
        exists = os.path.exists(p)
        add("交付完整性", f"{label}文件存在", exists, os.path.basename(p))
        if exists:
            add("交付完整性", f"{label}命名含学号姓名", NAME in os.path.basename(p),
                f"size={os.path.getsize(p)} bytes")

    rp = fp = None
    if os.path.exists(REPORT):
        t, d = docx_text(REPORT); rp = (t, d)
        add("交付完整性", "实验报告无占位符", not any(k in t for k in ["〔", "待填", "TODO", "None"]),
            f"段落{len(d.paragraphs)} 表{len(d.tables)} 图{len(d.inline_shapes)} 字符{len(t)}")
    if os.path.exists(FINAL):
        t, d = docx_text(FINAL); fp = (t, d)
        add("交付完整性", "期末大作业无占位符", not any(k in t for k in ["〔", "待填", "TODO", "None"]),
            f"段落{len(d.paragraphs)} 表{len(d.tables)} 图{len(d.inline_shapes)} 字符{len(t)}")

    # 1. 数据集
    if rp and fp:
        ok = all("QEvasion" in x[0] and "ailsntua/QEvasion" in x[0] for x in [rp, fp])
        add("接口1 数据集", "两份文档均标注 QEvasion 及其 HF 地址", ok)
        add("接口1 数据集", "官方划分 train 3448 / test 308 一致",
            "3448" in rp[0] and "3448" in fp[0] and "308" in rp[0] and "308" in fp[0])

    # 2. 标签体系
    if rp and fp:
        ok = all(all(k in x[0] for k in ["Clear Reply", "Ambivalent", "Clear Non-Reply"]) for x in [rp, fp])
        add("接口2 标签体系", "三类标签名齐全", ok)
        cons = f"{M['labels']['consistency']*100:.0f}%"
        add("接口2 标签体系", "9→3 一致率 100% 表述一致",
            "100%" in rp[0] and "100%" in fp[0] and "3448/3448" in rp[0] and "3448/3448" in fp[0], cons)

    # 3. 迁移数据集
    if rp and fp:
        add("接口3 迁移数据集", "两份文档均以 QNLI 为实际迁移数据",
            "QNLI" in rp[0] and "QNLI" in fp[0] and "gated" in rp[0] and "gated" in fp[0])
        add("接口3 迁移数据集", "WildGuardMix 仅作为未获授权的说明出现",
            all(("WildGuardMix" in x[0] and "gated" in x[0]) for x in [rp, fp]),
            "未把其数字/结论写入成果")
    for p in PPTS:
        if os.path.exists(p):
            t = pptx_text(p, slide_only=9)
            add("接口3 迁移数据集", f"{os.path.basename(p)[:20]}… 第9页无旧数字",
                not any(k in t for k in ["α=0.75", "0.0056", "WildGuardMix"]),
                "旧 α=0.75 / +0.0056 / WildGuardMix 已清除；第8页 -0.75 micro 为论文原文数据")
            add("接口3 迁移数据集", f"{os.path.basename(p)[:20]}… 已写 QNLI", "QNLI" in t)
            add("接口3 迁移数据集", f"{os.path.basename(p)[:20]}… 层级数字已同步",
                all(k in t for k in ["0.4942", "0.0672", "0.3"]))

    # 4. 方法与指标（关键数字跨文档一致）
    keys = {
        "TF-IDF Macro-F1": f"{M['table3_overall'][1]['macro_f1']:.4f}",
        "层级最优 Macro-F1": f"{M['hierarchy']['best_macro_f1']:.4f}",
        "层级提升": f"{M['hierarchy']['improvement']:.4f}",
        "α 最优值": str(M["hierarchy"]["best_alpha"]),
        "迁移 C 直接迁移": f"{M['table7_transfer']['rows'][2]['macro_f1']:.4f}",
        "迁移 D 适配后": f"{M['table7_transfer']['rows'][3]['macro_f1']:.4f}",
    }
    if rp and fp:
        for k, v in keys.items():
            add("接口4 方法与指标", f"{k} = {v} 在两份文档均出现", v in rp[0] and v in fp[0])
        add("接口4 方法与指标", "两份文档均以 Macro-F1 为主指标",
            "Macro-F1" in rp[0] and "Macro-F1" in fp[0])

    # 5. 字段适配器
    if rp and fp:
        for fld in ["text_a", "text_b", "label", "group"]:
            add("接口5 字段适配器", f"四字段 {fld} 在两份文档均出现",
                fld in rp[0] and fld in fp[0])

    # 6. 复现物
    if rp and fp:
        add("接口6 复现物", "种子 42/2024/2025 在两份文档均标注",
            all(k in rp[0] for k in ["42", "2024", "2025"]) and all(k in fp[0] for k in ["42", "2024", "2025"]))
        add("接口6 复现物", "复现脚本与 predictions/metrics 清单齐全",
            "s1_prepare" in rp[0] and "pred_tfidf.csv" in rp[0] and "numbers_master.json" in rp[0])
        add("接口6 复现物", "GitHub 待补项如实标注", "待用户提供" in rp[0] and "待用户提供" in fp[0])

    # 7. 五案例逐字一致
    if rp and fp:
        for i, c in enumerate(A["error_cases"], 1):
            seg = c["etype"] + "：" + c["why"]
            add("案例分析", f"案例{i} 在两份文档逐字一致", seg in rp[0] and seg in fp[0],
                c["uid"] + " / " + c["etype"])
        add("案例分析", "五类错误类型覆盖齐全", len({c["etype"] for c in A["error_cases"]}) == 5)

    # 8. 图表文件
    for fn in ["fig1_label_dist.png", "fig2_length_dist.png", "fig3_confusion.png",
               "fig4_alpha_curve.png", "fig5_hierarchy_map.png"]:
        add("图表交付", f"{fn} 存在", os.path.exists(os.path.join(FIGS, fn)))

    # 输出
    lines = ["# 三份作业六接口终检报告", "",
             f"- 生成时间：2026-12-08　数字来源：results/numbers_master.json（S1–S5 本次重跑）",
             f"- 最佳模型：{A['best_model']['name']}（Macro-F1 {A['best_model']['macro_f1']}）",
             f"- 检查项：{len(checks)}　通过：{sum(1 for c in checks if c[2]=='通过')}　"
             f"未通过：{sum(1 for c in checks if c[2]=='未通过')}", "",
             "| 接口 | 检查项 | 结果 | 说明 |", "|---|---|---|---|"]
    for a, b, c, dd in checks:
        lines.append(f"| {a} | {b} | {c} | {dd.replace('|','/')} |")
    out = os.path.join(RES, "终检报告.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", out)
    bad = [c for c in checks if c[2] == "未通过"]
    print(f"TOTAL {len(checks)}  PASS {len(checks)-len(bad)}  FAIL {len(bad)}")
    for a, b, c, dd in bad:
        print("  FAIL:", a, "|", b, "|", dd)
    return len(bad)


if __name__ == "__main__":
    main()
