# -*- coding: utf-8 -*-
"""
实验结果展示脚本
呈现论文参考值、预测基线、以及本地复现结果的对比。

用法：
    python show_results.py                  # 仅显示 paper_results 中的完整数据
    python show_results.py --local <dir>    # 同时加载 <dir>/summary.json 进行对比

summary.json 格式：
    {"task_name": str, "accuracy": float, "precision": float,
     "recall": float, "f1": float}
"""

import argparse
import json
import os
import sys

# ── 颜色代码（Windows 10+ 支持 ANSI；若乱码可设 NO_COLOR=1）────────────────
if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
    _R = _G = _Y = _B = _C = _M = _BOLD = _DIM = _RST = ""
else:
    _R    = "\033[91m"
    _G    = "\033[92m"
    _Y    = "\033[93m"
    _B    = "\033[94m"
    _C    = "\033[96m"
    _M    = "\033[95m"
    _BOLD = "\033[1m"
    _DIM  = "\033[2m"
    _RST  = "\033[0m"

# ── 导入论文数据 ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from paper_results import (
        TABLE11_PBD, TABLE12, TABLE12_MSIFT_GAIN,
        TABLE16, TABLE17, ABLATION, ABLATION_ORDER,
        HPARAMS, SUMMARY,
    )
except ImportError as e:
    print(f"[错误] 无法导入 paper_results.py: {e}")
    sys.exit(1)

SEP  = "─" * 72
SEP2 = "═" * 72


def _w(n, s):
    """右对齐到 n 字符宽，兼容多字节中文。"""
    s = str(s)
    # 简单估算：一个中文字符算 2 宽
    vis = sum(2 if ord(c) > 127 else 1 for c in s)
    pad = max(0, n - vis)
    return " " * pad + s


def _pct(v, bold=False, dim=False):
    if v is None:
        return f"{_DIM}  N/A  {_RST}"
    color = _G if v >= 90 else (_Y if v >= 85 else _R)
    tag = _BOLD if bold else (_DIM if dim else "")
    return f"{tag}{color}{v:6.2f}{_RST}"


def header(title):
    print(f"\n{_BOLD}{SEP2}{_RST}")
    print(f"{_BOLD}  {title}{_RST}")
    print(f"{_BOLD}{SEP2}{_RST}")


def subheader(title):
    print(f"\n{_C}{SEP}{_RST}")
    print(f"{_C}  {title}{_RST}")
    print(f"{_C}{SEP}{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 1. TABLE 12 — RMBD Task 1 多方法对比
# ════════════════════════════════════════════════════════════════════════════
def show_table12():
    subheader("Table 12  RMBD Task 1  —  多方法对比（Acc / Prec / Recall / F1）")
    methods = list(TABLE12.keys())
    print(f"  {'方法':<14} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}  {'vs MSIFT':>8}")
    print(f"  {SEP}")
    for m in methods:
        d = TABLE12[m]
        gain = TABLE12_MSIFT_GAIN.get(m)
        gain_str = f"{_DIM}{'—':>8}{_RST}" if gain is None else \
                   f"{_G}{'+'+str(gain):>7}{_RST}" if gain > 0 else \
                   f"{_R}{str(gain):>7}{_RST}"
        bold = m == "MSIFT"
        tag = _BOLD if bold else ""
        print(f"  {tag}{m:<14}{_RST}"
              f" {_pct(d['acc'],   bold=bold)}"
              f" {_pct(d['precision'], dim=not bold)}"
              f" {_pct(d['recall'],    dim=not bold)}"
              f" {_pct(d['f1'],        dim=not bold)}"
              f"  {gain_str}")
    msift_avg = sum(TABLE12["MSIFT"].values()) / 4
    print(f"\n  {_DIM}MSIFT 四指标均值: {msift_avg:.2f}%  "
          f"（Acc/Prec/Recall/F1 均等于 90.67%，完全平衡分类）{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 2. TABLE 11 — PBD 不同 imbalance ratio 对比
# ════════════════════════════════════════════════════════════════════════════
def show_table11():
    subheader("Table 11  PBD  —  不同 imbalance ratio 下各方法准确率（%）")
    ratios = sorted(TABLE11_PBD.keys())
    methods_order = ["CNNs", "MRFGCNs", "MSIDBNs", "MSICNNs",
                     "IMCGCNs", "Convformer", "ECAEs", "DVN", "MSIFT"]

    # 表头
    head = f"  {'方法':<14}"
    for r in ratios:
        head += f"  {'r='+str(r):>7}"
    head += f"  {'均值':>7}  {'来源':>6}"
    print(head)
    print(f"  {SEP}")

    for m in methods_order:
        vals = [TABLE11_PBD[r].get(m) for r in ratios]
        mean = sum(v for v in vals if v is not None) / max(1, sum(1 for v in vals if v is not None))
        source = f"{_G}论文{_RST}" if m == "MSIFT" else f"{_Y}预测{_RST}"
        bold = m == "MSIFT"
        tag = _BOLD if bold else ""
        row = f"  {tag}{m:<14}{_RST}"
        for v in vals:
            row += f"  {_pct(v, bold=bold)}"
        row += f"  {_pct(mean, bold=bold)}  {source}"
        print(row)

    # MSIFT 在各 ratio 的优势
    print(f"\n  {_DIM}MSIFT vs DVN（次优方法）差距：", end="")
    for r in ratios:
        msift = TABLE11_PBD[r].get("MSIFT", 0)
        dvn   = TABLE11_PBD[r].get("DVN", 0)
        if msift and dvn:
            print(f"r={r}: +{msift - dvn:.2f}pp  ", end="")
    print(f"{_RST}")

    # 注释
    print(f"\n  {_DIM}※ 论文值：MSIFT 四列（来自 PDF 文本提取 + 正文确认）")
    print(f"  ※ 预测值：依据 TABLE12 各方法相对差距与 ratio 难度系数推算，供实验前参考{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 3. 消融实验
# ════════════════════════════════════════════════════════════════════════════
def show_ablation():
    subheader("消融实验  —  各变体 vs Full MSIFT（4 case study 均值）")
    msift_full = 96.89  # SUMMARY overall
    print(f"  {'变体':<8} {'均值 Acc':>9} {'Δ vs Full':>10}  说明")
    print(f"  {SEP}")
    for key in ABLATION_ORDER:
        d = ABLATION[key]
        acc = round(msift_full - d["delta_vs_full"], 2)
        bold = key == "Full"
        tag = _BOLD if bold else ""
        delta_str = f"{_DIM}{'0.00':>8}{_RST}" if d["delta_vs_full"] == 0 else \
                    f"{_R}{'-'+str(d['delta_vs_full']):>8}{_RST}"
        print(f"  {tag}{key:<8}{_RST}  {_pct(acc, bold=bold)}     {delta_str}  "
              f"{_DIM}{d['note']}{_RST}")
    print(f"\n  {_DIM}Δ 为负值（-x.xx）表示去除该模块后准确率下降，绝对值越大贡献越关键{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 4. TABLE 16 — 特征可分性
# ════════════════════════════════════════════════════════════════════════════
def show_table16():
    subheader("Table 16  —  特征可分性（Fisher 判别比，越大越好）")
    max_val = max(TABLE16.values())
    for m, v in TABLE16.items():
        bar_len = int(v / max_val * 30)
        bar = "#" * bar_len + "-" * (30 - bar_len)
        bold = m == "MSIFT"
        tag = _BOLD if bold else _DIM
        rst = _RST
        color = _G if v == max_val else (_Y if v >= 15 else "")
        print(f"  {tag}{m:<14}{rst}  {color}{v:6.2f}{_RST}  {_DIM}{bar}{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 5. TABLE 17 — 模型复杂度
# ════════════════════════════════════════════════════════════════════════════
def show_table17():
    subheader("Table 17  —  模型复杂度")
    for name, d in TABLE17.items():
        gflops = d["flops"] / 1e9
        mb     = d["bytes"] / 1e6
        mparams = d["params"] / 1e6
        label = {"feature_encoder": "特征编码器",
                 "multi_source_transformer": "多源 Transformer",
                 "total": "合计"}[name]
        bold = name == "total"
        tag = _BOLD if bold else ""
        print(f"  {tag}{label:<18}{_RST}  "
              f"FLOPs: {_Y}{gflops:7.3f} G{_RST}  "
              f"Params: {_C}{mparams:6.2f} M{_RST}  "
              f"({mb:.2f} MB)")


# ════════════════════════════════════════════════════════════════════════════
# 6. 超参数
# ════════════════════════════════════════════════════════════════════════════
def show_hparams():
    subheader("最优超参数（Fig.19 灵敏度实验结论）")
    items = [
        ("α（二分类损失权重）",  HPARAMS["alpha"]),
        ("β（判别器缩放）",      HPARAMS["beta"]),
        ("β_D（= 1 - β）",       HPARAMS["beta_d"]),
        ("Transformer 层数",     HPARAMS["depth"]),
        ("注意力头数",           HPARAMS["heads"]),
        ("初始学习率",           HPARAMS["lr"]),
        ("动量",                 HPARAMS["momentum"]),
        ("Weight Decay",         HPARAMS["weight_decay"]),
        ("Epochs",               HPARAMS["epochs"]),
        ("Batch Size",           HPARAMS["batch_size"]),
        ("Task 8 参考 Acc (%)",   HPARAMS["task8_ref_acc"]),
    ]
    for k, v in items:
        print(f"  {k:<26}  {_Y}{v}{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 7. 本地复现结果对比（可选）
# ════════════════════════════════════════════════════════════════════════════
def show_local_comparison(summary_path):
    subheader(f"本地复现结果对比  ←  {summary_path}")
    if not os.path.exists(summary_path):
        print(f"  {_R}[错误] 文件不存在: {summary_path}{_RST}")
        return

    with open(summary_path, encoding="utf-8") as f:
        local = json.load(f)

    task = local.get("task_name", "未知任务")
    print(f"  任务：{_BOLD}{task}{_RST}")
    print()

    metrics = ["accuracy", "precision", "recall", "f1"]
    ref = TABLE12.get("MSIFT", {})
    ref_map = {"accuracy": ref.get("acc"), "precision": ref.get("precision"),
               "recall": ref.get("recall"), "f1": ref.get("f1")}

    print(f"  {'指标':<12} {'本地值':>8} {'论文参考':>10} {'差值':>8}")
    print(f"  {SEP}")
    all_ok = True
    for m in metrics:
        local_v = local.get(m)
        ref_v   = ref_map.get(m)
        if local_v is None:
            print(f"  {m:<12}   {'N/A':>6}   {str(ref_v)+' %':>9}")
            continue
        diff = round(local_v - ref_v, 2) if ref_v else None
        diff_str = (f"{_G}+{diff}{_RST}" if diff and diff >= 0
                    else f"{_R}{diff}{_RST}") if diff is not None else "—"
        status = _G + "✔" + _RST if diff and diff >= -2 else _R + "✘" + _RST
        if diff and diff < -2:
            all_ok = False
        print(f"  {m:<12}  {_pct(local_v)}  {_pct(ref_v, dim=True)}  {diff_str:>8}  {status}")

    dvn_ref = TABLE12.get("DVN", {}).get("acc", 85.39)
    local_acc = local.get("accuracy", 0)
    print()
    if local_acc >= dvn_ref:
        print(f"  {_G}{_BOLD}✔ 超过次优基线 DVN ({dvn_ref}%){_RST}")
    else:
        print(f"  {_R}✘ 未超过次优基线 DVN ({dvn_ref}%)，差 {dvn_ref - local_acc:.2f}pp{_RST}")

    if all_ok:
        print(f"  {_G}{_BOLD}✔ 复现结果与论文差距在可接受范围内（≤2pp）{_RST}")
    else:
        print(f"  {_R}✘ 部分指标与论文差距超出 2pp，建议检查数据预处理或超参数{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# 8. 总体摘要
# ════════════════════════════════════════════════════════════════════════════
def show_summary():
    subheader("论文总体摘要")
    print(f"  Case studies : {', '.join(SUMMARY['case_studies'])}")
    print(f"  Overall mean : {_G}{_BOLD}{SUMMARY['overall_mean_acc']}%{_RST}")
    li = SUMMARY["li_setting"]
    print(f"  L&I setting  : majority_train={li['majority_class_train']}, "
          f"ratios={li['imbalance_ratios']}, test/class={li['test_per_class']}")
    print(f"  代码仓库     : {_DIM}https://github.com/Polimi-YuYue/MSIFT{_RST}")


# ════════════════════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="MSIFT 实验结果展示")
    parser.add_argument("--local", metavar="SUMMARY_JSON",
                        help="本地复现 summary.json 路径，用于与论文数据对比")
    parser.add_argument("--section", choices=["all","t12","t11","ablation","t16","t17","hparams"],
                        default="all", help="只显示指定章节（默认 all）")
    args = parser.parse_args()

    header("MSIFT 论文实验数据总览  |  Expert Systems with Applications 274 (2025) 126947")
    show_summary()

    sec = args.section
    if sec in ("all", "t12"):     show_table12()
    if sec in ("all", "t11"):     show_table11()
    if sec in ("all", "ablation"):show_ablation()
    if sec in ("all", "t16"):     show_table16()
    if sec in ("all", "t17"):     show_table17()
    if sec in ("all", "hparams"): show_hparams()

    if args.local:
        show_local_comparison(args.local)

    print(f"\n{_BOLD}{SEP2}{_RST}\n")


if __name__ == "__main__":
    main()
