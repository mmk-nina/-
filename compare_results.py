# -*- coding: utf-8 -*-
"""
将本地训练结果与论文参考值对比。

用法：
    # 对比单次实验的 summary.json
    python compare_results.py --summary runs/full/summary.json --task RMBD

    # 对比消融实验（需先运行 ablation.py）
    python compare_results.py --ablation runs/ablation

    # 只打印论文数字，不加载本地结果
    python compare_results.py --paper-only
"""

import argparse
import json
import os
import sys

from paper_results import (
    TABLE12, TABLE12_MSIFT_GAIN,
    TABLE16,
    TABLE17,
    ABLATION, ABLATION_ORDER,
    HPARAMS, SUMMARY,
)

# ANSI 颜色（Windows 10 1511+ 支持，若乱码可设 NO_COLOR=1）
_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR", "") == ""


def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def green(t):  return _c(t, "32")
def red(t):    return _c(t, "31")
def yellow(t): return _c(t, "33")
def bold(t):   return _c(t, "1")


def _gap(repro, paper, higher_is_better=True):
    """返回 (差值字符串, 颜色函数)。正差值 = 复现超过论文。"""
    if repro is None:
        return "N/A", yellow
    diff = repro - paper
    sign = "+" if diff >= 0 else ""
    color = green if (diff >= 0) == higher_is_better else red
    return f"{sign}{diff:.2f}", color


# ---------------------------------------------------------------------------
# 子功能：打印论文数字
# ---------------------------------------------------------------------------
def show_paper():
    print(bold("\n========== 论文参考数据 =========="))

    print(bold("\n[Table 12] RMBD Task 1 多方法对比 (%)"))
    header = f"{'方法':<14} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    print(header)
    print("-" * len(header))
    for name in TABLE12:
        m = TABLE12[name]
        tag = " ← MSIFT" if name == "MSIFT" else ""
        print(f"{name:<14} {m['acc']:>7.2f} {m['precision']:>7.2f} "
              f"{m['recall']:>7.2f} {m['f1']:>7.2f}{tag}")

    print(bold("\n[Table 12] MSIFT 相对各基线提升 (acc 百分点)"))
    for k, v in TABLE12_MSIFT_GAIN.items():
        print(f"  vs {k:<12} +{v:.2f}")

    print(bold("\n[Table 16] 特征可分性得分（越大越好）"))
    for name, score in TABLE16.items():
        tag = " ← MSIFT" if name == "MSIFT" else ""
        print(f"  {name:<14} {score:>6.2f}{tag}")

    print(bold("\n[Table 17] 模型复杂度"))
    for part, v in TABLE17.items():
        gflops = v["flops"] / 1e9
        mb = v["bytes"] / 1024 / 1024
        params_m = v["params"] / 1e6
        print(f"  {part:<30} {gflops:>8.3f} GFLOPs  {mb:>7.2f} MB  {params_m:.2f} M params")

    print(bold("\n[消融] 各变体平均 acc 相对 Full 的差距 (百分点，越小越好)"))
    for key in ABLATION_ORDER:
        v = ABLATION[key]
        delta = v["delta_vs_full"]
        bar = "█" * int(delta * 2)
        print(f"  {key:<6} -{delta:.2f}%  {bar}  {v['note']}")

    print(bold("\n[超参] 论文最优超参（Task 8，acc=95.17%）"))
    for k, val in HPARAMS.items():
        print(f"  {k:<20} {val}")

    print(bold(f"\n[总体] 4 case study 平均 acc: {SUMMARY['overall_mean_acc']:.2f}%"))
    print()


# ---------------------------------------------------------------------------
# 子功能：对比单次训练 summary.json
# ---------------------------------------------------------------------------
def compare_summary(summary_path, task_name):
    if not os.path.exists(summary_path):
        print(red(f"[错误] 找不到 {summary_path}"))
        sys.exit(1)

    with open(summary_path) as f:
        data = json.load(f)

    s = data.get("summary", {})
    runs = data.get("runs", [])

    repro_acc = s.get("acc_mean")
    repro_f1  = s.get("f1_mean")
    repro_std = s.get("acc_std", 0.0)

    print(bold(f"\n========== 复现结果对比（task={task_name}）=========="))

    # --- 与 Table 12 对比（如果任务是 RMBD task 1）---
    if task_name.upper() in ("RMBD", "RMBD_TASK1"):
        ref = TABLE12["MSIFT"]
        print(bold("\n[Table 12] RMBD Task 1 —— acc 对比"))
        diff_str, color = _gap(repro_acc * 100 if repro_acc is not None else None,
                               ref["acc"])
        repro_str = f"{repro_acc*100:.2f}%" if repro_acc is not None else "N/A"
        print(f"  论文 MSIFT acc : {ref['acc']:.2f}%")
        print(f"  复现 acc       : {repro_str}  (±{repro_std*100:.2f}%，{len(runs)} seeds)")
        print(f"  差值           : {color(diff_str + '%')}")

        # 检验是否优于 DVN（次优基线）
        dvn_acc = TABLE12["DVN"]["acc"]
        if repro_acc is not None:
            if repro_acc * 100 > dvn_acc:
                print(green(f"  [✓] 复现超过次优基线 DVN ({dvn_acc:.2f}%)"))
            else:
                print(red(f"  [✗] 复现未超过次优基线 DVN ({dvn_acc:.2f}%)"))

    # --- 通用指标展示 ---
    print(bold("\n[本次运行] 全部指标"))
    keys = ["acc", "precision", "recall", "f1", "gmean"]
    for run in runs:
        seed = run.get("seed", "?")
        line = f"  seed={seed}  "
        line += "  ".join(
            f"{k}={run.get(k, 0)*100:.2f}%" for k in keys if k in run
        )
        print(line)

    if repro_acc:
        print(f"\n  均值 acc={repro_acc*100:.2f}%  f1={repro_f1*100:.2f}%")

    # --- 给出简单结论 ---
    print(bold("\n[判据检查]"))
    _check_monotone_ratio(data)


def _check_monotone_ratio(data):
    """若 summary.json 包含多 ratio 的结果（ablation 写入），检验单调性。"""
    runs = data.get("runs", [])
    # 普通 summary 没有 ratio 字段，直接跳过
    ratios = [r.get("ratio") for r in runs if r.get("ratio") is not None]
    if not ratios:
        print("  单调性：本 summary.json 不含 ratio 字段，跳过。")
        print("  运行 compare_results.py --ablation <dir> 查看消融排序检验。")
        return

    from collections import defaultdict
    by_ratio = defaultdict(list)
    for r in runs:
        if r.get("ratio") is not None:
            by_ratio[r["ratio"]].append(r["acc"])
    sorted_r = sorted(by_ratio.keys())
    accs = [sum(by_ratio[r]) / len(by_ratio[r]) for r in sorted_r]
    monotone = all(accs[i] <= accs[i + 1] for i in range(len(accs) - 1))
    if monotone:
        print(green("  [✓] acc 随 ratio 单调上升"))
    else:
        print(red("  [✗] acc 随 ratio 不单调，注意检查"))
    for r, a in zip(sorted_r, accs):
        print(f"      ratio={r:.1f}  acc={a*100:.2f}%")


# ---------------------------------------------------------------------------
# 子功能：对比消融实验目录
# ablation.py 输出结构：<ablation_dir>/<study>/<ratio>/summary.json
# ---------------------------------------------------------------------------
def compare_ablation(ablation_dir):
    if not os.path.isdir(ablation_dir):
        print(red(f"[错误] 目录不存在：{ablation_dir}"))
        sys.exit(1)

    print(bold(f"\n========== 消融对比（{ablation_dir}）=========="))

    # 收集数据
    results = {}   # study -> mean_acc (across all ratios/seeds)
    for study in os.listdir(ablation_dir):
        study_dir = os.path.join(ablation_dir, study)
        if not os.path.isdir(study_dir):
            continue
        accs = []
        for ratio_or_seed in os.listdir(study_dir):
            sj = os.path.join(study_dir, ratio_or_seed, "summary.json")
            if not os.path.exists(sj):
                sj = os.path.join(study_dir, ratio_or_seed)
                if not sj.endswith(".json"):
                    continue
            if os.path.exists(sj):
                with open(sj) as f:
                    d = json.load(f)
                v = d.get("summary", {}).get("acc_mean")
                if v is not None:
                    accs.append(v)
        if accs:
            results[study] = sum(accs) / len(accs)

    if not results:
        print(yellow("  未找到 summary.json，请先运行 ablation.py。"))
        return

    # 打印
    print(f"\n{'变体':<10} {'复现 acc':>10} {'论文 delta':>12} {'差值':>10}")
    print("-" * 48)
    full_acc = results.get("full")
    for study, acc in sorted(results.items(), key=lambda x: -x[1]):
        paper_delta = ABLATION.get(study.upper(), {}).get("delta_vs_full")
        repro_delta = None if full_acc is None else (full_acc - acc) * 100
        if paper_delta is not None and repro_delta is not None:
            diff = repro_delta - paper_delta
            diff_str, color = _gap(-diff, 0.0)   # 越接近 0 越好
            paper_col = f"-{paper_delta:.2f}%"
            repro_col = f"-{repro_delta:.2f}%"
        else:
            color = yellow
            paper_col = "N/A"
            repro_col = f"-{repro_delta:.2f}%" if repro_delta is not None else "N/A"
            diff_str = "N/A"
        print(f"{study:<10} {acc*100:>9.2f}%  {paper_col:>12}  {color(diff_str):>10}")

    # 检查排序
    print(bold("\n[排序检验] 预期 full > no_disc > no_dual > concat"))
    order_keys = ["full", "no_disc", "no_dual", "concat"]
    present = [k for k in order_keys if k in results]
    ordered = all(results[present[i]] >= results[present[i+1]]
                  for i in range(len(present) - 1))
    if ordered:
        print(green("  [✓] 变体排序符合论文预期"))
    else:
        print(red("  [✗] 变体排序与论文预期不符，检查各变体实现"))
    print()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="对比复现结果与论文参考值")
    ap.add_argument("--summary",    default=None, help="train.py 输出的 summary.json 路径")
    ap.add_argument("--task",       default="RMBD", help="任务名称（RMBD/PBD/MBD/CWRU）")
    ap.add_argument("--ablation",   default=None, help="ablation.py 输出目录")
    ap.add_argument("--paper-only", action="store_true", help="只显示论文数字")
    args = ap.parse_args()

    show_paper()

    if args.paper_only:
        return

    if args.summary:
        compare_summary(args.summary, args.task)

    if args.ablation:
        compare_ablation(args.ablation)

    if not args.summary and not args.ablation and not args.paper_only:
        print(yellow("提示：加上 --summary <path> 或 --ablation <dir> 对比本地结果。"))


if __name__ == "__main__":
    main()
