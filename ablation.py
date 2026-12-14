# -*- coding:utf-8 -*-
"""消融 / 基线的批量入口。

对齐论文 §5.2 的消融定义：
    full        : 完整 MSIFT
    no_preproc  : 跳过数据预处理（M1，这里用"不用时频图"近似不了，故仅作占位说明）
    no_disc     : 去掉信息判别器 (M2)
    no_dual     : 去掉双流诊断预测器 (M4)
    concat      : 多源融合换成简单通道拼接 (M5)

用法（先激活虚拟环境）：
    python ablation.py --data data/MBD --ratio 1.0 --studies full no_disc no_dual concat
"""

import argparse
import json
import os
import subprocess
import sys

STUDIES = {
    #          fusion       discriminator  dual_stream
    "full":   ("transformer", 1, 1),
    "no_disc": ("transformer", 0, 1),
    "no_dual": ("transformer", 1, 0),
    "concat": ("concat", 1, 1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-root", default="runs/ablation")
    ap.add_argument("--studies", nargs="+", default=list(STUDIES))
    ap.add_argument("--ratios", nargs="+", type=float, default=[1.0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    results = []
    for study in args.studies:
        if study not in STUDIES:
            raise SystemExit(f"未知 study: {study}，可选 {list(STUDIES)}")
        fusion, disc, dual = STUDIES[study]
        for ratio in args.ratios:
            out = os.path.join(args.out_root, study, f"ratio{ratio}")
            cmd = [
                sys.executable, "train.py",
                "--data", args.data,
                "--out", out,
                "--epochs", str(args.epochs),
                "--num-classes", str(args.num_classes),
                "--img-size", str(args.img_size),
                "--fusion", fusion,
                "--discriminator", str(disc),
                "--dual-stream", str(dual),
                "--seeds", *map(str, args.seeds),
            ]
            print("\n>>>", " ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)
                with open(os.path.join(out, "summary.json")) as f:
                    results.append({"study": study, "ratio": ratio,
                                    **json.load(f)["summary"]})

    if results:
        path = os.path.join(args.out_root, "ablation_summary.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        print("\n=== 消融汇总 ===")
        for r in results:
            print(f"{r['study']:8s} ratio={r['ratio']:<4} "
                  f"acc={r['acc_mean']:.4f}±{r['acc_std']:.4f} "
                  f"f1={r['f1_mean']:.4f}±{r['f1_std']:.4f}")
        print("saved ->", path)


if __name__ == "__main__":
    main()
