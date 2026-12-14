# -*- coding:utf-8 -*-
"""构造 L&I（limited & imbalanced）数据集目录。

两种模式：

1. --mode synthetic：生成可复现的合成信号（无需下载任何数据集），
   用于跑通整条流水线并做冒烟测试。每类有不同的故障特征频率，
   两路信号（振动/声学）各自带独立噪声，因此验证的是"真·多源融合"。

2. --mode real：读取 raw/<kind>/<class>/*.npy 原始信号，走 preprocess.py
   的同一套 CWT 流程，再按 imbalance ratio 抽样。

输出（两路文件名一致，见 models/util.py）：
    <dst>/vibration/{train,test}/*.png
    <dst>/acoustic /{train,test}/*.png
    <dst>/index_{train,test}.csv
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd

from preprocess import load_signal, signal_to_images

SIGNAL_EXTS = ("npy", "csv", "txt", "mat")


# --------------------------------------------------------------------------- #
# 合成信号
# --------------------------------------------------------------------------- #
def synth_signal(class_id, fs, n, rng, snr_db, kind):
    """每类一个独特的故障特征频率，外加谐波与冲击调制。

    类别 0 视为"正常"（只有基频和噪声），其余类注入故障特征。
    """
    t = np.arange(n) / fs
    f_shaft = 25.0
    f_fault = (class_id + 1) * f_shaft * rng.uniform(0.95, 1.05)
    base = np.sin(2 * np.pi * f_shaft * t)

    if class_id == 0:
        x = 0.8 * base
    elif kind == "vibration":
        # 冲击序列：轴承局部缺陷的典型形态
        period = max(1, int(round(fs / f_fault)))
        pulses = np.zeros(n)
        pulses[::period] = 1.0
        kernel = np.exp(-np.linspace(0, 8, 64)) * np.sin(np.linspace(0, 30, 64))
        impacts = np.convolve(pulses, kernel, mode="same")
        x = 0.6 * base + 1.5 * impacts
    else:
        x = 0.5 * base + np.sin(2 * np.pi * f_fault * t) * (0.4 + 0.2 * np.sin(2 * np.pi * 3 * t))

    x = x + rng.normal(0, 0.3, n)
    p_sig = np.mean(x ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    return x + rng.normal(0, np.sqrt(p_noise), n)


def gen_synthetic(src_dir, n_classes, fs, win, n_per_class, seed, snr_db=8.0):
    """每条合成信号长度恰为一个窗，因此严格 1 条信号 -> 1 张图。"""
    rng = np.random.default_rng(seed)
    shutil.rmtree(src_dir, ignore_errors=True)
    for kind in ("vibration", "acoustic"):
        for c in range(n_classes):
            cdir = os.path.join(src_dir, kind, str(c))
            os.makedirs(cdir, exist_ok=True)
            for i in range(n_per_class):
                x = synth_signal(c, fs, win, rng, snr_db, kind)
                np.save(os.path.join(cdir, f"{i:04d}.npy"), x)
            print(f"  {kind}/class{c}: {n_per_class} 条信号")
    return src_dir


# --------------------------------------------------------------------------- #
# 原始信号 -> 图片
# --------------------------------------------------------------------------- #
def images_from_raw(src, dst, fs, img_size, win):
    """src/<kind>/<class>/*.npy  ->  dst/<kind>/<class>/<class>_<stem>_<j>.png

    文件名带类别前缀，避免不同类别的同名图片互相覆盖。
    """
    for kind in sorted(os.listdir(src)):
        kdir = os.path.join(src, kind)
        if not os.path.isdir(kdir):
            continue
        for cname in sorted(os.listdir(kdir)):
            cdir = os.path.join(kdir, cname)
            if not os.path.isdir(cdir):
                continue
            out = os.path.join(dst, kind, cname)
            os.makedirs(out, exist_ok=True)
            n_img = 0
            for f in sorted(os.listdir(cdir)):
                if f.lower().rsplit(".", 1)[-1] not in SIGNAL_EXTS:
                    continue
                x = load_signal(os.path.join(cdir, f))
                stem = os.path.splitext(f)[0]
                for j, im in enumerate(signal_to_images(x, fs, img_size, win)):
                    _save(im, os.path.join(out, f"c{cname}_{stem}_{j:03d}.png"))
                    n_img += 1
            print(f"  {kind}/{cname}: {n_img} 张图")


def _save(rgb, path):
    import cv2

    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# --------------------------------------------------------------------------- #
# L&I 抽样 + 目录切分
# --------------------------------------------------------------------------- #
def build_index(dst, n_train, n_test, ratio, seed):
    """多数类(最小类别号)取 n_train 张，其余类取 round(ratio*n_train) 张。

    测试集每类等量 n_test 张（论文 Table 4 的规则）。
    """
    rng = np.random.default_rng(seed)
    classes = sorted(d for d in os.listdir(os.path.join(dst, "vibration"))
                     if os.path.isdir(os.path.join(dst, "vibration", d)))
    if not classes:
        raise SystemExit(f"{dst}/vibration 下没有类别目录")

    need_majority = n_train + n_test
    need_minority = max(1, int(round(ratio * n_train))) + n_test
    split_of = {}
    for ci, cname in enumerate(classes):
        d = os.path.join(dst, "vibration", cname)
        files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        need = need_majority if ci == 0 else need_minority
        if len(files) < need:
            raise SystemExit(
                f"类别 {cname} 只有 {len(files)} 张图，但 ratio={ratio} 需要 {need} 张；"
                f"请增加 --n-train/--n-test 或生成更多信号"
            )
        n_tr = n_train if ci == 0 else max(1, int(round(ratio * n_train)))
        perm = rng.permutation(len(files))
        for k, i in enumerate(perm):
            split_of[files[i]] = "train" if k < n_tr else ("test" if k < n_tr + n_test else None)

    for kind in ("vibration", "acoustic"):
        for split in ("train", "test"):
            os.makedirs(os.path.join(dst, kind, split), exist_ok=True)

    rows = {"train": [], "test": []}
    for ci, cname in enumerate(classes):
        for kind in ("vibration", "acoustic"):
            src_dir = os.path.join(dst, kind, cname)
            files = sorted(f for f in os.listdir(src_dir) if f.endswith(".png"))
            for f in files:
                split = split_of.get(f)
                if split is None:
                    os.remove(os.path.join(src_dir, f))
                    continue
                shutil.move(os.path.join(src_dir, f), os.path.join(dst, kind, split, f))
                if kind == "vibration":
                    rows[split].append((f, ci))
            try:
                os.rmdir(src_dir)
            except OSError:
                pass

    for split in ("train", "test"):
        df = pd.DataFrame(rows[split], columns=["name", "label"]).sort_values("label")
        df.to_csv(os.path.join(dst, f"index_{split}.csv"), index=False)
        counts = np.bincount(df["label"].to_numpy(), minlength=len(classes))
        print(f"{split:5s} 共 {len(df):4d} 张，每类 {counts.tolist()}  (ratio={ratio})")

    return classes


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--src", help="real 模式：raw/<kind>/<class>/*.npy")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--fs", type=float, default=12800)
    ap.add_argument("--win", type=int, default=2048)
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=100, help="多数类训练样本数")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--ratio", type=float, default=1.0, help="少数类/多数类")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--gen-per-class", type=int, default=0,
                    help="synthetic 模式下每类生成的信号条数；0 表示按 ratio 自动推算")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "synthetic":
        # 每类要同时满足训练(多数/少数)与测试的取样需求
        auto = max(args.n_train, max(1, int(round(args.ratio * args.n_train)))) + args.n_test
        n_per_class = args.gen_per_class or auto
        raw = os.path.join(args.dst, "_raw")
        gen_synthetic(raw, args.classes, args.fs, args.win, n_per_class, args.seed)
    else:
        if not args.src:
            raise SystemExit("real 模式需要 --src")
        raw = args.src

    os.makedirs(args.dst, exist_ok=True)
    images_from_raw(raw, args.dst, args.fs, args.img_size, args.win)
    if args.mode == "synthetic":
        shutil.rmtree(os.path.join(args.dst, "_raw"), ignore_errors=True)
    build_index(args.dst, args.n_train, args.n_test, args.ratio, args.seed)


if __name__ == "__main__":
    main()
