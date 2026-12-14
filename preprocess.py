# -*- coding:utf-8 -*-
"""一维信号 -> 小波时频图（论文 Eq.3 的数据预处理）。

论文只写了"WT 转时频图 + 伪彩色存 RGB"，母小波、尺度范围、窗长、
色图都未给出。这里把它们全部参数化，方便你做敏感性实验。

用法：
    python preprocess.py --src raw/MBD --dst data/MBD --fs 50000 --win 2048
"""

import argparse
import os

import cv2
import numpy as np
import pywt


def load_signal(path):
    """支持 .npy / .csv / .txt / .mat(变量名默认 'x')。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        x = np.load(path)
    elif ext in (".csv", ".txt"):
        x = np.loadtxt(path, delimiter="," if ext == ".csv" else None)
    elif ext == ".mat":
        from scipy.io import loadmat

        d = loadmat(path)
        keys = [k for k in d if not k.startswith("__")]
        x = d[keys[0]]
    else:
        raise ValueError(f"不支持的格式: {path}")
    x = np.asarray(x).squeeze()
    if x.ndim > 1:  # 多通道取第一通道
        x = x[:, 0]
    return x.astype(np.float64)


def segment(x, win, overlap=0.5):
    step = max(1, int(win * (1 - overlap)))
    if len(x) < win:  # 太短的信号零填充
        x = np.pad(x, (0, win - len(x)))
    return [x[i : i + win] for i in range(0, len(x) - win + 1, step)]


def make_scales(fs, win, n_scales=256, wavelet="morl", f_min=None, f_max=None):
    """按目标频率范围生成 log 均匀的尺度。

    PyWavelets 没有直接的 freq->scale 接口，利用 scale2frequency 的中心频率做换算：
        scale = (scale=1 时的中心频率) / 目标频率
    上限取 fs/2（Nyquist）；下限默认 fs/64，兼顾低频分辨率与窗口长度。
    """
    f_min = f_min or fs / 64.0
    f_max = min(f_max or fs / 2.0, fs / 2.0)
    freqs = np.geomspace(f_min, f_max, n_scales)
    # scale2frequency(w, s) 返回"每采样点周期数"，乘 fs 才是 Hz
    cf = pywt.scale2frequency(wavelet, 1) * fs
    return cf / freqs


def cwt_image(seg, scales, img_size=256, wavelet="morl", norm="per_image",
              colormap=cv2.COLORMAP_JET, eps=1e-8):
    """返回 (img_size, img_size, 3) 的 uint8 RGB 图。"""
    seg = np.asarray(seg, dtype=np.float64)
    seg = (seg - seg.mean()) / (seg.std() + eps)  # 去掉传感器量纲差异

    coef, _ = pywt.cwt(seg, scales, wavelet)      # (n_scales, len(seg))
    mag = 20 * np.log10(np.abs(coef) + eps)       # dB

    # 低频在上：行 0 对应最小尺度(高频)，转置/翻转后视觉上与论文一致
    mag = np.flipud(mag)

    if norm == "per_image":
        lo, hi = np.percentile(mag, 1), np.percentile(mag, 99)
    elif norm == "fixed":  # 全库统一量纲，便于跨样本比较
        lo, hi = -40.0, 40.0
    else:
        raise ValueError(norm)
    mag = np.clip((mag - lo) / (hi - lo + eps), 0, 1)

    h = cv2.resize(mag.astype(np.float32), (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    color = cv2.applyColorMap((h * 255).astype(np.uint8), colormap)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def signal_to_images(x, fs, img_size=256, win=2048, overlap=0.5, n_scales=256,
                     wavelet="morl", norm="per_image", colormap=cv2.COLORMAP_JET):
    scales = make_scales(fs, win, n_scales)
    return [
        cwt_image(s, scales, img_size, wavelet, norm, colormap)
        for s in segment(x, win, overlap)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw/<class>/*.npy 目录")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--win", type=int, default=2048)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--n-scales", type=int, default=256)
    ap.add_argument("--wavelet", default="morl")
    ap.add_argument("--norm", default="per_image", choices=["per_image", "fixed"])
    args = ap.parse_args()

    classes = sorted(d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d)))
    if not classes:
        raise SystemExit(f"{args.src} 下没有类别子目录")
    print(f"类别: {classes}")

    for ci, cname in enumerate(classes):
        cdir = os.path.join(args.src, cname)
        files = sorted(f for f in os.listdir(cdir) if f.lower().rsplit(".", 1)[-1] in
                       ("npy", "csv", "txt", "mat"))
        n = 0
        for f in files:
            x = load_signal(os.path.join(cdir, f))
            imgs = signal_to_images(
                x, args.fs, args.img_size, args.win, args.overlap,
                args.n_scales, args.wavelet, args.norm,
            )
            for j, im in enumerate(imgs):
                out = os.path.join(args.dst, cname, f"{os.path.splitext(f)[0]}_{j:04d}.png")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                cv2.imwrite(out, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                n += 1
        print(f"  [{ci}] {cname}: {n} 张")


if __name__ == "__main__":
    main()
