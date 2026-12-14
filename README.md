# MSIFT reproduction

对论文 *MSIFT: A novel end-to-end mechanical fault diagnosis framework under
limited & imbalanced data using multi-source information fusion*
(Expert Systems with Applications 274 (2025) 126947) 的可运行复现。

原始仓库 `MSIFT-main/` 只发布了 5 个 `.py`，**缺少 `models/` 包、数据与预处理代码**，
且存在数个使实验结论不可信的 bug。本项目补齐并修正了这些部分。

## 与原文的差异（重要）

作者仓库里的 `train` / `test` 两个 DataLoader 各自 `shuffle=True` 后 `zip()`，
**第 i 个 batch 的振动样本与声学样本不是同一个样本**。本项目改为单个 Dataset
按同一 index 取两路，从构造上保证配对。

已修正的问题：

| # | 位置 | 问题 | 修正 |
|---|------|------|------|
| 1 | 原 `model_train.py:105` | 两路 shuffle 后 zip，样本错配 | `MultiSourceDataset` 单 index 双路读取 |
| 2 | 原 `model_train.py:127` | `sum(weight * CE(...))`，CE 返回标量，样本级权重失效且损失放大约 batch_size 倍 | `cross_entropy(..., reduction='none')` 后 `(weight*ce).mean()` |
| 3 | 原 `mymodel.py:68` | 类别折叠 `[p0, p1+p2]` 与标签规则 `y>1` 不一致 | `[p0, p1:].sum()`，与 `y>0` 一致 |
| 4 | 原 `model_train.py:59` | `img_size=32` 与论文 `(128,16,16)` 特征图矛盾（只剩 4 个 token） | 默认 256，编码器输出 `(B,128,16,16)` |
| 5 | 原 `model_train.py:140` | `train_acc / 2` 无依据 | 删除 |
| 6 | 原 `model_train.py:128` | 判别器项系数 1.0，论文 β=0.8 | `--beta-d` 默认 0.2 |
| 7 | 原 `model_train.py:152` | `torch.save(model)` 存整个对象 | 存 `state_dict` + args |
| 8 | 原代码 | 硬编码 `E:\1. Manuscripts\...` 路径与 `output/case2/B8` | 全部改为 CLI 参数 |

与论文可能仍有出入、作为可调开关保留的：

- `parallel_cross`：原文第二路 cross-attention 用第一路**更新后**的 token，论文
  Eq.(11)(12) 是并列的。默认 `True`（按论文）。
- `extra_residual`：原文外层又加一次 `+ x`，与内部残差重复。默认 `False`。
- `final_norm`：原文 `Transformer` 末尾有 LayerNorm，论文 Eq.(13)(14) 没有。默认 `False`。
- 信息判别器：原文两源**共享**权重，论文是各一个（d1/d2）。本项目共享，结构按表 1
  （`128→128(BN,DR0.3)→64(BN,DR0.3)→2`；原文是 `128→128→2` 且无 dropout）。

数据预处理（母小波、尺度范围、窗长、色图）论文未给出，本项目的默认值是合理的
工程选择，**不是论文原值**——见 `preprocess.py`，全部可参数化。

## 安装

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

验证：`python -c "import torch; print(torch.cuda.is_available())"` 应为 `True`。

## 快速验证（合成数据，无需下载）

```bash
python make_dataset.py --mode synthetic --dst data/smoke \
    --classes 4 --n-train 20 --n-test 10 --ratio 1.0 --gen-per-class 30
python train.py --data data/smoke --out runs/smoke --epochs 5
```

合成数据的类别由不同故障特征频率构造、两路各带独立噪声，只用于验证流水线，
**其精度不代表论文水平**。

## 使用真实数据

目录约定（两路文件名必须一致）：

```
data/MBD/
├── vibration/{train,test}/<name>.png
├── acoustic /{train,test}/<name>.png
└── index_{train,test}.csv      # name,label
```

从原始信号生成：

```bash
# 把每种工况的 .npy/.csv/.mat 放到 raw/vibration/<class>/ 和 raw/acoustic/<class>/
python make_dataset.py --mode real --src raw --dst data/MBD \
    --fs 50000 --win 2048 --n-train 100 --n-test 50 --ratio 0.1
```

单独生成时频图（调参用）：

```bash
python preprocess.py --src raw/vibration --dst preview --fs 50000 \
    --wavelet morl --win 2048 --norm per_image
```

## 训练 / 评估 / 消融

```bash
# 论文设置：100 epoch，lr 1e-3，SGD momentum .9 wd 1e-3，alpha=.4, beta=.8
python train.py --data data/MBD --out runs/full --epochs 100 --seeds 0 1 2 \
    --num-classes 4 --alpha 0.4 --beta-d 0.2

python evaluate.py --ckpt runs/full/seed0/best.pt --data data/MBD --num-classes 4

# 消融：full / no_disc(M2) / no_dual(M4) / concat(M5)
python ablation.py --data data/MBD --ratios 0.1 0.2 0.5 1.0 --seeds 0 1 2
```

`train.py` 每个 seed 输出 `best.pt` / `history.json`，目录根写 `summary.json`
（多种子的均值±std）。指标含 acc / precision / recall / F1 / G-mean。

## 复现成功的判据

不要盯单点精度。看这三条：

1. **相对排序**：full > no_dual(M4) > no_disc(M2) > concat(M5)；
2. **趋势**：imbalance ratio 从 0.1 → 1.0，准确率单调上升；
3. **多源 > 单源**：振动+声学稳定优于只喂振动。

另需自己补 per-class 指标——论文 Table 12 也给了 P/R/F1，仅用总体 accuracy
评估不平衡问题本身就不充分。

## 文件

| 文件 | 作用 |
|---|---|
| `preprocess.py` | 一维信号 → CWT 时频图（论文 Eq.3） |
| `make_dataset.py` | 合成/真实信号 → L&I 数据集目录 |
| `models/networks.py` | 特征编码器、Transformer、交叉融合 |
| `models/mymodel.py` | MSIF 总装（含消融开关） |
| `models/util.py` | 双路配对的 Dataset / DataLoader |
| `models/functional.py` | 梯度反转层 |
| `train.py` | 训练与评估循环 |
| `evaluate.py` | 单模型完整指标与混淆矩阵 |
| `ablation.py` | 消融批量入口 |
