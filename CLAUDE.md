# MSIFT reproduction — project context

复现论文 *MSIFT: A novel end-to-end mechanical fault diagnosis framework under
limited & imbalanced data using multi-source information fusion*
(Expert Systems with Applications 274 (2025) 126947, doi 10.1016/j.eswa.2025.126947)。

## 当前状态（截至 2026-11-03）

- **阶段 0 已完成**：环境、全部脚本、合成数据冒烟测试通过
- 下一步是**阶段 1**：接入真实数据集（MBD），并核对时频图与论文 Fig.20/21 的形态

研究计划全文见 `README.md` 与对话记录。阶段划分：
0 环境 → 1 真实数据接入 → 2 基线复现 → 3 L&I 主实验 → 4 论文其余章节对标
→ 5 换数据集 → 6 写作。

## 环境

- Python 3.10.6，虚拟环境 `.venv`（**不要**用全局 Python，全局没装 torch）
- torch 2.14.1+cu126，RTX 4060 8GB，CUDA 可用
- 依赖清单：`requirements.txt`

## 运行方式

```powershell
# 一键冒烟测试（双击 run_smoke.bat 亦可）
cd "D:\工程训练\assiagnment\MSIFT-repro"
$env:MSIFT_NO_PAUSE=1
.\run_smoke.bat

# 直接调用解释器
.\.venv\Scripts\python.exe train.py --data data\smoke --out runs\smoke --epochs 5
```

## 关键设计决策（勿轻易改动）

1. **双路严格配对**：`models/util.py` 用单个 Dataset 按同一 index 读两路图片。
   原作者发布版用两个独立 `shuffle=True` 的 DataLoader 再 `zip()`，样本错配，
   这是不可修复的致命 bug，本项目已重构。
2. **`img_size` 必须为 256**：编码器 4 次 stride-2 池化，输出 `(B,128,16,16)`，
   与论文 Table 1 一致。原作者写的 32 会只剩 4 个 token，交叉注意力退化。
3. **多分类动态权重**：`reduction='none'` 后按样本加权再 `.mean()`。
   原作者 `sum(weight * CE(...))` 中 CE 返回标量，权重失效且损失放大 batch 倍。
4. **类别折叠与标签规则统一**：正常 = 类别 0，异常 = 其余；`p_mul_folded =
   [p0, p1:].sum()`，训练时 `y_bin = (y > 0)`。
5. 损失权重按论文 Eq.(26)：`alpha * L_bin + (1-alpha) * L_multi + beta_d * L_D`，
   默认 `alpha=0.4`、`beta_d=0.2`。

## 已知的论文/代码不一致（作为开关保留，默认按论文）

- `parallel_cross=True`（论文 Eq.11/12 并列；原作者第二路用第一路更新后的 token）
- `extra_residual=False`（原作者重复加残差）
- `final_norm=False`（原作者 Transformer 末尾多一个 LayerNorm）
- 判别器：本项目两源**共享**权重，论文是各一个 d1/d2

## 数据预处理的不确定性

论文只写"WT 转时频图 + 伪彩色存 RGB"，**未给出**母小波、尺度范围、窗长、色图。
`preprocess.py` 中的取值是工程默认，不是论文原值。阶段 1 需做敏感性实验后冻结。

## 复现成功的判据

不要盯单点精度（论文 96.89% 无法逐位复现）。看三条：
1. full > no_dual(M4) > no_disc(M2) > concat(M5)
2. imbalance ratio 0.1 → 1.0，准确率单调上升
3. 振动+声学 稳定优于单源

## 文件

`preprocess.py` CWT 预处理 · `make_dataset.py` L&I 数据集构造 ·
`models/` 网络与数据加载 · `train.py` 训练 · `evaluate.py` 评估 ·
`ablation.py` 消融 · `check_env.py` 环境自检 · `run_smoke.bat` 一键测试
