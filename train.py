# -*- coding:utf-8 -*-
"""MSIFT 训练脚本。

相较作者发布版本修正了：
  * 两路信号按同一 index 配对（不再 zip 两个独立 shuffle 的 DataLoader）
  * 多分类动态权重正确实现：reduction='none' 后再按样本加权
  * 类别折叠与二分类标签规则统一
  * 损失权重对齐论文 Eq.(26)：alpha*binary + (1-alpha)*multi + beta_D*disc
  * 保存 state_dict 而不是整个模型对象
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from models import MSIF, build_dataloader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    ys, ps = [], []
    for xv, xa, y in loader:
        xv, xa = xv.to(device, non_blocking=True), xa.to(device, non_blocking=True)
        _, logits, _, _, _ = model(xv, xa)
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    labels = list(range(num_classes))
    per_class_recall = recall_score(y, p, average=None, zero_division=0, labels=labels)
    # 多类 G-mean = 各类召回率的几何平均（二分类时退化为 sqrt(R+*R-)）
    gmean = float(np.prod(per_class_recall) ** (1.0 / num_classes)) if np.all(per_class_recall >= 0) else 0.0
    return {
        "acc": float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, average="macro", zero_division=0, labels=labels)),
        "recall": float(recall_score(y, p, average="macro", zero_division=0, labels=labels)),
        "f1": float(f1_score(y, p, average="macro", zero_division=0, labels=labels)),
        "gmean": gmean,
        "per_class_recall": [float(r) for r in per_class_recall],
        "y_true": y, "y_pred": p,
    }


def train_one(args, seed, out_dir):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)

    train_loader = build_dataloader(
        args.data, "train", args.img_size, args.batch_size,
        args.workers, shuffle=True, drop_last=True,
    )
    test_loader = build_dataloader(
        args.data, "test", args.img_size, args.eval_batch_size,
        args.workers, shuffle=False, drop_last=False,
    )

    model = MSIF(
        dim=128, depth=args.depth, heads=args.heads, dim_head=args.dim_head,
        mlp_dim=args.mlp_dim, num_classes=args.num_classes,
        fusion=args.fusion, use_discriminator=args.discriminator,
        use_dual_stream=args.dual_stream,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[seed {seed}] 可训练参数: {n_params/1e6:.2f} M  device={device}")

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best = {"acc": -1.0}
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for xv, xa, y in train_loader:
            xv = xv.to(device, non_blocking=True)
            xa = xa.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # 二分类标签：类别 0 为正常(0)，其余为异常(1)。与 mymodel 中 p_mul_folded 一致。
            y_bin = (y > 0).long()

            binary_logits, logits, D_vib, D_aco, weight = model(xv, xa)

            # --- 多分类：按样本动态加权（关键修正） ---
            ce = F.cross_entropy(logits, y, reduction="none")
            if weight is None:
                weight = torch.ones_like(ce)
            loss_multi = (weight * ce).mean()

            loss = (1.0 - args.alpha) * loss_multi

            # --- 双流 ---
            if binary_logits is not None:
                loss_bin = F.cross_entropy(binary_logits, y_bin)
                loss = loss + args.alpha * loss_bin

            # --- 信息判别器 ---
            if D_vib is not None:
                b = D_vib.size(0)
                d_gt = torch.cat([torch.ones(b, dtype=torch.long, device=device),
                                  torch.zeros(b, dtype=torch.long, device=device)])
                loss = loss + args.beta_d * F.cross_entropy(
                    torch.cat([D_vib, D_aco], 0), d_gt)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()

        scheduler.step()
        metrics = evaluate(model, test_loader, device, args.num_classes)
        train_loss = run_loss / max(1, len(train_loader))
        history.append({"epoch": epoch, "loss": train_loss,
                        "acc": metrics["acc"], "f1": metrics["f1"],
                        "gmean": metrics["gmean"]})
        print(f"[seed {seed}] ep {epoch:3d}/{args.epochs} loss={train_loss:.4f} "
              f"acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} gmean={metrics['gmean']:.4f}")

        if metrics["acc"] > best["acc"]:
            best = {k: v for k, v in metrics.items() if k not in ("y_true", "y_pred")}
            best["epoch"] = epoch
            torch.save({"model": model.state_dict(), "args": vars(args), "seed": seed},
                       os.path.join(out_dir, "best.pt"))

    best["elapsed_sec"] = time.time() - t0
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"history": history, "best": best}, f, indent=2)
    print(f"[seed {seed}] 最优: acc={best['acc']:.4f} f1={best['f1']:.4f} "
          f"({best['elapsed_sec']:.0f}s)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--num-classes", type=int, default=4)
    # 论文 Eq.(26): L = alpha*L1 + (1-alpha)*L2 + beta*L_D
    ap.add_argument("--alpha", type=float, default=0.4, help="二分类权重")
    ap.add_argument("--beta-d", type=float, default=0.2, help="判别器损失权重 = 1-beta")
    # 结构
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim-head", type=int, default=32)
    ap.add_argument("--mlp-dim", type=int, default=512)
    ap.add_argument("--fusion", choices=["transformer", "concat"], default="transformer")
    ap.add_argument("--discriminator", type=int, default=1, help="0 关闭信息判别器 (M2)")
    ap.add_argument("--dual-stream", type=int, default=1, help="0 关闭双流预测器 (M4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="多种子重复，如 0 1 2")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    results = []
    for s in args.seeds:
        results.append(train_one(args, s, os.path.join(args.out, f"seed{s}")))

    accs = np.array([r["acc"] for r in results])
    f1s = np.array([r["f1"] for r in results])
    summary = {
        "n_runs": len(results),
        "acc_mean": float(accs.mean()), "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "f1_mean": float(f1s.mean()), "f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"summary": summary, "runs": results}, f, indent=2)
    print("\n=== 汇总 ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
