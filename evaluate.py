# -*- coding:utf-8 -*-
"""在测试集上评估已保存的模型，输出完整指标与混淆矩阵。"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from models import MSIF, build_dataloader
from train import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    a = ckpt["args"]

    model = MSIF(
        dim=128, depth=a.get("depth", 3), heads=a.get("heads", 4),
        dim_head=a.get("dim_head", 32), mlp_dim=a.get("mlp_dim", 512),
        num_classes=args.num_classes,
        fusion=a.get("fusion", "transformer"),
        use_discriminator=bool(a.get("discriminator", 1)),
        use_dual_stream=bool(a.get("dual_stream", 1)),
    ).to(device)
    model.load_state_dict(ckpt["model"])

    loader = build_dataloader(args.data, "test", args.img_size,
                              args.batch_size, args.workers,
                              shuffle=False, drop_last=False)
    m = evaluate(model, loader, device, args.num_classes)

    print(classification_report(m["y_true"], m["y_pred"],
                                labels=list(range(args.num_classes)), digits=4))
    print("混淆矩阵 (行=真实, 列=预测):")
    print(confusion_matrix(m["y_true"], m["y_pred"],
                           labels=list(range(args.num_classes))))
    summary = {k: m[k] for k in ("acc", "precision", "recall", "f1", "gmean")}
    print(json.dumps(summary, indent=2))

    out = os.path.join(os.path.dirname(args.ckpt), "eval.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print("saved ->", out)


if __name__ == "__main__":
    main()
