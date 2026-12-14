# -*- coding:utf-8 -*-
"""环境自检：依赖、CUDA、项目结构。被 run_smoke.bat 调用，也可单独运行。"""

import importlib
import os
import sys

REQUIRED = ["torch", "torchvision", "einops", "pywt", "numpy", "pandas",
            "cv2", "sklearn", "scipy", "matplotlib"]


def main():
    ok = True
    print(f"  Python : {sys.version.split()[0]}  ({sys.executable})")

    missing = []
    for mod in REQUIRED:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        ok = False
        print(f"  [X] 缺失依赖: {', '.join(missing)}")
        print("      修复: pip install -r requirements.txt")
    else:
        print(f"  [OK] 依赖齐全 ({len(REQUIRED)} 个模块)")

    try:
        import torch

        print(f"  [OK] torch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  [OK] CUDA available -> {torch.cuda.get_device_name(0)}")
        else:
            print("  [!] CUDA 不可用，将退回 CPU（慢 20~50 倍）")
    except ImportError:
        ok = False

    root = os.path.dirname(os.path.abspath(__file__))
    need = ["preprocess.py", "make_dataset.py", "train.py", "evaluate.py",
            "paper_results.py", "compare_results.py",
            "models/networks.py", "models/mymodel.py", "models/util.py"]
    absent = [f for f in need if not os.path.exists(os.path.join(root, f))]
    if absent:
        ok = False
        print(f"  [X] 缺少文件: {absent}")
    else:
        print("  [OK] 项目文件完整")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
