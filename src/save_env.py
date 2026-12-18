"""Write the exact library versions and hardware you used.

  python src/save_env.py   -> requirements.txt (pinned) and results/environment.txt

Run it in the same place you trained (for example Colab), then commit both files.
"""
import platform
from importlib.metadata import version

import torch

from common import ROOT

PACKAGES = ["torch", "torchvision", "numpy", "pandas", "scikit-learn", "matplotlib", "pillow"]


def main():
    pins = [f"{p}=={version(p)}" for p in PACKAGES]
    (ROOT / "requirements.txt").write_text("\n".join(pins) + "\n")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    info = [f"python {platform.python_version()}", f"platform {platform.platform()}",
            f"gpu {gpu}", f"cuda {torch.version.cuda}"] + pins
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "environment.txt").write_text("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    main()
