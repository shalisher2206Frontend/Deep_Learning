"""Load trained weights and predict the class of any photo.

  python src/predict.py --weights runs/finetune_aug_seed0/best.pt my_photo.jpg
  python src/predict.py --weights runs/finetune_aug_seed0/best.pt --threshold 0.8 my_photo.jpg
"""
import argparse

import torch

from common import get_transforms, load_image
from models import build_model


def load_model(weights_path, device="cpu"):
    ckpt = torch.load(weights_path, map_location=device)
    # pretrained=False: we load OUR weights right after, so no download is needed.
    model = build_model(ckpt["model"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()            # eval mode: dropout off, batch norm fixed
    return model, ckpt["classes"]


@torch.no_grad()
def predict_probs(model, classes, image_path, device="cpu"):
    x = get_transforms(train=False, augment=False)(load_image(image_path))
    logits = model(x.unsqueeze(0).to(device))       # add a batch dimension: 1x3x224x224
    probs = torch.softmax(logits, dim=1)[0]         # scores -> probabilities that sum to 1
    return dict(zip(classes, probs.tolist()))


def decide(probs, threshold=0.0):
    """Best class, or 'not sure' if the best probability is below the threshold."""
    best = max(probs, key=probs.get)
    return best if probs[best] >= threshold else "not sure"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--threshold", type=float, default=0.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(args.weights, device)
    for path in args.images:
        probs = predict_probs(model, classes, path, device)
        top3 = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        top3_text = ", ".join(f"{c} tenge {p:.1%}" for c, p in top3)
        print(f"{path}: {decide(probs, args.threshold)}   (top 3: {top3_text})")


if __name__ == "__main__":
    main()
