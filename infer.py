"""Predict a binary band mask for one image or a folder."""
import argparse
from pathlib import Path

from PIL import Image
import torch

from data import image_tensor
from models import config, load_model


@torch.inference_mode()
def predict(name, weights, source, output, device):
    cfg = config(name)
    model = load_model(name, weights, device)
    mean = torch.tensor(cfg["dataset"]["image_mean"]).view(3, 1, 1)
    std = torch.tensor(cfg["dataset"]["image_std"]).view(3, 1, 1)
    paths = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if not paths or len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Supply images with unique file stems")
    output.mkdir(parents=True, exist_ok=False)
    for path in paths:
        with Image.open(path) as image:
            batch = image_tensor(image.convert("RGB"), mean, std).unsqueeze(0)
        scores = model(batch.to(device)).float().sigmoid()[0, 0]
        if not torch.isfinite(scores).all():
            raise FloatingPointError(path)
        mask = scores >= cfg["evaluation"]["probability_threshold"]
        Image.fromarray(mask.byte().cpu().numpy() * 255).save(output / (path.stem + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["A0", "A4"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    predict(args.model, args.weights, args.input, args.out, args.device)
