"""Evaluate a fixed checkpoint with the archived full-image metrics."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import BoundaryDataset
from models import config, load_model
from metrics import image_metrics, summarize_images


def write_rows(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(name, weights, root, split, output, device):
    cfg = config(name)
    protocol = cfg["evaluation"]
    dataset = BoundaryDataset(root, split, cfg["dataset"])
    loader = DataLoader(dataset, batch_size=protocol["batch_size"], shuffle=False,
                        num_workers=0, pin_memory=device == "cuda")
    model = load_model(name, weights, device)
    rows = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        probabilities = logits.float().sigmoid().cpu().numpy()[:, 0]
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite prediction")
        for i, sid in enumerate(batch["id"]):
            mask = probabilities[i] >= protocol["probability_threshold"]
            gt = batch["band"][i, 0].numpy() > 0.5
            row = image_metrics(name, sid, mask.astype(np.uint8), gt.astype(np.uint8),
                                int(batch["has_boundary"][i]), protocol["tolerance_px"])
            rows.append(row)
    summary = summarize_images(rows, "model")[0]
    result = {"model": name, "split": split, "images": len(rows),
              "IoU": summary["all_iou"], "Dice": summary["all_dice"],
              "PosBF1": summary["boundary_f1_positive"], "PMBE": summary["pmbe_positive"],
              "CMBE": summary["cmbe_positive"], "Coverage": summary["row_coverage_positive"],
              "Continuity": summary["continuity_positive"],
              "PosEmpty": sum(r["prediction_empty"] for r in rows if r["has_boundary"]),
              "NegFP": sum(1 for r in rows if not r["has_boundary"] and not r["prediction_empty"]),
              "PosEmptyRate": summary["positive_zero_prediction_rate"],
              "NegFPRate": summary["negative_false_positive_rate"]}
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "per_image.csv", rows)
    write_rows(output / "summary.csv", [result])
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["A0", "A4"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test_dev", "final_test"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.model, args.weights, args.data, args.split, args.out, args.device)
