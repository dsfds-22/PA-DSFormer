"""Read public LabelMe files in CSV order and render the 12-pixel band."""
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

def draw_lines(size, polylines, thickness):
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    for points in polylines:
        if len(points) < 2:
            continue
        pts = np.asarray(points, dtype=np.float32)
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        pts = np.rint(pts).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            mask,
            [pts],
            isClosed=False,
            color=255,
            thickness=thickness,
            lineType=cv2.LINE_8,
        )
    return mask

def extract_boundary_polylines(data, labels):
    label_set = set(labels)
    polylines = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        shape_type = str(shape.get("shape_type", "")).strip()
        if label not in label_set:
            continue
        if shape_type != "linestrip":
            continue
        points = shape.get("points", [])
        cleaned = []
        for point in points:
            if isinstance(point, list) and len(point) >= 2:
                cleaned.append([float(point[0]), float(point[1])])
        if len(cleaned) >= 2:
            polylines.append(cleaned)
    return polylines


def records(root, split):
    root = Path(root)
    if split not in ("train", "val", "test_dev", "final_test"):
        raise ValueError(split)
    final = split == "final_test"
    group = "final_test" if final else "development"
    filename = "test" if split in ("test_dev", "final_test") else split
    manifest = root / "protocols" / group / "splits" / (filename + ".csv")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {manifest}")
    if split == "train":
        # Apply the author-confirmed pre-training exclusion to the public v1.0 CSV.
        excluded = [row for row in rows if row["sample_id"] == "041_000339"]
        if len(excluded) != 1 or int(excluded[0]["has_boundary"]) != 1:
            raise ValueError("Expected positive 041_000339 in the original training CSV")
        rows = [row for row in rows if row["sample_id"] != "041_000339"]
    expected = {"train": (3001, 2375), "val": (524, 343),
                "test_dev": (601, 541), "final_test": (300, 208)}
    counts = len(rows), sum(int(row["has_boundary"]) for row in rows)
    if counts != expected[split]:
        raise ValueError(f"Unexpected (total, positive) for {split}: {counts}")
    for row in rows:
        sid = row["sample_id"]
        if final:
            directory = root / "final_test_labelme" / row["prefix"]
        else:
            directory = root / "development_labelme" / ("test" if split == "test_dev" else "train_val")
        row["image"] = directory / (sid + ".jpg")
        row["annotation"] = directory / (sid + ".json")
        for key in ("image", "annotation"):
            if not row[key].is_file():
                raise FileNotFoundError(row[key])
    return rows


def image_tensor(image, mean, std):
    pixels = np.array(image, dtype=np.uint8)
    if pixels.shape != (450, 800, 3):
        raise ValueError("Expected an 800 x 450 RGB image")
    return (torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0 - mean) / std


class BoundaryDataset(Dataset):
    def __init__(self, root, split, cfg):
        self.rows = records(root, split)
        self.train = split == "train"
        self.mean = torch.tensor(cfg["image_mean"]).view(3, 1, 1)
        self.std = torch.tensor(cfg["image_std"]).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def _augment_basic(self, image):
        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.5:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
        if random.random() < 0.3:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
        return image


    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(row["image"]).convert("RGB")
        if self.train:
            image = self._augment_basic(image)
        annotation = json.loads(row["annotation"].read_text(encoding="utf-8-sig"))
        lines = extract_boundary_polylines(annotation, ["right_boundary", "emergency_outer_boundary"])
        mask = draw_lines(image.size, lines, thickness=12)
        if bool(mask.any()) != bool(int(row["has_boundary"])):
            raise ValueError(f"Label mismatch for {row['sample_id']}")
        band = torch.from_numpy(mask).unsqueeze(0).float() / 255.0
        return {"image": image_tensor(image, self.mean, self.std), "band": band,
                "valid": torch.ones_like(band), "id": row["sample_id"],
                "has_boundary": int(row["has_boundary"])}


def build_train_sampler(dataset, sampling_cfg, seed):
    mode = str(sampling_cfg.get("mode", "random")).lower()
    if mode in {"random", "shuffle", "none", "off"}:
        return None, None
    if mode != "sqrt_scene":
        raise ValueError(f"Unsupported sampling mode: {mode}")

    group_fields = sampling_cfg.get(
        "group_fields",
        ["reviewed_segment_id", "capture_session", "prefix"],
    )
    group_keys = []
    for row in dataset.rows:
        group_key = ""
        for field in group_fields:
            value = str(row.get(field, "")).strip()
            if value:
                group_key = f"{field}:{value}"
                break
        if not group_key:
            group_key = f"sample:{row.get('sample_id', len(group_keys))}"
        group_keys.append(group_key)

    group_counts = Counter(group_keys)
    weights = torch.tensor(
        [1.0 / math.sqrt(group_counts[key]) for key in group_keys],
        dtype=torch.double,
    )
    num_samples = int(sampling_cfg.get("num_samples", 0)) or len(dataset)
    replacement = bool(sampling_cfg.get("replacement", True))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=replacement,
        generator=generator,
    )
    stats = {
        "mode": mode,
        "groups": len(group_counts),
        "num_samples": num_samples,
        "replacement": replacement,
        "smallest_group": min(group_counts.values()),
        "largest_group": max(group_counts.values()),
        "group_fields": list(group_fields),
    }
    return sampler, stats
