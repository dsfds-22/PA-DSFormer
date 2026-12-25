"""Archived full-image boundary metrics and their positive/negative denominators."""
import math

import cv2
import numpy as np

def mask_boundary(mask, kernel_size=3):
    if mask.max() == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    boundary = (mask.astype(np.uint8) - eroded) > 0
    return boundary.astype(np.uint8)


def nearest_distances(source_boundary, target_boundary):
    if source_boundary.sum() == 0:
        return np.array([], dtype=np.float32)
    if target_boundary.sum() == 0:
        height, width = source_boundary.shape
        diag = math.hypot(height, width)
        return np.full(int(source_boundary.sum()), diag, dtype=np.float32)

    target_inv = (1 - target_boundary.astype(np.uint8)) * 255
    dist = cv2.distanceTransform(target_inv, cv2.DIST_L2, 3)
    return dist[source_boundary.astype(bool)].astype(np.float32)


def boundary_metrics(pred_mask, gt_mask, tolerance):
    pred_boundary = mask_boundary(pred_mask)
    gt_boundary = mask_boundary(gt_mask)
    pred_count = int(pred_boundary.sum())
    gt_count = int(gt_boundary.sum())

    if pred_count == 0 and gt_count == 0:
        return {
            "boundary_precision": 1.0,
            "boundary_recall": 1.0,
            "boundary_f1": 1.0,
            "mean_boundary_error": 0.0,
            "max_boundary_error": 0.0,
            "pred_boundary_pixels": 0,
            "gt_boundary_pixels": 0,
        }
    if pred_count == 0 or gt_count == 0:
        height, width = pred_mask.shape
        diag = math.hypot(height, width)
        return {
            "boundary_precision": 0.0,
            "boundary_recall": 0.0,
            "boundary_f1": 0.0,
            "mean_boundary_error": diag,
            "max_boundary_error": diag,
            "pred_boundary_pixels": pred_count,
            "gt_boundary_pixels": gt_count,
        }

    pred_to_gt = nearest_distances(pred_boundary, gt_boundary)
    gt_to_pred = nearest_distances(gt_boundary, pred_boundary)

    precision = float((pred_to_gt <= tolerance).mean()) if pred_to_gt.size else 0.0
    recall = float((gt_to_pred <= tolerance).mean()) if gt_to_pred.size else 0.0
    denom = precision + recall
    f1 = 0.0 if denom == 0 else float(2.0 * precision * recall / denom)

    both = np.concatenate([pred_to_gt, gt_to_pred])
    return {
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "mean_boundary_error": float(both.mean()) if both.size else 0.0,
        "max_boundary_error": float(both.max()) if both.size else 0.0,
        "pred_boundary_pixels": pred_count,
        "gt_boundary_pixels": gt_count,
    }


def boundary_continuity_metrics(pred_mask, gt_mask, tolerance):
    """Measure matched-row coverage and the longest continuous matched run.

    A GT-valid row is matched when at least one GT boundary pixel is within
    ``tolerance`` pixels of the predicted boundary. Continuity is the longest
    run of consecutive matched image rows divided by the GT-valid row count.
    """

    pred_boundary = mask_boundary(pred_mask)
    gt_boundary = mask_boundary(gt_mask)
    gt_rows = np.flatnonzero(gt_boundary.any(axis=1))

    if gt_rows.size == 0:
        value = 1.0 if pred_boundary.sum() == 0 else 0.0
        return {
            "row_coverage": value,
            "continuity_rate": value,
            "gt_valid_rows": 0,
            "matched_rows": 0,
            "longest_matched_run": 0,
        }
    if pred_boundary.sum() == 0:
        return {
            "row_coverage": 0.0,
            "continuity_rate": 0.0,
            "gt_valid_rows": int(gt_rows.size),
            "matched_rows": 0,
            "longest_matched_run": 0,
        }

    pred_inv = (1 - pred_boundary.astype(np.uint8)) * 255
    distance_to_prediction = cv2.distanceTransform(
        pred_inv, cv2.DIST_L2, 3
    )
    matched_flags = []
    for row in gt_rows:
        row_distances = distance_to_prediction[row][
            gt_boundary[row].astype(bool)
        ]
        matched_flags.append(
            bool(row_distances.size and row_distances.min() <= tolerance)
        )

    matched_count = int(sum(matched_flags))
    longest_run = 0
    current_run = 0
    previous_row = None
    for row, matched in zip(gt_rows.tolist(), matched_flags):
        if matched and (previous_row is None or row == previous_row + 1):
            current_run += 1
        elif matched:
            current_run = 1
        else:
            current_run = 0
        longest_run = max(longest_run, current_run)
        previous_row = row

    return {
        "row_coverage": matched_count / float(gt_rows.size),
        "continuity_rate": longest_run / float(gt_rows.size),
        "gt_valid_rows": int(gt_rows.size),
        "matched_rows": matched_count,
        "longest_matched_run": int(longest_run),
    }

def mean(values):
    values = [float(value) for value in values if value not in ("", None)]
    return sum(values) / len(values) if values else None

def overlap_metrics(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    total = int(pred.sum() + gt.sum())
    iou = 1.0 if union == 0 else intersection / float(union)
    dice = 1.0 if total == 0 else 2.0 * intersection / float(total)
    return iou, dice


def image_metrics(model_name, sample_id, pred_mask, gt_mask, has_boundary, tolerance):
    image_rows = []
    prefix = sample_id.split("_", 1)[0]
    image_diagonal = math.hypot(*gt_mask.shape)
    iou, dice = overlap_metrics(pred_mask, gt_mask)
    full_boundary = boundary_metrics(pred_mask, gt_mask, tolerance)
    full_continuity = boundary_continuity_metrics(
        pred_mask, gt_mask, tolerance
    )
    image_rows.append(
        {
            "model": model_name,
            "sample_id": sample_id,
            "prefix": prefix,
            "has_boundary": has_boundary,
            "prediction_missing": 0,
            "prediction_empty": int(pred_mask.sum() == 0),
            "gt_pixels": int(gt_mask.sum()),
            "pred_pixels": int(pred_mask.sum()),
            "iou": iou,
            "dice": dice,
            "boundary_precision": full_boundary["boundary_precision"],
            "boundary_recall": full_boundary["boundary_recall"],
            "boundary_f1": full_boundary["boundary_f1"],
            "mean_boundary_error": full_boundary[
                "mean_boundary_error"
            ],
            "max_boundary_error": full_boundary["max_boundary_error"],
            "penalized_mean_boundary_error": full_boundary[
                "mean_boundary_error"
            ],
            "conditional_mean_boundary_error": (
                full_boundary["mean_boundary_error"]
                if pred_mask.sum() > 0 and gt_mask.sum() > 0
                else None
            ),
            "penalized_max_boundary_error": full_boundary[
                "max_boundary_error"
            ],
            "conditional_max_boundary_error": (
                full_boundary["max_boundary_error"]
                if pred_mask.sum() > 0 and gt_mask.sum() > 0
                else None
            ),
            "penalized_normalized_mbe": (
                full_boundary["mean_boundary_error"] / image_diagonal
            ),
            "conditional_normalized_mbe": (
                full_boundary["mean_boundary_error"] / image_diagonal
                if pred_mask.sum() > 0 and gt_mask.sum() > 0
                else None
            ),
            "row_coverage": full_continuity["row_coverage"],
            "continuity_rate": full_continuity["continuity_rate"],
        }
    )
    return image_rows[0]


def summarize_images(rows, group_field):
    groups = {}
    for row in rows:
        key = (row["model"], row[group_field])
        groups.setdefault(key, []).append(row)

    output = []
    for (model, group), items in sorted(groups.items()):
        positives = [row for row in items if row["has_boundary"] == 1]
        negatives = [row for row in items if row["has_boundary"] == 0]
        detected_positives = [
            row for row in positives if row["prediction_empty"] == 0
        ]
        output.append(
            {
                "model": model,
                "group": group,
                "samples": len(items),
                "positive_samples": len(positives),
                "negative_samples": len(negatives),
                "all_iou": mean(row["iou"] for row in items),
                "all_dice": mean(row["dice"] for row in items),
                "positive_iou": mean(row["iou"] for row in positives),
                "positive_dice": mean(row["dice"] for row in positives),
                "positive_zero_prediction_rate": (
                    mean(row["prediction_empty"] for row in positives)
                ),
                "negative_false_positive_rate": (
                    mean(
                        int(row["pred_pixels"] > 0)
                        for row in negatives
                    )
                ),
                "boundary_f1_positive": mean(
                    row["boundary_f1"] for row in positives
                ),
                "boundary_precision_positive": mean(
                    row["boundary_precision"] for row in positives
                ),
                "boundary_recall_positive": mean(
                    row["boundary_recall"] for row in positives
                ),
                "mean_boundary_error_positive": mean(
                    row["mean_boundary_error"] for row in positives
                ),
                "max_boundary_error_positive": mean(
                    row["max_boundary_error"] for row in positives
                ),
                "pmbe_positive": mean(
                    row["penalized_mean_boundary_error"]
                    for row in positives
                ),
                "cmbe_positive": mean(
                    row["conditional_mean_boundary_error"]
                    for row in detected_positives
                ),
                "pmaxbe_positive": mean(
                    row["penalized_max_boundary_error"]
                    for row in positives
                ),
                "cmaxbe_positive": mean(
                    row["conditional_max_boundary_error"]
                    for row in detected_positives
                ),
                "pnmbe_positive": mean(
                    row["penalized_normalized_mbe"]
                    for row in positives
                ),
                "cnmbe_positive": mean(
                    row["conditional_normalized_mbe"]
                    for row in detected_positives
                ),
                "row_coverage_positive": mean(
                    row["row_coverage"] for row in positives
                ),
                "continuity_positive": mean(
                    row["continuity_rate"] for row in positives
                ),
            }
        )
    return output
