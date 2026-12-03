import numpy as np


def block_confusion(labels, predictions, num_classes: int, ignore_index: int) -> np.ndarray:
    valid = labels != ignore_index
    labels = labels[valid]
    predictions = predictions[valid]
    if np.any((labels < 0) | (labels >= num_classes)):
        raise ValueError(f"Expected ground-truth classes 0–{num_classes - 1} or ignore label {ignore_index}")
    bin_index = labels * num_classes + predictions
    return np.bincount(bin_index, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def summarize(confusion: np.ndarray) -> dict:
    true_positives = np.diag(confusion).astype(np.float64)
    ground_truth = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    iou = true_positives / np.maximum(ground_truth + predicted - true_positives, 1)
    precision = true_positives / np.maximum(predicted, 1)
    recall = true_positives / np.maximum(ground_truth, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    metrics = {
        "OA": round(float(true_positives.sum() / max(confusion.sum(), 1)), 6),
        "mIoU": round(float(iou.mean()), 6),
        "mAcc": round(float(recall.mean()), 6),
        "mF1": round(float(f1.mean()), 6),
        "per_class_iou": np.round(iou, 6).tolist(),
        "per_class_precision": np.round(precision, 6).tolist(),
        "per_class_recall": np.round(recall, 6).tolist(),
        "per_class_f1": np.round(f1, 6).tolist(),
    }
    metrics["F1"] = metrics["mF1"]
    metrics["per_class_acc"] = metrics["per_class_recall"]
    metrics["target_confusion_to_c08"] = {
        f"c{source:02d}_to_c08": {
            "count": int(confusion[source, 8]),
            "source_total": int(ground_truth[source]),
            "rate": round(float(confusion[source, 8] / max(ground_truth[source], 1)), 6),
        }
        for source in (11, 12, 13)
    }
    metrics["target_c11_c12_c13_mean_iou"] = round(sum(metrics["per_class_iou"][11:14]) / 3.0, 6)
    return metrics
