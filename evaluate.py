import argparse
import json
from pathlib import Path


def evaluate_fold(blocks, fold, weights, config, device, amp_dtype, enable_flash, workers):
    import numpy as np
    from torch.utils.data import DataLoader

    from dfc2018_inference.blocks import collate_one
    from dfc2018_inference.metrics import block_confusion, summarize
    from dfc2018_inference.runtime import load_model, predict

    loader = DataLoader(
        blocks, batch_size=1, shuffle=False, collate_fn=collate_one,
        num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0,
    )
    print(f"Fold {fold}: loading {weights.name} for {len(blocks)} validation blocks", flush=True)
    model = load_model(weights, fold, config, device, enable_flash)
    num_classes = config["model"]["num_classes"]
    ignore_index = config["runtime"]["ignore_index"]
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    evaluated = 0

    for index, (inputs, labels) in enumerate(loader, start=1):
        if (labels != ignore_index).any().item():
            preds = predict(model, inputs, device, amp_dtype)
            confusion += block_confusion(labels.numpy(), preds.numpy(), num_classes, ignore_index)
            evaluated += 1
        if index % 20 == 0 or index == len(blocks):
            print(f"Fold {fold}: {index}/{len(blocks)} blocks", flush=True)

    if not evaluated:
        raise ValueError(f"Fold {fold} contains no labeled validation points after voxelization")

    result = {
        "fold": fold,
        "checkpoint": weights.name,
        "checkpoint_sha256": config["weights"][f"fold{fold}"]["sha256"],
        "total_blocks": len(blocks),
        "evaluated_blocks": evaluated,
        "labeled_voxels": int(confusion.sum()),
        **summarize(confusion),
    }
    return confusion, result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the two DFC2018 out-of-fold checkpoints.")
    parser.add_argument("--data-root", required=True, type=Path, help="Parent of dfc2018_fold1 and dfc2018_fold2")
    parser.add_argument("--fold1-weights", required=True, type=Path)
    parser.add_argument("--fold2-weights", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dfc2018_oof"))
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker count")
    parser.add_argument("--disable-flash", action="store_true", help="Use the non-FlashAttention path")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")

    import numpy as np
    import torch

    from dfc2018_inference.blocks import ValidationBlocks
    from dfc2018_inference.metrics import summarize
    from dfc2018_inference.runtime import configure_device, load_config, seed_runtime

    config = load_config()
    seed = config["runtime"]["seed"]
    seed_runtime(seed)
    device, amp_dtype, enable_flash = configure_device(config, args.device, args.disable_flash)
    fold1 = ValidationBlocks(args.data_root, 1)
    fold2 = ValidationBlocks(args.data_root, 2)
    common = (config, device, amp_dtype, enable_flash, args.workers)
    fold1_confusion, fold1_result = evaluate_fold(fold1, 1, args.fold1_weights, *common)
    fold2_confusion, fold2_result = evaluate_fold(fold2, 2, args.fold2_weights, *common)
    confusion = fold1_confusion + fold2_confusion

    report = {
        "dataset": config["dataset"],
        "model": "RSMF + CGRI",
        "model_variant": config["model_variant"],
        "mode": "Two-fold out-of-fold validation; metrics from the summed confusion matrix",
        "num_classes": config["model"]["num_classes"],
        "ignore_index": config["runtime"]["ignore_index"],
        "runtime": {
            "device": str(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "amp_dtype": str(amp_dtype) if amp_dtype else None,
            "flash_attention_requested": enable_flash,
            "seed": seed,
        },
        **summarize(confusion),
        "fold1": fold1_result,
        "fold2": fold2_result,
        "num_total_samples": fold1_result["evaluated_blocks"] + fold2_result["evaluated_blocks"],
        "confusion_matrix": confusion.tolist(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "cv2_oof_val_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.save(args.output_dir / "merged_confusion_matrix.npy", confusion)
    print(f"OA {report['OA']:.6f} | mIoU {report['mIoU']:.6f} | mF1 {report['mF1']:.6f}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
