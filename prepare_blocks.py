"""Build DFC2018 validation blocks from aligned HyperPointFormer NumPy scenes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


BLOCK_SIZE = 75.0
MIN_POINTS = 1000


def make_blocks(scene_path: Path, val_dir: Path, seed: int) -> int:
    import numpy as np
    import torch

    if val_dir.exists():
        raise FileExistsError(f"Use a new validation directory. Already exists: {val_dir}")
    scene = np.load(scene_path, mmap_mode="r", allow_pickle=False)
    if scene.ndim != 2 or scene.shape[1] != 16 or len(scene) == 0:
        raise ValueError("Expected an aligned scene with XYZ, 12 features, and a label column")

    x, y = scene[:, 0], scene[:, 1]
    x_min, y_min = x.min(), y.min()
    x_max, y_max = x.max(), y.max()
    x_count = max(1, int(np.ceil((x_max - x_min - BLOCK_SIZE) / BLOCK_SIZE) + 1))
    y_count = max(1, int(np.ceil((y_max - y_min - BLOCK_SIZE) / BLOCK_SIZE) + 1))
    rng = np.random.RandomState(seed)

    val_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=val_dir.parent) as temp_dir:
        blocks_dir = Path(temp_dir) / "val"
        blocks_dir.mkdir()
        count = 0
        for y_index in range(y_count):
            upper_y = min(y_min + (y_index + 1) * BLOCK_SIZE, y_max)
            y_mask = (y >= upper_y - BLOCK_SIZE) & (y <= upper_y)
            for x_index in range(x_count):
                upper_x = min(x_min + (x_index + 1) * BLOCK_SIZE, x_max)
                idx = np.flatnonzero(y_mask & (x >= upper_x - BLOCK_SIZE) & (x <= upper_x))
                if len(idx) < MIN_POINTS:
                    continue
                rng.shuffle(idx)
                rows = scene[idx]
                labels = rows[:, -1].astype(np.int64)
                if np.any(labels != rows[:, -1]) or np.any((labels < 0) | (labels > 18)):
                    raise ValueError("Expected original DFC2018 labels 0–18")
                block = {
                    "coord": torch.from_numpy(np.ascontiguousarray(rows[:, :3])),
                    "color": torch.from_numpy(rows[:, 3:-1].astype(np.float32) / 255.0),
                    "semantic_gt": torch.from_numpy(labels - 1),
                }
                torch.save(block, blocks_dir / f"Block_{count}.pth")
                count += 1
        if not count:
            raise ValueError("The input produced no validation blocks")
        blocks_dir.rename(val_dir)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Aligned Train_Fold_1.npy or Train_Fold_2.npy")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--validation-fold", required=True, type=int, choices=(1, 2))
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffling rows within blocks")
    args = parser.parse_args()
    val_dir = args.data_root / f"dfc2018_fold{args.validation_fold}" / "val"
    count = make_blocks(args.input, val_dir, args.seed)
    print(f"Wrote {count} validation blocks to {val_dir}")


if __name__ == "__main__":
    main()
