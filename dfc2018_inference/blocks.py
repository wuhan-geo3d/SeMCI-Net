from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from numpy._core.multiarray import _reconstruct
except ImportError:
    from numpy.core.multiarray import _reconstruct


COLOR_MEAN = np.array([
    5.95832267, 103.99801753, 107.77209115, 105.35081159,
    1.68420425, 13.95481096, 15.90716439, 14.53259999,
    14.91907553, 17.09159584, 15.01638706, 10.67872218,
], dtype=np.float32)
COLOR_STD = np.array([
    4.87105992, 61.01230628, 59.46379337, 59.85869093,
    0.49604423, 9.71828142, 11.09122455, 11.05826462,
    9.03584967, 8.09769255, 6.92860737, 4.84893760,
], dtype=np.float32)
NUMPY_BLOCK_GLOBALS = [
    np.ndarray,
    np.dtype,
    (_reconstruct, "numpy.core.multiarray._reconstruct"),
    (_reconstruct, "numpy._core.multiarray._reconstruct"),
    *(type(np.dtype(dtype)) for dtype in (
        "float16", "float32", "float64", "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64", "bool",
    )),
]


@dataclass
class Block:
    inputs: dict[str, torch.Tensor]
    labels: torch.Tensor | None
    source_indices: np.ndarray
    source_coords: np.ndarray


def read_block(path: Path, *, require_labels: bool = False) -> Block:
    suffix = path.suffix.lower()
    if suffix == ".pth":
        # Historical data blocks store numerical NumPy arrays inside torch.save files.
        with torch.serialization.safe_globals(NUMPY_BLOCK_GLOBALS):
            data = torch.load(path, map_location="cpu", weights_only=True)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            data = dict(arrays)
    else:
        raise ValueError(f"Expected a .pth or .npz point block, got {path}")

    try:
        return prepare_block(data, require_labels=require_labels)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def fnv_hash_vec(grid_coord: np.ndarray) -> np.ndarray:
    grid_coord = grid_coord.astype(np.uint64, copy=False)
    hashes = np.full(len(grid_coord), np.uint64(14695981039346656037), dtype=np.uint64)
    for column in grid_coord.T:
        hashes ^= column
        hashes *= np.uint64(1099511628211)
    return hashes


def prepare_block(data: dict, *, require_labels: bool = False) -> Block:
    required = {"coord", "color", "semantic_gt"} if require_labels else {"coord", "color"}
    if not isinstance(data, dict) or not required.issubset(data):
        raise ValueError(f"Expected a point-block dictionary with fields {', '.join(sorted(required))}")

    coord = np.asarray(data["coord"], dtype=np.float32)
    color = np.asarray(data["color"], dtype=np.float32)
    if coord.ndim != 2 or coord.shape[1] != 3 or len(coord) == 0:
        raise ValueError(f"coord must have shape [N, 3] with N > 0, got {coord.shape}")
    if color.shape != (len(coord), 12):
        raise ValueError(f"color must have shape [{len(coord)}, 12], got {color.shape}")
    if not (np.isfinite(coord).all() and np.isfinite(color).all()):
        raise ValueError("coord and color must contain finite values")

    # Match CenterShift and GridSample(mode="val") from the reference evaluation.
    x_min, y_min, z_min = coord.min(axis=0)
    x_max, y_max, _ = coord.max(axis=0)
    shift = np.array([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0, z_min], dtype=coord.dtype)
    centered = coord - shift
    grid = np.floor(centered / np.array(0.1)).astype(np.int64)
    grid -= grid.min(axis=0)
    hashes = fnv_hash_vec(grid)
    order = hashes.argsort(kind="mergesort")
    _, first = np.unique(hashes[order], return_index=True)
    source_indices = order[first]

    selected_coord = centered[source_indices]
    selected_color = (color[source_indices] - COLOR_MEAN) / (COLOR_STD + 1e-6)
    inputs = {
        "coord": torch.from_numpy(selected_coord),
        "grid_coord": torch.from_numpy(grid[source_indices]),
        "feat": torch.from_numpy(np.concatenate((selected_coord, selected_color), axis=1)),
        "offset": torch.tensor([len(source_indices)], dtype=torch.long),
    }

    labels = None
    if "semantic_gt" in data:
        semantic_gt = np.asarray(data["semantic_gt"], dtype=np.int64).reshape(-1)
        if len(semantic_gt) != len(coord):
            raise ValueError("semantic_gt must contain one label per input point")
        labels = torch.from_numpy(semantic_gt[source_indices])

    source_coords = np.asarray(data.get("original_coord", data["coord"]))
    if source_coords.shape != coord.shape:
        raise ValueError("original_coord must have the same shape as coord")
    return Block(inputs, labels, source_indices, source_coords[source_indices])


class ValidationBlocks(Dataset):
    def __init__(self, data_root: Path, fold: int):
        fold_dir = data_root / f"dfc2018_fold{fold}" / "val"
        self.paths = sorted(fold_dir.glob("*.pth"))
        if not self.paths:
            raise FileNotFoundError(f"No .pth validation blocks found in {fold_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Block:
        return read_block(self.paths[index], require_labels=True)


def collate_one(blocks: list[Block]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    block = blocks[0]
    return block.inputs, block.labels
