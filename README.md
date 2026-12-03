# SeMCI-Net

This repository provides the DFC2018 inference and evaluation code for SeMCI-Net, including the point cloud segmentation model, single-block prediction, and two-fold out-of-fold validation. The checkpoint metadata identifies the released configuration as `mcim_only`, and the evaluation report labels it `RSMF + CGRI`.

## Installation

Use a Linux environment with an NVIDIA GPU. Install PyTorch, `torch-scatter` and `spconv` builds compatible with your Python, CUDA and GPU. This example uses Python 3.11 and the PyTorch CUDA 12.8 wheels.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --only-binary=:all: --no-index \
  -f https://data.pyg.org/whl/torch-2.7.0+cu128.html 'torch-scatter==2.1.2+pt27cu128'
python -m pip install spconv-cu126==2.3.8
python -m pip install -r requirements.txt
```

For benchmark evaluation, install FlashAttention and use CUDA BF16. Building the extension requires a matching CUDA toolkit and compiler. The recorded evaluation environment used Python 3.11.14, PyTorch `2.12.0.dev20260226+cu128` and FlashAttention 2.8.3.

```bash
python -m pip install packaging ninja psutil
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

For a CUDA smoke test without the FlashAttention extension, pass `--disable-flash`. Differences in attention kernels, precision, and block ordering can affect the scores. For installation details, see [PyTorch](https://pytorch.org/get-started/previous-versions/), [PyG extensions](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html), [spconv](https://github.com/traveller59/spconv), and [FlashAttention](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3).

Single-block prediction and evaluation of one original block per fold were smoke-tested on an NVIDIA RTX 5060 Laptop GPU with PyTorch `2.7.1+cu128` and `--disable-flash`.

## Checkpoints

Place the two original checkpoint files in `checkpoints/`. The inference commands check each file's SHA-256 and fold, then load its parameters strictly against the model. The hashes and model settings are in [the inference configuration](configs/dfc2018_rsmf_cgri.json).

| File | Validation split |
| --- | --- |
| `my_model_fold1_best.pth` | `dfc2018_fold1/val` |
| `my_model_fold2_best.pth` | `dfc2018_fold2/val` |

## Data

Obtain the data through the [2018 IEEE GRSS Data Fusion Contest](https://www.grss-ieee.org/community/technical-committees/2018-ieee-grss-data-fusion-contest/). Evaluation expects the prepared validation blocks in this layout.

```text
data/
├── dfc2018_fold1/val/Block_*.pth
└── dfc2018_fold2/val/Block_*.pth
```

The loader expects these fields in each block.

| Field | Shape | Description |
| --- | --- | --- |
| `coord` | `N × 3` | XYZ coordinates in meters |
| `color` | `N × 12` | Aligned multimodal features in their original scene-column order |
| `semantic_gt` | `N` or `N × 1` | Ground truth required for evaluation. Class IDs are `0–17` and `-1` is ignored. |
| `original_coord` | `N × 3` | Optional source coordinates for exporting predictions |

The model concatenates centered XYZ with the normalized 12 features. The geometry branch receives the first 7 resulting columns and the spectral branch receives the last 8. Prepared block features undergo standardization in the loader. The voxel step keeps the first input row per 0.1 m voxel in stable FNV hash order.

If you already have the aligned 16-column NumPy scenes from the [HyperPointFormer DFC2018 workflow](https://github.com/aldinorizaldy/hyperpointformer), build compatible validation blocks with the commands below. The script applies 75 m XY tiling, the feature scale of `1/255`, and the label mapping `0 → -1`, `1–18 → 0–17`. Use the original prepared blocks and row order when comparing with the original benchmark numbers, since rebuilding can change which point represents a voxel.

```bash
python prepare_blocks.py --input Train_Fold_2.npy --data-root data --validation-fold 1
python prepare_blocks.py --input Train_Fold_1.npy --data-root data --validation-fold 2
```

## Single-block inference

```bash
python infer.py --input data/dfc2018_fold1/val/Block_0.pth \
  --fold 1 --weights checkpoints/my_model_fold1_best.pth \
  --device cuda:0 --output outputs/block_predictions.npz
```

Single-block inference accepts `.pth` and `.npz` inputs and can run with `coord` and `color` alone. The output contains `pred`, `coord`, and `input_indices` for the selected voxel representatives. `input_indices` maps output rows to rows in the supplied block.

## Two-fold validation

```bash
python evaluate.py --data-root data \
  --fold1-weights checkpoints/my_model_fold1_best.pth \
  --fold2-weights checkpoints/my_model_fold2_best.pth \
  --device cuda:0 --output-dir outputs/dfc2018_oof
```

Each checkpoint evaluates its corresponding held-out split. The evaluator sums both confusion matrices and computes overall accuracy, mean IoU, mean class accuracy and mean F1 from the sum. It writes `cv2_oof_val_summary.json` and `merged_confusion_matrix.npy`. The JSON includes the fold-level metrics and the runtime settings.

The mean metrics cover all 18 classes. Ground-truth points labeled `-1` are ignored after voxel sampling.

See [third-party notices](THIRD_PARTY_NOTICES.md) for code attribution.
