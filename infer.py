import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict DFC2018 labels for a point block.")
    parser.add_argument("--input", required=True, type=Path, help="Input .pth or .npz point block")
    parser.add_argument("--weights", required=True, type=Path, help="Official checkpoint for the selected fold")
    parser.add_argument("--fold", choices=(1, 2), required=True, type=int)
    parser.add_argument("--output", required=True, type=Path, help="Destination .npz file")
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--disable-flash", action="store_true", help="Use the non-FlashAttention path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must end in .npz")

    import numpy as np

    from dfc2018_inference.blocks import read_block
    from dfc2018_inference.runtime import configure_device, load_config, load_model, predict, seed_runtime

    config = load_config()
    seed_runtime(config["runtime"]["seed"])
    device, amp_dtype, enable_flash = configure_device(config, args.device, args.disable_flash)
    block = read_block(args.input)
    model = load_model(args.weights, args.fold, config, device, enable_flash)
    labels = predict(model, block.inputs, device, amp_dtype).numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez(stream, pred=labels, coord=block.source_coords, input_indices=block.source_indices)
    print(f"Wrote {len(labels)} voxel representative predictions to {args.output}")


if __name__ == "__main__":
    main()
