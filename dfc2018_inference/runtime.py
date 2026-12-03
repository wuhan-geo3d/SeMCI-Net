from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "dfc2018_rsmf_cgri.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def seed_runtime(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_device(config: dict, name: str, disable_flash: bool):
    device = torch.device(name)
    if device.type != "cuda":
        raise ValueError("The model's sparse convolutions require a CUDA device")

    settings = config["runtime"]
    torch.backends.cudnn.benchmark = settings["benchmark"] and not settings["deterministic"]
    torch.backends.cudnn.deterministic = settings["deterministic"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch installation and NVIDIA driver.")

    with torch.cuda.device(device):
        amp_dtype = torch.bfloat16 if settings["use_amp"] and torch.cuda.is_bf16_supported() else None
    if settings["use_tf32"]:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    enable_flash = config["model"]["enable_flash"] and not disable_flash
    if enable_flash and amp_dtype is None:
        raise RuntimeError("This checkpoint's FlashAttention setup needs CUDA BF16. Use --disable-flash for a smoke test.")
    return device, amp_dtype, enable_flash


def load_model(path: Path, fold: int, config: dict, device: torch.device, enable_flash: bool):
    from .model import UnifiedPointTransformerV3, flash_attn

    if enable_flash and flash_attn is None:
        raise RuntimeError("Install FlashAttention for benchmark evaluation or use --disable-flash for a smoke test.")

    expected = config["weights"][f"fold{fold}"]["sha256"]
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{path}: SHA-256 does not match the released RSMF + CGRI Fold {fold} checkpoint")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)

    checkpoint_config = checkpoint["train_config"]
    if checkpoint_config["fold"] != fold or checkpoint_config["coba_ablation_mode"] != config["model_variant"]:
        raise ValueError(f"{path}: checkpoint metadata does not match Fold {fold} and {config['model_variant']}")

    model_kwargs = dict(config["model"], enable_flash=enable_flash)
    model = UnifiedPointTransformerV3(**model_kwargs)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device)


def predict(model, inputs: dict[str, torch.Tensor], device: torch.device, amp_dtype):
    batch = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
    autocast = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else nullcontext()
    with torch.no_grad(), torch.cuda.device(device), autocast:
        logits = model(batch)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Model returned non-finite logits")
    return logits.argmax(dim=1).cpu()
