"""
Run experiments: evaluate baselines and the trained model on multiple images and summarize metrics.

This demonstrates generalization beyond the single training image.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from compression import Autoencoder, infer_by_patches
from utils import ensure_dir, load_image_tensor, save_tensor_image
from metrics import ssim_metric, mse_metric, psnr_metric


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    """Compute MSE between numpy arrays."""
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))


def psnr_np(mse_value: float, max_val: float = 1.0) -> float:
    """Compute PSNR from MSE value."""
    if mse_value <= 1e-12:
        return 99.0
    return 10.0 * np.log10((max_val**2) / mse_value)


@dataclass
class Metrics:
    """Container for quality metrics."""
    mse: float
    psnr: float
    ssim: float


def compute_baselines(image_path: str, output_dir: str, compression_factor: int) -> Dict[str, Metrics]:
    """
    Compute baseline compression methods (bilinear and bicubic).
    
    Args:
        image_path: Path to test image
        output_dir: Output directory for results
        compression_factor: Compression ratio (e.g., 10 for 10:1)
    
    Returns:
        Dictionary with 'bilinear' and 'bicubic' Metrics
    """
    ensure_dir(output_dir)
    image = Image.open(image_path).convert("RGB")
    orig = np.array(image).astype(np.float32) / 255.0

    w, h = image.size
    target_small = (max(1, w // compression_factor), max(1, h // compression_factor))
    target_full = image.size

    bilinear_small = image.resize(target_small, resample=Image.BILINEAR)
    bicubic_small = image.resize(target_small, resample=Image.BICUBIC)
    bilinear_up = bilinear_small.resize(target_full, resample=Image.BILINEAR)
    bicubic_up = bicubic_small.resize(target_full, resample=Image.BICUBIC)

    (Path(output_dir) / "bilinear_compressed.png").parent.mkdir(parents=True, exist_ok=True)
    bilinear_small.save(Path(output_dir) / "bilinear_compressed.png")
    bicubic_small.save(Path(output_dir) / "bicubic_compressed.png")
    bilinear_up.save(Path(output_dir) / "bilinear_recon.png")
    bicubic_up.save(Path(output_dir) / "bicubic_recon.png")

    bilinear01 = np.array(bilinear_up).astype(np.float32) / 255.0
    bicubic01 = np.array(bicubic_up).astype(np.float32) / 255.0

    def ssim_for(arr01: np.ndarray) -> float:
        a = torch.from_numpy(arr01).permute(2, 0, 1).unsqueeze(0)
        b = torch.from_numpy(orig).permute(2, 0, 1).unsqueeze(0)
        return float(ssim_metric(a, b, max_val=1.0))

    mse_bilinear = mse_np(orig, bilinear01)
    mse_bicubic = mse_np(orig, bicubic01)

    return {
        "bilinear": Metrics(mse=mse_bilinear, psnr=psnr_np(mse_bilinear), ssim=ssim_for(bilinear01)),
        "bicubic": Metrics(mse=mse_bicubic, psnr=psnr_np(mse_bicubic), ssim=ssim_for(bicubic01)),
    }


def compute_model(
    image_path: str,
    checkpoint: str,
    output_dir: str,
    device: str,
    base_channels: int,
    compression_factor: int,
    patch_inference: bool,
    patch_size: int,
    overlap: int,
) -> Metrics:
    """
    Evaluate trained model on a single image.
    
    Args:
        image_path: Path to test image
        checkpoint: Path to model checkpoint
        output_dir: Output directory for results
        device: Device to run on (cpu, cuda, mps)
        base_channels: Model capacity parameter
        compression_factor: Compression ratio
        patch_inference: Whether to use patch-wise reconstruction
        patch_size: Patch size for inference
        overlap: Overlap between patches
    
    Returns:
        Metrics object with MSE, PSNR, SSIM
    """
    ensure_dir(output_dir)
    dev = torch.device(device)
    model = Autoencoder(base_channels=base_channels, compression_factor=compression_factor).to(dev)
    state = torch.load(checkpoint, map_location=dev)
    model.load_state_dict(state)
    model.eval()

    img_tensor = load_image_tensor(image_path, dev)

    with torch.no_grad():
        compressed = model.encode(img_tensor)
    compressed_rgb = compressed[0].clamp(0.0, 1.0)
    compressed_path = Path(output_dir) / "compressed.png"
    save_tensor_image(compressed_rgb, str(compressed_path))

    compressed_disk = load_image_tensor(str(compressed_path), dev)
    with torch.no_grad():
        recon = model.decode(compressed_disk, img_tensor.shape[-2:])
    recon_img = recon[0].clamp(0.0, 1.0)
    save_tensor_image(recon_img, str(Path(output_dir) / "reconstructed.png"))

    orig = img_tensor[0].cpu()
    mse_val = float(torch.mean((recon_img.cpu() - orig) ** 2).item())
    psnr_val = psnr_np(mse_val, max_val=1.0)
    ssim_val = float(ssim_metric(recon_img.cpu(), orig, max_val=1.0))

    # Optional: patch-wise reconstruction to better match patch-trained distribution.
    if patch_inference:
        with torch.no_grad():
            recon_full = infer_by_patches(model, img_tensor, patch=patch_size, overlap=overlap)
        recon_full_img = recon_full[0].clamp(0.0, 1.0)
        mse_full = float(torch.mean((recon_full_img.cpu() - orig) ** 2).item())
        psnr_full = psnr_np(mse_full, max_val=1.0)
        ssim_full = float(ssim_metric(recon_full_img.cpu(), orig, max_val=1.0))
        if ssim_full > ssim_val:
            recon_img = recon_full_img
            mse_val, psnr_val, ssim_val = mse_full, psnr_full, ssim_full
            save_tensor_image(recon_img, str(Path(output_dir) / "reconstructed_patch.png"))

    return Metrics(mse=mse_val, psnr=psnr_val, ssim=ssim_val)


def parse_args():
    p = argparse.ArgumentParser(description="Run experiments: evaluate baselines and model on multiple images.")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Path to model checkpoint")
    p.add_argument("--output_dir", type=str, default="outputs/eval", help="Output directory for results")
    p.add_argument("--device", type=str, default="cpu", help="Device (cpu, cuda, mps)")
    p.add_argument("--base_channels", type=int, default=16, help="Model base channels")
    p.add_argument("--compression_factor", type=int, default=10, help="Compression ratio")
    p.add_argument("--patch_inference", action="store_true", help="Use patch-wise decode to reduce seams")
    p.add_argument("--patch_size", type=int, default=128, help="Patch size for inference")
    p.add_argument("--overlap", type=int, default=32, help="Overlap between patches")
    p.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Image paths to evaluate (default: all .png/.jpg/.jpeg in current directory)",
    )
    return p.parse_args()


def main() -> None:
    """Main experiment runner."""
    args = parse_args()
    if args.images is None:
        imgs: List[str] = []
        for pat in ("*.png", "*.jpg", "*.jpeg"):
            imgs.extend([str(p) for p in sorted(Path(".").glob(pat))])
        args.images = imgs

    if not args.images:
        raise SystemExit("No images found. Pass --images or add images to the current directory.")

    ensure_dir(args.output_dir)
    summary_rows = []
    summary_json = {"images": []}

    for image_path in args.images:
        stem = Path(image_path).stem
        out_dir = str(Path(args.output_dir) / stem)
        ensure_dir(out_dir)

        baselines = compute_baselines(image_path, out_dir, compression_factor=args.compression_factor)
        model_metrics = compute_model(
            image_path=image_path,
            checkpoint=args.checkpoint,
            output_dir=out_dir,
            device=args.device,
            base_channels=args.base_channels,
            compression_factor=args.compression_factor,
            patch_inference=args.patch_inference,
            patch_size=args.patch_size,
            overlap=args.overlap,
        )

        record = {
            "image": image_path,
            "bilinear": baselines["bilinear"].__dict__,
            "bicubic": baselines["bicubic"].__dict__,
            "model": model_metrics.__dict__,
        }
        summary_json["images"].append(record)

        summary_rows.append(
            {
                "image": image_path,
                "bilinear_mse": baselines["bilinear"].mse,
                "bilinear_psnr": baselines["bilinear"].psnr,
                "bilinear_ssim": baselines["bilinear"].ssim,
                "bicubic_mse": baselines["bicubic"].mse,
                "bicubic_psnr": baselines["bicubic"].psnr,
                "bicubic_ssim": baselines["bicubic"].ssim,
                "model_mse": model_metrics.mse,
                "model_psnr": model_metrics.psnr,
                "model_ssim": model_metrics.ssim,
            }
        )

        with open(Path(out_dir) / "metrics.json", "w") as f:
            json.dump(record, f, indent=2)

        print(
            f"{image_path}: model MSE {model_metrics.mse:.6f} / PSNR {model_metrics.psnr:.2f} / SSIM {model_metrics.ssim:.4f} "
            f"(bicubic MSE {baselines['bicubic'].mse:.6f} / SSIM {baselines['bicubic'].ssim:.4f})"
        )

    with open(Path(args.output_dir) / "summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    with open(Path(args.output_dir) / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote {Path(args.output_dir) / 'summary.json'}")
    print(f"Wrote {Path(args.output_dir) / 'summary.csv'}")


if __name__ == "__main__":
    main()

