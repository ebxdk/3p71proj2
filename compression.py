"""
Main compression algorithm implementation using autoencoder neural network.

This module defines the core compression architecture and inference methods
including patch-based reconstruction for improved quality.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import ensure_dir, load_image_tensor, save_tensor_image
from metrics import mse_metric, psnr_metric, ssim_metric


class Autoencoder(nn.Module):
    """
    Convolutional autoencoder for learned image compression.
    
    Architecture:
    - Encoder: 3 conv layers with stride=2 for progressive downsampling
    - Bottleneck: Projects to 3-channel RGB compressed representation
    - Decoder: 3 upsampling layers to reconstruct original resolution
    
    Args:
        base_channels: Number of base channels (controls model capacity)
        compression_factor: Spatial compression ratio (e.g., 10 for 10:1)
    """
    
    def __init__(self, base_channels: int = 16, compression_factor: int = 10):
        super().__init__()
        if compression_factor < 1:
            raise ValueError("compression_factor must be >= 1")
        self.compression_factor = compression_factor
        
        # Encoder: progressive downsampling
        self.enc1 = nn.Conv2d(3, base_channels, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)

        # Bottleneck: project to 3-channel compressed representation
        self.bottleneck_proj = nn.Conv2d(base_channels * 4, 3, kernel_size=1)

        # Decoder: expand from compressed representation
        self.bottleneck_expand = nn.Conv2d(3, base_channels * 4, kernel_size=3, padding=1)
        self.dec1 = nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1)
        self.dec2 = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.dec3 = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(base_channels, 3, kernel_size=3, padding=1)

        self.act = nn.ReLU(inplace=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to compressed representation.
        
        Args:
            x: Input image tensor (N, 3, H, W)
        
        Returns:
            Compressed representation (N, 3, H//compression_factor, W//compression_factor)
        """
        h, w = x.shape[-2:]
        z = self.act(self.enc1(x))
        z = self.act(self.enc2(z))
        z = self.act(self.enc3(z))

        target_h = max(1, h // self.compression_factor)
        target_w = max(1, w // self.compression_factor)
        z = F.interpolate(z, size=(target_h, target_w), mode="bilinear", align_corners=False)
        compressed = torch.sigmoid(self.bottleneck_proj(z))
        return compressed

    def decode(self, compressed: torch.Tensor, output_size: torch.Size) -> torch.Tensor:
        """
        Decode compressed representation back to full resolution.
        
        Args:
            compressed: Compressed representation (N, 3, H_small, W_small)
            output_size: Target output size (H, W)
        
        Returns:
            Reconstructed image (N, 3, H, W)
        """
        x = self.act(self.bottleneck_expand(compressed))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec1(x))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec2(x))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.dec3(x))
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        x = torch.sigmoid(self.out_conv(x))
        return x

    def forward(self, x: torch.Tensor):
        """
        Full forward pass: encode and decode.
        
        Args:
            x: Input image (N, 3, H, W)
        
        Returns:
            Tuple of (reconstructed, compressed)
        """
        orig_size = x.shape[-2:]
        compressed = self.encode(x)
        recon = self.decode(compressed, orig_size)
        return recon, compressed


def infer_by_patches(model, img, patch=128, overlap=0):
    """
    Patch-wise inference with weighted blending to reduce boundary artifacts.
    
    This method processes the image in overlapping patches, which better matches
    the patch-based training distribution and reduces seam artifacts.
    
    Args:
        model: Trained Autoencoder model
        img: Input image tensor (1, 3, H, W) normalized to [0, 1]
        patch: Patch size for processing
        overlap: Overlap between adjacent patches (pixels)
    
    Returns:
        Reconstructed image (1, 3, H, W)
    """
    assert img.dim() == 4 and img.size(0) == 1, "Expected single image (1, 3, H, W)"
    _, C, H, W = img.shape
    stride = patch - overlap
    if stride <= 0:
        raise ValueError("overlap must be < patch_size")

    # Pad image to ensure full coverage
    pad_h = (stride - (H - patch) % stride) % stride if H > patch else max(0, patch - H)
    pad_w = (stride - (W - patch) % stride) % stride if W > patch else max(0, patch - W)
    img_pad = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")
    _, _, Hp, Wp = img_pad.shape

    # Accumulate reconstructions and weights for blending
    out = torch.zeros((1, C, Hp, Wp), device=img.device)
    weight = torch.zeros((1, 1, Hp, Wp), device=img.device)

    model.eval()
    with torch.no_grad():
        for y in range(0, Hp - patch + 1, stride):
            for x in range(0, Wp - patch + 1, stride):
                tile = img_pad[:, :, y : y + patch, x : x + patch]
                recon_tile, _ = model(tile)
                out[:, :, y : y + patch, x : x + patch] += recon_tile
                weight[:, :, y : y + patch, x : x + patch] += 1.0

    # Weighted average in overlapping regions
    out = out / weight.clamp_min(1.0)
    out = out[:, :, :H, :W]  # Crop back to original size
    return out


def run_inference(args):
    """Run inference on a single image with the trained model."""
    device = torch.device(args.device)
    model = Autoencoder(base_channels=args.base_channels, compression_factor=args.compression_factor).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    img_tensor = load_image_tensor(args.image_path, device)
    ensure_dir(args.output_dir)
    compressed_path = Path(args.output_dir) / "compressed.png"
    recon_path = Path(args.output_dir) / "reconstructed.png"
    recon_patch_path = Path(args.output_dir) / "reconstructed_patch.png"
    metrics_path = Path(args.output_dir) / "metrics.json"

    # Encode to compressed representation
    with torch.no_grad():
        compressed = model.encode(img_tensor)

    compressed_rgb = compressed[0].clamp(0.0, 1.0)
    save_tensor_image(compressed_rgb, str(compressed_path))

    # Decode from saved PNG (ensures compression pipeline is complete)
    compressed_disk = load_image_tensor(str(compressed_path), device)
    with torch.no_grad():
        recon_from_png = model.decode(compressed_disk, img_tensor.shape[-2:])
    recon_img = recon_from_png[0].clamp(0.0, 1.0)

    if args.patch_inference:
        # Patch-wise reconstruction for better quality
        recon_full = infer_by_patches(model, img_tensor, patch=args.patch_size, overlap=args.overlap)
        recon_patch = recon_full[0].clamp(0.0, 1.0)
        save_tensor_image(recon_patch, str(recon_patch_path))

    save_tensor_image(recon_img, str(recon_path))

    # Compute quality metrics
    mse_val = mse_metric(recon_img.cpu(), img_tensor[0].cpu())
    psnr_val = psnr_metric(mse_val, max_val=1.0)
    ssim_val = ssim_metric(recon_img.cpu(), img_tensor[0].cpu(), max_val=1.0)

    metrics = {
        "compressed_shape_hw": list(compressed_rgb.shape[-2:]),
        "compression_factor": args.compression_factor,
        "mse": mse_val,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "patch_inference": args.patch_inference,
        "patch_size": args.patch_size if args.patch_inference else None,
        "overlap": args.overlap if args.patch_inference else None,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Compressed saved to {compressed_path} with shape {compressed_rgb.shape[-2:]} (H,W)")
    print(f"Reconstructed saved to {recon_path} with shape {recon_img.shape[-2:]} (H,W)")
    if args.patch_inference:
        print(f"Patch reconstruction saved to {recon_patch_path}")
    print(f"MSE: {mse_val:.6f}, PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}")
    print(f"Metrics written to {metrics_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Image compression using trained autoencoder.")
    parser.add_argument("--image_path", type=str, default="original.png", help="Input image path")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt", help="Model checkpoint")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--base_channels", type=int, default=16, help="Model base channels")
    parser.add_argument("--compression_factor", type=int, default=10, help="Compression ratio")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, cuda, mps)")
    parser.add_argument("--patch_size", type=int, default=128, help="Patch size for inference")
    parser.add_argument("--overlap", type=int, default=0, help="Patch overlap for blending")
    parser.add_argument("--patch_inference", action="store_true", help="Use patch-wise reconstruction")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)

