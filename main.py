"""
Main execution script: Train the autoencoder on image patches.

This is the primary entry point for training the compression model.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.nn.functional as F

from dataset import PatchDataset
from compression import Autoencoder
from utils import ensure_dir
from metrics import ssim_metric


def get_device(user_choice: str) -> torch.device:
    """Select best available device: CUDA > MPS > CPU."""
    if user_choice and user_choice != "auto":
        return torch.device(user_choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args):
    """
    Main training loop with patch-based learning and hybrid loss.
    
    Args:
        args: Command-line arguments containing hyperparameters
    """
    device = get_device(args.device)
    dataset = PatchDataset(
        patches_dir=args.patches_dir if args.patches_dir else None,
        images_dir=args.images_dir if args.images_dir else None,
        image_path=args.image_path if (not args.patches_dir and not args.images_dir) else None,
        patch_size=args.patch_size,
        overlap=args.overlap,
        augment=args.augment,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = Autoencoder(base_channels=args.base_channels, compression_factor=args.compression_factor).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_loss = float("inf")
    ensure_dir(args.checkpoint_dir)
    log_path = Path(args.checkpoint_dir) / "train_log.csv" if args.log_path is None else Path(args.log_path)
    ensure_dir(str(log_path.parent))
    
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "mse"])
        
        for epoch in range(args.epochs):
            model.train()
            epoch_loss = 0.0
            
            for batch in loader:
                inputs, targets = batch
                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                outputs, compressed = model(inputs)
                
                # Hybrid loss: MSE + SSIM for perceptual quality
                loss_recon = criterion(outputs, targets)
                ssim_loss = 1.0 - ssim_metric(outputs, targets, max_val=1.0)
                loss = loss_recon + args.ssim_weight * ssim_loss
                
                # Optional: auxiliary loss on compressed representation
                if args.compressed_loss_weight > 0:
                    compressed_target = F.interpolate(
                        targets, size=compressed.shape[-2:], mode="bilinear", align_corners=False
                    )
                    loss_comp = criterion(compressed, compressed_target)
                    loss = loss + args.compressed_loss_weight * loss_comp
                
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * inputs.size(0)

            epoch_loss /= len(dataset)
            writer.writerow([epoch + 1, f"{epoch_loss:.10f}"])
            f.flush()
            print(f"Epoch {epoch + 1}/{args.epochs} - MSE: {epoch_loss:.6f}")

            # Save best model
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                ckpt_path = Path(args.checkpoint_dir) / "best.pt"
                torch.save(model.state_dict(), ckpt_path)
                print(f"Saved best model to {ckpt_path}")


def parse_args():
    """Parse command-line arguments for training configuration."""
    parser = argparse.ArgumentParser(description="Train autoencoder for image compression.")
    
    # Data sources
    parser.add_argument("--patches_dir", type=str, default=None,
                        help="Directory of pre-extracted patches")
    parser.add_argument("--images_dir", type=str, default=None,
                        help="Directory of images (patches extracted on-the-fly)")
    parser.add_argument("--image_path", type=str, default="original.png",
                        help="Single image path (used if no patches_dir or images_dir)")
    
    # Training parameters
    parser.add_argument("--patch_size", type=int, default=128, help="Patch size for training")
    parser.add_argument("--overlap", type=int, default=0, help="Overlap between patches")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    
    # Model parameters
    parser.add_argument("--base_channels", type=int, default=16, help="Base channels (model capacity)")
    parser.add_argument("--compression_factor", type=int, default=10,
                        help="Compression ratio (10 => 2000x1200 -> 200x120)")
    parser.add_argument("--compressed_loss_weight", type=float, default=0.2,
                        help="Weight for auxiliary compressed loss (0 to disable)")
    parser.add_argument("--ssim_weight", type=float, default=0.1,
                        help="Weight for SSIM loss term (default 0.1)")
    
    # Training options
    parser.add_argument("--augment", action="store_true",
                        help="Enable data augmentation (random flips)")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--log_path", type=str, default=None,
                        help="CSV log path (default: <checkpoint_dir>/train_log.csv)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: cpu, cuda, mps, or auto")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)

