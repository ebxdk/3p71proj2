"""
Utility functions for image loading, saving, and directory management.
"""

import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def load_image_tensor(image_path: str, device: torch.device) -> torch.Tensor:
    """
    Load an image from disk and convert to PyTorch tensor.
    
    Args:
        image_path: Path to image file
        device: Target device (cpu, cuda, mps)
    
    Returns:
        Image tensor in shape (1, 3, H, W) normalized to [0, 1]
    """
    img = Image.open(image_path).convert("RGB")
    tensor = to_tensor(img).unsqueeze(0).to(device)
    return tensor


def save_tensor_image(tensor: torch.Tensor, out_path: str) -> None:
    """
    Save a PyTorch tensor as an image file.
    
    Args:
        tensor: Image tensor (can be batched or single, will save first image if batched)
        out_path: Output file path
    """
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    image = to_pil(tensor)
    ensure_dir(str(Path(out_path).parent))
    image.save(out_path)
