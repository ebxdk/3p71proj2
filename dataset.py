"""
PatchDataset for saved patches or on-the-fly extraction from a single image.
Returns (patch, patch) for autoencoder training.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from PIL import UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


class PatchDataset(Dataset):
    def __init__(
        self,
        patches_dir: Optional[str] = None,
        images_dir: Optional[str] = None,
        image_path: Optional[str] = None,
        patch_size: int = 128,
        overlap: int = 0,
        augment: bool = False,
    ):
        super().__init__()
        sources = [patches_dir is not None, images_dir is not None, image_path is not None]
        if sum(sources) != 1:
            raise ValueError("Provide exactly one of: patches_dir, images_dir, or image_path")

        self.patches_dir = Path(patches_dir) if patches_dir else None
        self.images_dir = Path(images_dir) if images_dir else None
        self.image_path = image_path
        self.patch_size = patch_size
        self.overlap = overlap
        self.augment = augment
        self.to_tensor = transforms.ToTensor()

        if self.patches_dir:
            self.patch_files = sorted(self.patches_dir.glob("*.png"))
            if not self.patch_files:
                raise FileNotFoundError(f"No .png patches found in {self.patches_dir}")
        elif self.images_dir:
            candidates = (
                sorted(self.images_dir.glob("*.png"))
                + sorted(self.images_dir.glob("*.jpg"))
                + sorted(self.images_dir.glob("*.jpeg"))
            )
            # Filter out macOS AppleDouble files like "._image.png"
            candidates = [p for p in candidates if not p.name.startswith("._") and not p.name.startswith(".")]
            if not candidates:
                raise FileNotFoundError(f"No .png/.jpg images found in {self.images_dir}")

            valid_files: List[Path] = []
            for p in candidates:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    valid_files.append(p)
                except (UnidentifiedImageError, OSError):
                    # Skip unreadable/corrupt images instead of crashing mid-epoch.
                    continue

            if not valid_files:
                raise FileNotFoundError(
                    f"Found image files in {self.images_dir}, but none could be opened by PIL (corrupt/unsupported)."
                )

            self.image_files = valid_files
            stride = max(1, patch_size - overlap)
            coords: List[Tuple[int, int, int]] = []
            for img_idx, img_path in enumerate(self.image_files):
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                for top in range(0, h - patch_size + 1, stride):
                    for left in range(0, w - patch_size + 1, stride):
                        coords.append((img_idx, left, top))
            if not coords:
                raise ValueError("No patches could be extracted from images_dir with given size/overlap")
            self.coords = coords
        else:
            self.full_image = Image.open(self.image_path).convert("RGB")
            w, h = self.full_image.size
            stride = max(1, patch_size - overlap)
            coords: List[Tuple[int, int]] = []
            for top in range(0, h - patch_size + 1, stride):
                for left in range(0, w - patch_size + 1, stride):
                    coords.append((left, top))
            if not coords:
                raise ValueError("No patches could be extracted with given size/overlap")
            self.coords = coords

    def __len__(self) -> int:
        if self.patches_dir:
            return len(self.patch_files)
        if self.images_dir:
            return len(self.coords)
        return len(self.coords)

    def __getitem__(self, idx: int):
        if self.patches_dir:
            img = Image.open(self.patch_files[idx]).convert("RGB")
        elif self.images_dir:
            img_idx, left, top = self.coords[idx]
            img_path = self.image_files[img_idx]
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                box = (left, top, left + self.patch_size, top + self.patch_size)
                img = im.crop(box)
        else:
            left, top = self.coords[idx]
            box = (left, top, left + self.patch_size, top + self.patch_size)
            img = self.full_image.crop(box)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
            if torch.rand(1).item() < 0.5:
                img = TF.vflip(img)

        tensor = self.to_tensor(img)
        return tensor, tensor
