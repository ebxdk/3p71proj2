# AI Image Compression using Autoencoders

## Overview
Neural network-based image compression using patch-based training with hybrid MSE+SSIM loss. This project implements a learned compression approach that achieves 100:1 pixel reduction (2000×1200 → 200×120) while preserving visual quality.

## Features
- **Patch-based adaptive compression** with configurable overlap
- **Hybrid perceptual loss** (MSE + SSIM) for structure preservation
- **Multi-image training** support for better generalization
- **Baseline comparisons** against bilinear and bicubic interpolation
- **Comprehensive metrics** (MSE, PSNR, SSIM)
- **Device-agnostic** training (CPU, CUDA, MPS)

## Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for complete list

### Setup
```bash
pip install -r requirements.txt
```

## File Structure
```
├── compression.py    # Main compression algorithm (Autoencoder + inference)
├── main.py           # Main execution script (training)
├── experiments.py    # Run multiple experiments and save results
├── metrics.py        # Quality metric calculations (MSE, PSNR, SSIM)
├── dataset.py        # Patch dataset loader with augmentation
├── utils.py          # Image loading/saving utilities
├── README.md         # This file
├── requirements.txt  # Python package dependencies
└── checkpoints/      # Saved model weights
```

## Usage

### Training
Train on multiple images with patch-based learning:
```bash
python main.py --images_dir train_images \
               --compression_factor 10 \
               --augment \
               --epochs 40 \
               --patch_size 128 \
               --overlap 32 \
               --base_channels 24 \
               --lr 1e-3
```

### Single Image Compression
Compress and reconstruct a single image:
```bash
python compression.py --image_path test.png \
                      --checkpoint checkpoints/best.pt \
                      --compression_factor 10 \
                      --base_channels 24 \
                      --device cpu
```

### Batch Evaluation
Evaluate on multiple test images and compare against baselines:
```bash
python experiments.py --images test_images/*.png \
                      --checkpoint checkpoints/best.pt \
                      --compression_factor 10 \
                      --base_channels 24 \
                      --device cpu \
                      --patch_inference \
                      --patch_size 128 \
                      --overlap 32
```

### Baseline Comparison
Run bilinear and bicubic baselines:
```bash
python baseline.py --image_path original.png \
                   --target_width 200 \
                   --target_height 120 \
                   --output_dir outputs
```

## Key Parameters

- `--compression_factor`: Compression ratio (default: 10 for 10:1 per dimension)
- `--base_channels`: Model capacity (16, 24, or 32)
- `--patch_size`: Patch size for training/inference (128 or 160)
- `--overlap`: Overlap between patches (0-64 pixels)
- `--ssim_weight`: Weight for SSIM loss term (default: 0.1)
- `--augment`: Enable random flips for data augmentation
- `--patch_inference`: Use patch-wise reconstruction (reduces seams)

## Results

### Experiment A (Best Configuration)
- **Configuration**: patch_size=128, overlap=32, base_channels=24, epochs=40
- **Performance**: Matches or exceeds bicubic on 50% of test images
- **Best SSIM**: 0.954 on simple graphics (matches bicubic 0.954)
- **Outperforms bicubic**: 0.885 vs 0.865 on textured images

### Training Convergence
Training loss decreases from 0.111 → 0.017 MSE over 40 epochs, demonstrating effective learning.

## Advanced Features Implemented
1. Patch-based adaptive compression with overlap
2. Hybrid MSE+SSIM perceptual loss
3. Parameter sensitivity analysis (3 experimental configurations)
4. Training convergence analysis and CSV logging
5. Multi-image training and evaluation support

## Limitations
- Performance depends on training data diversity
- Best results on images similar to training distribution
- Requires retraining for different compression ratios

## Future Work
- Larger and more diverse training dataset
- Attention mechanisms for better detail preservation
- Alternative color spaces (YCbCr, HSV)
- Perceptual losses (VGG-based)

## License
MIT License - Educational project for COSC 3P71

## Citation
If you use this code, please cite:
```
Image Compression with Artificial Intelligence
COSC 3P71 Final Project, Brock University
```

