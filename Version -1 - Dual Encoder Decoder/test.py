
"""
test_thermal_sr.py

Test script for thermal super-resolution model evaluation.
- Loads final_model.pth weights
- Evaluates on test dataset with same metrics as training
- Includes additional PSNR metric
- Saves visual comparisons and results summary
"""

import os
import glob
import random
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import rasterio
from rasterio.warp import reproject, Resampling
from skimage.transform import resize as sk_resize
from scipy.ndimage import gaussian_filter

# -------------------------
# Config (should match training)
# -------------------------
OUT_DIR = "outputs_thermal_sr"
BATCH_SIZE = 8
SCALE = 100.0 / 30.0
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = os.path.join(OUT_DIR, "test_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Utilities (same as training)
# -------------------------
def read_all_bands(tif_path):
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)
        profile = src.profile
    return arr, profile

def resample_to_target(src_arr, src_profile, target_profile, target_shape):
    bands, _, _ = src_arr.shape
    resampled = np.zeros((bands, target_shape[0], target_shape[1]), dtype=np.float32)
    for b in range(bands):
        reproject(
            source=src_arr[b],
            destination=resampled[b],
            src_transform=src_profile['transform'],
            src_crs=src_profile.get('crs', None),
            dst_transform=target_profile['transform'],
            dst_crs=target_profile.get('crs', None),
            resampling=Resampling.bilinear,
            num_threads=2
        )
    return resampled

def downsample_image_float(img, factor, apply_psf=True, psf_sigma=None):
    c, h, w = img.shape
    new_h = max(1, int(round(h / factor)))
    new_w = max(1, int(round(w / factor)))
    out = np.zeros((c, new_h, new_w), dtype=np.float32)
    if apply_psf:
        if psf_sigma is None:
            psf_sigma = max(0.5, factor * 0.35)
        for i in range(c):
            blurred = gaussian_filter(img[i], sigma=psf_sigma)
            out[i] = sk_resize(blurred, (new_h, new_w), order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
    else:
        for i in range(c):
            out[i] = sk_resize(img[i], (new_h, new_w), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    return out

def upsample_image_to_shape(img, target_shape, order=3):
    c, h, w = img.shape
    H, W = target_shape
    out = np.zeros((c, H, W), dtype=np.float32)
    for i in range(c):
        out[i] = sk_resize(img[i], (H, W), order=order, preserve_range=True, anti_aliasing=False).astype(np.float32)
    return out

# -------------------------
# Dataset class (fixed syntax)
# -------------------------
class ThermalSRDatasetFull(Dataset):
    def __init__(self, files=None, scale=100.0/30.0):
        self.scale = scale
        if files is not None:
            self.files = list(files)
        else:
            raise ValueError("Files list must be provided")

        # Validate files: skip thermal images that are constant
        valid_files = []
        print(f"Found {len(self.files)} total files. Validating...")
        for p in tqdm(self.files):
            try:
                arr, _ = read_all_bands(p)
                if arr.shape[0] < 11:
                    continue
                thr = arr[9:11]
                t_min, t_max = np.nanpercentile(thr, 2), np.nanpercentile(thr, 98)
                if t_max - t_min < 1e-6:
                    continue
                valid_files.append(p)
            except Exception as e:
                print(f"Error validating {p}: {e}")
                continue
        self.files = valid_files
        print(f"Using {len(self.files)} valid test files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        with rasterio.open(p) as src:
            arr = src.read().astype(np.float32)

        optical = arr[:9]        # High-res optical
        thermal = arr[9:11]      # HR thermal

        # Normalize optical to [0,1]
        opt_norm = np.zeros_like(optical, dtype=np.float32)
        for i in range(optical.shape[0]):
            band = optical[i]
            p2, p98 = np.percentile(band, (2, 98))
            if p98 - p2 < 1e-6:
                opt_norm[i] = np.clip((band - band.min()) / (band.max() - band.min() + 1e-8), 0, 1)
            else:
                opt_norm[i] = np.clip((band - p2) / (p98 - p2), 0, 1)

        # Normalize thermal to [0,1] robustly
        t_min, t_max = np.nanpercentile(thermal, 2), np.nanpercentile(thermal, 98)
        if t_max - t_min < 1e-6:
            # fallback to min-max normalization
            thr_norm = (thermal - thermal.min()) / (thermal.max() - thermal.min() + 1e-8)
        else:
            thr_norm = np.clip((thermal - t_min) / (t_max - t_min), 0, 1)

        # Simulate low-res thermal input
        thr_lr = downsample_image_float(thr_norm, self.scale, apply_psf=True)
        thr_lr_up = upsample_image_to_shape(thr_lr, thr_norm.shape[1:])  # same shape as original

        return {
            'optical': torch.from_numpy(opt_norm).float(),
            'thermal_in': torch.from_numpy(thr_lr_up).float(),
            'thermal_tar': torch.from_numpy(thr_norm).float(),
            'file_path': str(p)  # For visualization
        }

# -------------------------
# Model (fixed syntax)
# -------------------------
def conv_block(in_ch, out_ch, kernel=3, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=kernel, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = conv_block(in_ch, out_ch)
    def forward(self, x):
        return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch//2, kernel_size=2, stride=2)
        self.conv = conv_block(in_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class DualUNetFusion(nn.Module):
    def __init__(self, n_opt=9, n_therm=2, base_filters=32):
        super().__init__()
        self.opt_conv1 = conv_block(n_opt, base_filters)
        self.opt_down1 = Down(base_filters, base_filters*2)
        self.opt_down2 = Down(base_filters*2, base_filters*4)
        self.opt_down3 = Down(base_filters*4, base_filters*8)
        self.th_conv1 = conv_block(n_therm, base_filters)
        self.th_down1 = Down(base_filters, base_filters*2)
        self.th_down2 = Down(base_filters*2, base_filters*4)
        self.th_down3 = Down(base_filters*4, base_filters*8)
        self.bottleneck = conv_block(base_filters*16, base_filters*16)
        self.up3 = Up(base_filters*16, base_filters*8)
        self.up2 = Up(base_filters*8, base_filters*4)
        self.up1 = Up(base_filters*4, base_filters*2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_filters*2, base_filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters, n_therm, kernel_size=1)
        )
    def forward(self, opt, th):
        o1 = self.opt_conv1(opt)
        o2 = self.opt_down1(o1)
        o3 = self.opt_down2(o2)
        o4 = self.opt_down3(o3)
        t1 = self.th_conv1(th)
        t2 = self.th_down1(t1)
        t3 = self.th_down2(t2)
        t4 = self.th_down3(t3)
        x = torch.cat([o4, t4], dim=1)
        x = self.bottleneck(x)
        x = self.up3(x, torch.cat([o3, t3], dim=1))
        x = self.up2(x, torch.cat([o2, t2], dim=1))
        x = self.up1(x, torch.cat([o1, t1], dim=1))
        out = self.final_conv(x)
        return out

# -------------------------
# Loss and metrics
# -------------------------
def ssim_loss(x, y, C1=0.01*2, C2=0.03*2):
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2))
    return torch.clamp((1 - ssim_map) / 2, 0, 1).mean()

def gradient_loss(pred, target):
    dx_pred = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
    dx_tgt = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
    dy_pred = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
    dy_tgt = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])
    return (F.l1_loss(dx_pred, dx_tgt) + F.l1_loss(dy_pred, dy_tgt))

def psnr_metric(pred, target, max_val=1.0):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(max_val / torch.sqrt(mse))

def ssim_metric(x, y, C1=0.01*2, C2=0.03*2):
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2))
    return ssim_map.mean()

# -------------------------
# Visualization function
# -------------------------
def save_comparison_image(thermal_target, thermal_pred, thermal_input, save_path, file_name):
    """Save side-by-side comparison of thermal images"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Band 10 (index 0)
    axes[0, 0].imshow(thermal_target[0].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[0, 0].set_title('Target Thermal Band 10')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(thermal_pred[0].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[0, 1].set_title('Predicted Thermal Band 10')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(thermal_input[0].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('Input LR Thermal Band 10')
    axes[0, 2].axis('off')

    # Band 11 (index 1)
    axes[1, 0].imshow(thermal_target[1].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title('Target Thermal Band 11')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(thermal_pred[1].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[1, 1].set_title('Predicted Thermal Band 11')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(thermal_input[1].cpu().numpy(), cmap='hot', vmin=0, vmax=1)
    axes[1, 2].set_title('Input LR Thermal Band 11')
    axes[1, 2].axis('off')

    plt.suptitle(f'Thermal Super-Resolution Comparison\n{file_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# -------------------------
# Test function
# -------------------------
def test():
    print("Starting thermal super-resolution model testing...")

    # Load test files
    test_files_path = os.path.join(OUT_DIR, "test_files.txt")
    if not os.path.exists(test_files_path):
        print(f"Test files list not found at {test_files_path}")
        print("Please run training first to generate the dataset split.")
        return

    with open(test_files_path, 'r') as f:
        test_files = [line.strip() for line in f.readlines() if line.strip()]

    print(f"Found {len(test_files)} test files")

    # Create test dataset and loader
    test_ds = ThermalSRDatasetFull(files=test_files, scale=SCALE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=NUM_WORKERS, pin_memory=True)

    # Load model
    model = DualUNetFusion(n_opt=9, n_therm=2, base_filters=32).to(DEVICE)
    model_path = os.path.join(OUT_DIR, 'final_model.pth')

    if not os.path.exists(model_path):
        print(f"Model weights not found at {model_path}")
        print("Please run training first to generate model weights.")
        return

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    print(f"Loaded model weights from {model_path}")

    # Initialize metrics
    total_l1 = 0.0
    total_ssim_loss = 0.0
    total_grad_loss = 0.0
    total_psnr = 0.0
    total_ssim_metric = 0.0
    total_samples = 0

    # For saving example comparison
    save_comparison = True
    comparison_saved = False

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing")
        for batch_idx, batch in enumerate(pbar):
            opt = batch['optical'].to(DEVICE)
            tin = batch['thermal_in'].to(DEVICE)
            tar = batch['thermal_tar'].to(DEVICE)

            # Forward pass
            pred = model(opt, tin)

            # Calculate metrics
            l1 = F.l1_loss(pred, tar)
            l_ssim = ssim_loss(pred, tar)
            l_grad = gradient_loss(pred, tar)
            psnr = psnr_metric(pred, tar)
            ssim_val = ssim_metric(pred, tar)

            batch_size = opt.size(0)
            total_l1 += l1.item() * batch_size
            total_ssim_loss += l_ssim.item() * batch_size
            total_grad_loss += l_grad.item() * batch_size
            total_psnr += psnr.item() * batch_size
            total_ssim_metric += ssim_val.item() * batch_size
            total_samples += batch_size

            # Update progress bar
            pbar.set_postfix({
                'L1': total_l1/total_samples,
                'PSNR': total_psnr/total_samples,
                'SSIM': total_ssim_metric/total_samples
            })

            # Save first comparison image
            if save_comparison and not comparison_saved and batch_size > 0:
                file_name = os.path.basename(batch['file_path'][0])
                save_path = os.path.join(RESULTS_DIR, f'comparison_{file_name.replace(".tif", ".png")}')
                save_comparison_image(
                    tar[0], pred[0], tin[0], save_path, file_name
                )
                comparison_saved = True
                print(f"Saved comparison image: {save_path}")

    # Calculate average metrics
    avg_l1 = total_l1 / total_samples
    avg_ssim_loss = total_ssim_loss / total_samples
    avg_grad_loss = total_grad_loss / total_samples
    avg_psnr = total_psnr / total_samples
    avg_ssim_metric = total_ssim_metric / total_samples
    total_loss = avg_l1 + 0.5 * avg_ssim_loss + 0.1 * avg_grad_loss

    # Print results
    print("\n" + "="*60)
    print("THERMAL SUPER-RESOLUTION TEST RESULTS")
    print("="*60)
    print(f"Test samples: {total_samples}")
    print(f"Device: {DEVICE}")
    print("\nLoss Components:")
    print(f"  L1 Loss:        {avg_l1:.6f}")
    print(f"  SSIM Loss:      {avg_ssim_loss:.6f}")
    print(f"  Gradient Loss:  {avg_grad_loss:.6f}")
    print(f"  Total Loss:     {total_loss:.6f}")
    print("\nQuality Metrics:")
    print(f"  PSNR (dB):      {avg_psnr:.4f}")
    print(f"  SSIM:           {avg_ssim_metric:.4f}")
    print("="*60)

    # Save results to file
    results_file = os.path.join(RESULTS_DIR, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("THERMAL SUPER-RESOLUTION TEST RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Test samples: {total_samples}\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"Model: {model_path}\n")
        f.write("\nLoss Components:\n")
        f.write(f"  L1 Loss:        {avg_l1:.6f}\n")
        f.write(f"  SSIM Loss:      {avg_ssim_loss:.6f}\n")
        f.write(f"  Gradient Loss:  {avg_grad_loss:.6f}\n")
        f.write(f"  Total Loss:     {total_loss:.6f}\n")
        f.write("\nQuality Metrics:\n")
        f.write(f"  PSNR (dB):      {avg_psnr:.4f}\n")
        f.write(f"  SSIM:           {avg_ssim_metric:.4f}\n")
        f.write("="*60 + "\n")

    print(f"\nResults saved to: {results_file}")
    print(f"Output directory: {RESULTS_DIR}")

if __name__ == "__main__":
    test()
