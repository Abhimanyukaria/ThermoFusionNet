
"""
train_thermal_sr.py

Self-supervised guided thermal super-resolution baseline (dual-encoder U-Net).
Assumptions:
 - Dataset root contains subfolders like .../0022737/LC08_018037_20190817/all_bands.tif
 - all_bands.tif has bands 1..11 in order; bands 1..9 optical, bands 10..11 thermal.
"""

import os
import glob
import random
from pathlib import Path
import numpy as np
from tqdm import tqdm
import math
import argparse

import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

from skimage.transform import resize as sk_resize
from skimage import img_as_float32

# -------------------------
# Parameters (adjust here)
# -------------------------
DATA_ROOT = "ssl4eo_l_oli_tirs_toa_benchmark"  # change to your dataset root
OUT_DIR = "outputs_thermal_sr"
PATCH_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
SCALE = 100.0/30.0  # downsampling factor used to simulate lower-res thermal (e.g., 3 for 30m->~90m)
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# -------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# Utilities: SSIM, edge loss
# -------------------------
def ssim_loss(x, y, C1=0.01**2, C2=0.03**2):
    # x, y: tensors shape (N, C, H, W), values in [0,1]
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2))
    return torch.clamp((1 - ssim_map) / 2, 0, 1).mean()

def gradient_loss(pred, target):
    # simple L1 on gradients (Sobel-like)
    dx_pred = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
    dx_tgt = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
    dy_pred = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
    dy_tgt = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])
    return (F.l1_loss(dx_pred, dx_tgt) + F.l1_loss(dy_pred, dy_tgt))

# -------------------------
# Data utilities
# -------------------------
def find_all_bands_tifs(root):
    pattern = os.path.join(root, "**", "all_bands.tif")
    files = glob.glob(pattern, recursive=True)
    files = sorted(files)
    return files

def read_all_bands(tif_path):
    """Read all bands as float32 array (bands, H, W) and return profile."""
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)  # shape (bands, H, W)
        profile = src.profile
    return arr, profile

def resample_to_target(src_arr, src_profile, target_profile, target_shape):
    """
    Resample src_arr (bands, H, W) to target grid using rasterio.reproject.
    target_shape: (H, W)
    """
    bands, _, _ = src_arr.shape
    resampled = np.zeros((bands, target_shape[0], target_shape[1]), dtype=np.float32)

    # compute target transform and crs from target_profile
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

from skimage.transform import resize as sk_resize
from scipy.ndimage import gaussian_filter

def downsample_image_float(img, factor, apply_psf=True, psf_sigma=None):
    """
    Downsample by a (possibly non-integer) factor > 1.
    img: (C, H, W)
    factor: float, e.g. 3.333 for 30m->100m
    apply_psf: whether to blur before downsampling (recommended)
    psf_sigma: sigma for gaussian filter in pixels (on high-res grid). If None, a default is used.
    Returns: downsampled image (C, H2, W2)
    """
    c, h, w = img.shape
    new_h = max(1, int(round(h / factor)))
    new_w = max(1, int(round(w / factor)))

    out = np.zeros((c, new_h, new_w), dtype=np.float32)
    # recommended pre-filter to simulate PSF (anti-aliasing)
    if apply_psf:
        # set a default sigma relative to factor (tunable)
        if psf_sigma is None:
            # typical rule of thumb: sigma ~ factor/2.0 * 0.7  (empirical)
            psf_sigma = max(0.5, factor * 0.35)
        for i in range(c):
            blurred = gaussian_filter(img[i], sigma=psf_sigma)
            out[i] = sk_resize(blurred, (new_h, new_w), order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
    else:
        for i in range(c):
            out[i] = sk_resize(img[i], (new_h, new_w), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    return out

def upsample_image_to_shape(img, target_shape, order=3):
    """
    Upsample image (C, h, w) to target_shape (H, W) using cubic by default.
    """
    c, h, w = img.shape
    H, W = target_shape
    out = np.zeros((c, H, W), dtype=np.float32)
    for i in range(c):
        out[i] = sk_resize(img[i], (H, W), order=order, preserve_range=True, anti_aliasing=False).astype(np.float32)
    return out


# -------------------------
# Dataset
# -------------------------
class ThermalSRDatasetFull(Dataset):
    def __init__(self, root_dir=None, files=None, scale=100.0/30.0):
        # If files list provided, use it (so train/val split works). Otherwise scan root_dir.
        if files is not None:
            self.files = list(files)
        else:
            if root_dir is None:
                raise ValueError("Either root_dir or files must be provided")
            self.files = list(Path(root_dir).rglob('all_bands.tif'))
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        with rasterio.open(p) as src:
            img = src.read().astype(np.float32)

        # Split bands
        opt = img[:9]        # High-res optical
        thr = img[9:11]      # HR thermal

        # Normalize
        opt = (opt - opt.min()) / (opt.max() - opt.min() + 1e-8)
        thr = (thr - thr.min()) / (thr.max() - thr.min() + 1e-8)

        # Simulate low-res TIR
        thr_lr = downsample_image_float(thr, self.scale)
        thr_lr_up = upsample_image_to_shape(thr_lr, thr.shape[1:])

        # Return dict (so training loop can use batch['optical'], etc.)
        return {
            'optical': torch.tensor(opt, dtype=torch.float32),
            'thermal_in': torch.tensor(thr_lr_up, dtype=torch.float32),
            'thermal_tar': torch.tensor(thr, dtype=torch.float32)
        }


class ThermalSRDataset(Dataset):
    def __init__(self, tif_paths, patch_size=128, patches_per_image=16, scale=SCALE, transforms=True):
        """
        tif_paths: list of all_bands.tif files
        For each file:
          - read bands
          - split optical (1..9) and thermal (10..11)
          - resample thermal to optical grid (doing it once per file)
          - simulate lower-res thermal by downsampling by 'scale' and upsample back -> input thermal
        We'll generate patches on the fly.
        """
        self.items = tif_paths
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.scale = scale
        self.transforms = transforms

        # Preload metadata: store arrays in memory if not too big; otherwise, load per call
        self.cache = []
        print("Preparing dataset: reading files and preparing resampled thermal (this can take time)...")
        for p in tqdm(self.items):
            arr, profile = read_all_bands(p)  # (bands, H, W)
            if arr.shape[0] < 11:
                raise ValueError(f"{p} doesn't contain 11 bands.")
            optical = arr[0:9]  # bands 1..9
            thermal = arr[9:11]  # bands 10..11

            # We will resample thermal to optical grid. If both share same shape then keep.
            _, H_opt, W_opt = optical.shape
            _, H_t, W_t = thermal.shape
            if (H_opt, W_opt) != (H_t, W_t):
                # build fake profile for thermal (we only have profile for full raster)
                with rasterio.open(p) as src:
                    full_profile = src.profile
                # To resample properly, construct src profile for thermal only by copying and adjusting shape.
                src_profile = full_profile.copy()
                src_profile.update({
                    'count': thermal.shape[0],
                    'height': H_t,
                    'width': W_t
                })
                # target profile: optical grid
                target_profile = full_profile.copy()
                target_profile.update({
                    'count': optical.shape[0],
                    'height': H_opt,
                    'width': W_opt
                })
                thermal_res = resample_to_target(thermal, src_profile, target_profile, (H_opt, W_opt))
            else:
                thermal_res = thermal  # same grid

            # Normalize optical bands to [0,1] per image using percentile scaling to reduce outliers
            opt_norm = np.zeros_like(optical, dtype=np.float32)
            for i in range(optical.shape[0]):
                band = optical[i]
                p2, p98 = np.percentile(band, (2, 98))
                if p98 - p2 <= 0:
                    opt_norm[i] = np.clip((band - band.min()) / (band.max() - band.min() + 1e-9), 0, 1)
                else:
                    opt_norm[i] = np.clip((band - p2) / (p98 - p2), 0, 1)

            # For thermal, we keep raw values but scale to 0..1 for network training by linear normalization
            # Note: ideally use radiometric conversion and Kelvin units. Here we normalize per-image.
            therm = thermal_res
            tmin = np.nanpercentile(therm, 2)
            tmax = np.nanpercentile(therm, 98)
            therm_norm = np.clip((therm - tmin) / (tmax - tmin + 1e-9), 0, 1)

            # simulate low-res thermal (downsample by scale)
            therm_lr = downsample_image_float(therm_norm, SCALE, apply_psf=True)
            therm_input = upsample_image_to_shape(therm_lr, (H_opt, W_opt))  # this is what the network receives


            self.cache.append({
                'optical': opt_norm,          # (9,H,W) float32 [0,1]
                'thermal_input': therm_input, # (2,H,W) float32 [0,1]
                'thermal_target': therm_norm  # (2,H,W) float32 [0,1]
            })

    def __len__(self):
        # total patches approximation
        return len(self.cache) * self.patches_per_image

    def __getitem__(self, idx):
        img_idx = idx // self.patches_per_image
        sample = self.cache[img_idx]
        opt = sample['optical']
        t_in = sample['thermal_input']
        t_tar = sample['thermal_target']
        H, W = opt.shape[1], opt.shape[2]

        # Random crop
        ph = self.patch_size
        if H <= ph or W <= ph:
            # center pad or resize if image is too small
            # For simplicity, we'll center crop with padding
            pad_h = max(0, ph - H)
            pad_w = max(0, ph - W)
            opt_p = np.pad(opt, ((0,0),(pad_h//2,pad_h - pad_h//2),(pad_w//2,pad_w - pad_w//2)), mode='reflect')
            t_in_p = np.pad(t_in, ((0,0),(pad_h//2,pad_h - pad_h//2),(pad_w//2,pad_w - pad_w//2)), mode='reflect')
            t_tar_p = np.pad(t_tar, ((0,0),(pad_h//2,pad_h - pad_h//2),(pad_w//2,pad_w - pad_w//2)), mode='reflect')
            H, W = opt_p.shape[1], opt_p.shape[2]
            i = (H - ph) // 2
            j = (W - ph) // 2
        else:
            i = random.randint(0, H - ph)
            j = random.randint(0, W - ph)
            opt_p = opt
            t_in_p = t_in
            t_tar_p = t_tar

        opt_crop = opt_p[:, i:i+ph, j:j+ph]
        t_in_crop = t_in_p[:, i:i+ph, j:j+ph]
        t_tar_crop = t_tar_p[:, i:i+ph, j:j+ph]

        # augmentation
        if self.transforms:
            if random.random() > 0.5:
                # horizontal flip
                opt_crop = np.flip(opt_crop, axis=2).copy()
                t_in_crop = np.flip(t_in_crop, axis=2).copy()
                t_tar_crop = np.flip(t_tar_crop, axis=2).copy()
            if random.random() > 0.5:
                # vertical flip
                opt_crop = np.flip(opt_crop, axis=1).copy()
                t_in_crop = np.flip(t_in_crop, axis=1).copy()
                t_tar_crop = np.flip(t_tar_crop, axis=1).copy()
            k = random.randint(0,3)
            if k:
                opt_crop = np.rot90(opt_crop, k, axes=(1,2)).copy()
                t_in_crop = np.rot90(t_in_crop, k, axes=(1,2)).copy()
                t_tar_crop = np.rot90(t_tar_crop, k, axes=(1,2)).copy()

        # To torch tensors
        opt_t = torch.from_numpy(opt_crop).float()
        t_in_t = torch.from_numpy(t_in_crop).float()
        t_tar_t = torch.from_numpy(t_tar_crop).float()

        return {
            'optical': opt_t,          # (9, ph, ph)
            'thermal_in': t_in_t,      # (2, ph, ph)
            'thermal_tar': t_tar_t     # (2, ph, ph)
        }

# -------------------------
# Model: Dual-encoder U-Net fusion (small)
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
        # optical encoder
        self.opt_conv1 = conv_block(n_opt, base_filters)
        self.opt_down1 = Down(base_filters, base_filters*2)
        self.opt_down2 = Down(base_filters*2, base_filters*4)
        self.opt_down3 = Down(base_filters*4, base_filters*8)

        # thermal encoder
        self.th_conv1 = conv_block(n_therm, base_filters)
        self.th_down1 = Down(base_filters, base_filters*2)
        self.th_down2 = Down(base_filters*2, base_filters*4)
        self.th_down3 = Down(base_filters*4, base_filters*8)

        # fusion bottleneck
        self.bottleneck = conv_block(base_filters*16, base_filters*16)

        # decoder
        self.up3 = Up(base_filters*16, base_filters*8)
        self.up2 = Up(base_filters*8, base_filters*4)
        self.up1 = Up(base_filters*4, base_filters*2)
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_filters*2, base_filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters, n_therm, kernel_size=1)
        )

    def forward(self, opt, th):
        # encode optical
        o1 = self.opt_conv1(opt)
        o2 = self.opt_down1(o1)
        o3 = self.opt_down2(o2)
        o4 = self.opt_down3(o3)

        # encode thermal
        t1 = self.th_conv1(th)
        t2 = self.th_down1(t1)
        t3 = self.th_down2(t2)
        t4 = self.th_down3(t3)

        # fuse by concatenation at deepest level
        x = torch.cat([o4, t4], dim=1)
        x = self.bottleneck(x)

        # decode
        x = self.up3(x, torch.cat([o3, t3], dim=1))
        x = self.up2(x, torch.cat([o2, t2], dim=1))
        x = self.up1(x, torch.cat([o1, t1], dim=1))
        out = self.final_conv(x)
        return out

# -------------------------
# Training loop
# -------------------------
def train():
    tif_files = find_all_bands_tifs(DATA_ROOT)
    if len(tif_files) == 0:
        raise FileNotFoundError(f"No all_bands.tif found under {DATA_ROOT}")

    # split train/test
    random.shuffle(tif_files)
    n = len(tif_files)
    n_train = int(0.8 * n)
    train_files = tif_files[:n_train]
    val_files = tif_files[n_train:]

    # train_ds = ThermalSRDataset(train_files, patch_size=PATCH_SIZE, patches_per_image=32, transforms=True)
    # val_ds = ThermalSRDataset(val_files, patch_size=PATCH_SIZE, patches_per_image=16, transforms=False)
    train_ds = ThermalSRDatasetFull(files=train_files, scale=SCALE)
    val_ds = ThermalSRDatasetFull(files=val_files, scale=SCALE)
    with open(os.path.join(OUT_DIR, "train_files.txt"), "w") as f:
        f.write("\n".join(train_files))
    with open(os.path.join(OUT_DIR, "test_files.txt"), "w") as f:
        f.write("\n".join(val_files))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = DualUNetFusion(n_opt=9, n_therm=2, base_filters=32).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_val_loss = 1e9

    for epoch in range(1, EPOCHS+1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} train")
        for batch in pbar:
            opt = batch['optical'].to(DEVICE)    # (B,9,H,W)
            tin = batch['thermal_in'].to(DEVICE) # (B,2,H,W)
            tare = batch['thermal_tar'].to(DEVICE)

            optimizer.zero_grad()
            pred = model(opt, tin)  # (B,2,H,W)

            loss_l1 = F.l1_loss(pred, tare)
            loss_ssim = ssim_loss(pred, tare)
            loss_grad = gradient_loss(pred, tare)
            loss = loss_l1 + 0.5 * loss_ssim + 0.1 * loss_grad

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'loss': running_loss / (pbar.n + 1e-9)})

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} valid"):
                opt = batch['optical'].to(DEVICE)
                tin = batch['thermal_in'].to(DEVICE)
                tare = batch['thermal_tar'].to(DEVICE)
                pred = model(opt, tin)

                loss_l1 = F.l1_loss(pred, tare)
                loss_ssim = ssim_loss(pred, tare)
                loss_grad = gradient_loss(pred, tare)
                loss = loss_l1 + 0.5 * loss_ssim + 0.1 * loss_grad
                val_loss += loss.item()

        val_loss = val_loss / (len(val_loader) + 1e-9)
        print(f"Epoch {epoch} -> Train loss avg {running_loss/len(train_loader):.6f}  Val loss {val_loss:.6f}")

        # save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_loss': val_loss
            }, os.path.join(OUT_DIR, 'best_model.pth'))
            print(f"Saved best model (val_loss={val_loss:.6f})")

    # save final
    torch.save(model.state_dict(), os.path.join(OUT_DIR, 'final_model.pth'))
    print("Training finished.")

# -------------------------
# Inference helper to process a single all_bands.tif and save outputs
# -------------------------
def infer_and_save(tif_path, model_path=None, out_path=None):
    if model_path is None:
        model_path = os.path.join(OUT_DIR, 'final_model.pth')
    if out_path is None:
        out_path = os.path.join(OUT_DIR, Path(tif_path).parent.name + "_pred_thermal.tif")

    model = DualUNetFusion(n_opt=9, n_therm=2, base_filters=32).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    arr, profile = read_all_bands(tif_path)
    optical = arr[0:9].astype(np.float32)
    thermal = arr[9:11].astype(np.float32)

    # normalize optical same as during training:
    opt_norm = np.zeros_like(optical, dtype=np.float32)
    for i in range(optical.shape[0]):
        band = optical[i]
        p2, p98 = np.percentile(band, (2, 98))
        if p98 - p2 <= 0:
            opt_norm[i] = np.clip((band - band.min()) / (band.max() - band.min() + 1e-9), 0, 1)
        else:
            opt_norm[i] = np.clip((band - p2) / (p98 - p2), 0, 1)

    # resample thermal to optical grid if shapes differ
    _, H_opt, W_opt = optical.shape
    _, H_th, W_th = thermal.shape
    if (H_opt, W_opt) != (H_th, W_th):
        with rasterio.open(tif_path) as src:
            full_profile = src.profile
        src_profile = full_profile.copy()
        src_profile.update({'count': thermal.shape[0], 'height': H_th, 'width': W_th})
        tgt_profile = full_profile.copy()
        tgt_profile.update({'count': optical.shape[0], 'height': H_opt, 'width': W_opt})
        thermal_res = resample_to_target(thermal, src_profile, tgt_profile, (H_opt, W_opt))
    else:
        thermal_res = thermal

    # normalize thermal same as training
    tmin = np.nanpercentile(thermal_res, 2)
    tmax = np.nanpercentile(thermal_res, 98)
    therm_norm = np.clip((thermal_res - tmin) / (tmax - tmin + 1e-9), 0, 1)
    # simulate LR and upsample (same scale)
    therm_lr = downsample_image_float(therm_norm, SCALE, apply_psf=True)
    therm_input = upsample_image_to_shape(therm_lr, (H_opt, W_opt))  # this is what the network receives


    # to torch
    opt_t = torch.from_numpy(opt_norm[None]).float().to(DEVICE)  # (1,9,H,W)
    tin_t = torch.from_numpy(therm_input[None]).float().to(DEVICE)  # (1,2,H,W)
    with torch.no_grad():
        pred = model(opt_t, tin_t).cpu().numpy()[0]  # (2,H,W) normalized 0..1

    # rescale pred back to original thermal units
    pred_rescaled = pred * (tmax - tmin) + tmin

    # Save as GeoTIFF with same profile but two bands
    out_profile = profile.copy()
    out_profile.update({'count': pred_rescaled.shape[0], 'dtype': 'float32'})
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(pred_rescaled.astype(np.float32))

    print(f"Saved predicted thermal to {out_path}")

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'infer'], default='train')
    parser.add_argument("--data_root", type=str, default=DATA_ROOT)
    parser.add_argument("--tif", type=str, help="Single all_bands.tif for inference")
    parser.add_argument("--model", type=str, help="Path to model for inference")
    parser.add_argument("--out", type=str, help="Output path for inference")
    args = parser.parse_args()

    # override global if provided
    if args.data_root:
        DATA_ROOT = args.data_root

    if args.mode == 'train':
        print("Starting training...")
        train()
    else:
        if not args.tif:
            raise ValueError("Please provide --tif for inference mode.")
        infer_and_save(args.tif, model_path=args.model, out_path=args.out)
