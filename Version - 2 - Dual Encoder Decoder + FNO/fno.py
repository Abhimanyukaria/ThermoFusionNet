# train_fno.py

import os
import glob
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import vgg19, VGG19_Weights
from tqdm import tqdm

# ==============================================================================
# 1. Configuration & Hyperparameters
# ==============================================================================

class Config:
    DATA_DIR = "./ssl4eo_l_oli_tirs_toa_benchmark/" # IMPORTANT: Set your data directory path
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 8
    NUM_EPOCHS = 10
    LR = 2e-4
    B1 = 0.5 # Adam optimizer beta1
    B2 = 0.999 # Adam optimizer beta2
    IMG_SIZE = 264
    OPTICAL_BANDS = 9
    THERMAL_BANDS = 2
    ENCODER_OUT_CHANNELS = 256
    FNO_MODES = 16 # Number of Fourier modes to truncate
    FNO_BLOCKS = 4 # Number of FNO blocks
    # Loss weights
    LAMBDA_CYCLE = 10.0
    LAMBDA_ADV = 1.0
    LAMBDA_PERCEPTUAL = 5.0
    # VGG perceptual loss expects specific bands (e.g., Red, Green, Blue)
    # Assuming Landsat 8 bands: B4=Red, B3=Green, B2=Blue. Indices are 0-based.
    RGB_BANDS_IDX = [3, 2, 1]


# ==============================================================================
# 2. Data Loading
# ==============================================================================

def normalize(band):
    """Clip outliers and scale to [-1, 1]"""
    p1, p99 = np.percentile(band, (1, 99))
    band = np.clip(band, p1, p99)
    return 2 * ((band - p1) / (p99 - p1 + 1e-8)) - 1

class ThermalSuperResDataset(Dataset):
    def __init__(self, root_dir):
        self.files = glob.glob(f"{root_dir}/*/*/*.tif")
        if not self.files:
            raise FileNotFoundError(
                f"No .tif files found. Check the DATA_DIR path in Config. "
                f"It should point to the parent directory of numbered folders."
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        with rasterio.open(file_path) as src:
            all_bands = src.read() # Shape: (11, 264, 264)

        # Separate optical and thermal bands
        optical = all_bands[:Config.OPTICAL_BANDS, :, :]
        thermal = all_bands[9:, :, :]

        # Normalize each band separately
        optical = np.array([normalize(band) for band in optical]).astype(np.float32)
        thermal = np.array([normalize(band) for band in thermal]).astype(np.float32)

        return {
            "optical": torch.from_numpy(optical),
            "thermal_lr": torch.from_numpy(thermal)
        }

# ==============================================================================
# 3. Model Components
# ==============================================================================

# ---------------------------
# 3.1. Encoders
# ---------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
        )
        self.conv_skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.conv_block(x) + self.conv_skip(x)

class OpticalEncoder(nn.Module):
    def __init__(self, in_channels=9, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResidualBlock(64, 128),
            ResidualBlock(128, out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)

class ThermalEncoder(nn.Module):
    def __init__(self, in_channels=2, out_channels=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------
# 3.2. FNO Core
# ---------------------------
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes, self.modes, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        # FFT
        x_ft = torch.fft.rfft2(x)
        # Multiply the truncated Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes, :self.modes] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :self.modes, :self.modes], self.weights)
        # Inverse FFT
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class FNOBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.spectral_conv = SpectralConv2d(in_channels, out_channels, modes)
        self.spatial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, x):
        x_fourier = self.spectral_conv(x)
        x_spatial = self.spatial_conv(x)
        return self.activation(x_fourier + x_spatial)

# ---------------------------
# 3.3. Decoder
# ---------------------------
class Decoder(nn.Module):
    def __init__(self, in_channels=512, out_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=1),
        )
    def forward(self, x):
        return self.net(x)

# ---------------------------
# 3.4. Generator (Full Model)
# ---------------------------
class Generator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.optical_encoder = OpticalEncoder(in_channels=config.OPTICAL_BANDS, out_channels=config.ENCODER_OUT_CHANNELS)
        self.thermal_encoder = ThermalEncoder(in_channels=config.THERMAL_BANDS, out_channels=config.ENCODER_OUT_CHANNELS)

        fno_layers = []
        fused_channels = config.ENCODER_OUT_CHANNELS * 2
        for _ in range(config.FNO_BLOCKS):
            fno_layers.append(FNOBlock(fused_channels, fused_channels, config.FNO_MODES))
        self.fno_core = nn.Sequential(*fno_layers)
        
        self.decoder = Decoder(in_channels=fused_channels, out_channels=config.THERMAL_BANDS)

    def forward(self, optical, thermal):
        opt_feat = self.optical_encoder(optical)
        therm_feat = self.thermal_encoder(thermal)
        fused_feat = torch.cat([opt_feat, therm_feat], dim=1)
        fno_out = self.fno_core(fused_feat)
        return self.decoder(fno_out)


# ---------------------------
# 3.5. Discriminator (PatchGAN)
# ---------------------------
class Discriminator(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()

        def discriminator_block(in_filters, out_filters, stride=2, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=stride, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512, stride=1),
            nn.Conv2d(512, 1, 4, padding=1),
        )

    def forward(self, img):
        return self.model(img)


# ==============================================================================
# 4. Loss Functions
# ==============================================================================
class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features[:35].eval().to(device)
        self.vgg = nn.Sequential(*vgg)
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.loss = nn.L1Loss()
        # VGG expects normalized inputs
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def vgg_preprocess(self, tensor):
        # Assumes input tensor is in range [-1, 1]
        tensor = (tensor + 1) / 2 # Scale to [0, 1]
        tensor = (tensor - self.mean) / self.std
        return tensor

    def forward(self, generated_thermal, optical_guide):
        # Prepare optical guide: select RGB bands and preprocess
        optical_rgb = optical_guide[:, Config.RGB_BANDS_IDX, :, :]
        optical_vgg_input = self.vgg_preprocess(optical_rgb)
        optical_features = self.vgg(optical_vgg_input)

        # Prepare generated thermal: process each band separately and average loss
        total_loss = 0
        for i in range(generated_thermal.shape[1]):
            thermal_band = generated_thermal[:, i:i+1, :, :].repeat(1, 3, 1, 1) # Repeat to create 3 channels
            thermal_vgg_input = self.vgg_preprocess(thermal_band)
            thermal_features = self.vgg(thermal_vgg_input)
            total_loss += self.loss(thermal_features, optical_features)
            
        return total_loss / generated_thermal.shape[1]

# ==============================================================================
# 5. Training Loop
# ==============================================================================

# ==============================================================================
# 5. Training Loop (Corrected)
# ==============================================================================

def train():
    print(f"Using device: {Config.DEVICE}")
    # --- Initialize Models ---
    generator = Generator(Config).to(Config.DEVICE)
    discriminator = Discriminator(in_channels=Config.THERMAL_BANDS).to(Config.DEVICE)

    # --- Initialize Losses ---
    criterion_adv = nn.BCEWithLogitsLoss()
    criterion_cycle = nn.L1Loss()
    criterion_perceptual = PerceptualLoss(Config.DEVICE)
    
    # --- Initialize Optimizers ---
    optimizer_g = optim.Adam(generator.parameters(), lr=Config.LR, betas=(Config.B1, Config.B2))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=Config.LR, betas=(Config.B1, Config.B2))

    # --- Dataloader ---
    # NOTE: I've reduced the batch size as a precaution against memory errors.
    # You can increase it again if your GPU can handle it.
    dataset = ThermalSuperResDataset(root_dir=Config.DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

    # --- Training ---
    for epoch in range(Config.NUM_EPOCHS):
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
        for batch in progress_bar:
            optical = batch["optical"].to(Config.DEVICE)
            thermal_lr = batch["thermal_lr"].to(Config.DEVICE)
            
            # ---------------------
            #  Train Generator
            # ---------------------
            optimizer_g.zero_grad()
            
            # Generate HR thermal image
            generated_hr = generator(optical, thermal_lr)

            # --- FIX: Create labels dynamically based on discriminator output ---
            pred_g_fake = discriminator(generated_hr)
            loss_adv = criterion_adv(pred_g_fake, torch.ones_like(pred_g_fake))

            # Cycle-Consistency Loss
            downsampled_gen = nn.functional.interpolate(generated_hr, size=thermal_lr.shape[2:], mode='bicubic', align_corners=False)
            loss_cycle = criterion_cycle(downsampled_gen, thermal_lr)

            # Perceptual Loss
            loss_perceptual = criterion_perceptual(generated_hr, optical)

            # Total Generator Loss
            loss_g = (loss_adv * Config.LAMBDA_ADV +
                      loss_cycle * Config.LAMBDA_CYCLE +
                      loss_perceptual * Config.LAMBDA_PERCEPTUAL)

            loss_g.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            # --- FIX: Create labels dynamically for real and fake loss ---
            # Real loss
            pred_real = discriminator(thermal_lr)
            loss_real = criterion_adv(pred_real, torch.ones_like(pred_real))

            # Fake loss
            pred_fake = discriminator(generated_hr.detach())
            loss_fake = criterion_adv(pred_fake, torch.zeros_like(pred_fake))
            
            # Total Discriminator Loss
            loss_d = (loss_real + loss_fake) * 0.5
            
            loss_d.backward()
            optimizer_d.step()
            
            # --- Logging ---
            progress_bar.set_postfix(
                G_loss=f"{loss_g.item():.4f}",
                D_loss=f"{loss_d.item():.4f}",
                G_adv=f"{loss_adv.item():.4f}",
                G_cycle=f"{loss_cycle.item():.4f}",
                G_perc=f"{loss_perceptual.item():.4f}"
            )

        # Save model checkpoint (optional)
        if (epoch + 1) % 10 == 0:
            torch.save(generator.state_dict(), f"generator_epoch_{epoch+1}.pth")
            torch.save(discriminator.state_dict(), f"discriminator_epoch_{epoch+1}.pth")
if __name__ == "__main__":
    train()