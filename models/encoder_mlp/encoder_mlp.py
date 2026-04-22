import torch
import torch.nn as nn

class EncoderMLP(nn.Module):
    def __init__(self, latent_channels=64):
        super(EncoderMLP, self).__init__()
        
        # --- ENCODER (Early Fusion) ---
        # Input: [Batch, 6, 256, 256] (Image t and Image t+1 stacked)
        self.encoder = nn.Sequential(
            # 256x256 -> 128x128
            nn.Conv2d(6, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 128x128 -> 64x64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 64x64 -> 32x32
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 -> 16x16
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 8x8
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # --- SPATIAL BOTTLENECK ---
        # 1x1 Convolutions to reduce feature depth without destroying the 8x8 grid
        self.bottleneck_encode = nn.Conv2d(512, latent_channels, kernel_size=1)

        self.spatial_reduction = nn.Sequential(
            nn.Conv2d(latent_channels, 256, kernel_size=3, stride=2, padding=1), # 8x8 -> 4x4
            nn.BatchNorm2d(256),
            nn.Dropout2d(0.3),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1), # 4x4 -> 2x2
            nn.BatchNorm2d(512),
            nn.Dropout2d(0.3),
            nn.ReLU(inplace=True)
        )

        # MLP taking 2 vectors of size latent_dim and outputting a 9-vector of relative transform parameters (6DOF rotation + 3D translation)
        self.mlp = nn.Sequential(
            nn.Linear(512 * 2 * 2, 2048),
            nn.Dropout(0.3),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 1024),
            nn.Dropout(0.3),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 9) # Output: [6DOF rotation (6), 3D translation (3) = 9 total parameters]
        )

    def forward(self, img1, img2):
        # 1. Stack the two images along the channel dimension
        x = torch.cat([img1, img2], dim=1) # Shape: [Batch, 6, 256, 256]
        # Encode both images into latent vectors
        latent1 = self.encoder(x)
        latent1 = self.bottleneck_encode(latent1)
        latent1 = self.spatial_reduction(latent1)
        latent1 = latent1.view(latent1.size(0), -1) # Flatten to [Batch, 256*2*2]

        relative_transform = self.mlp(latent1) # [Batch, 9]

        rot_raw = relative_transform[:, :6] # First 6 values for rotation
        trans = relative_transform[:, 6:] # Last 3 values for translation

        rot_activated = torch.tanh(rot_raw) # Constrain rotation outputs to [-1, 1] for stability

        return torch.cat((rot_activated, trans), dim=1) # Final output: [Batch, 9]