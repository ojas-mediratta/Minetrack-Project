import torch
import torch.nn as nn

class SimpleAutoencoder(nn.Module):
    def __init__(self, latent_dim=512):
        super(SimpleAutoencoder, self).__init__()
        
        # --- ENCODER ---
        # Input: [Batch, 3, 256, 256]
        self.encoder = nn.Sequential(
            # 256x256 -> 128x128
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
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
        
        # Flatten the 8x8x512 tensor into a 1D vector and map to latent_dim
        self.fc_encode = nn.Linear(512 * 8 * 8, latent_dim)
        
        # --- DECODER ---
        # Map the latent vector back to the 8x8x512 tensor shape
        self.fc_decode = nn.Linear(latent_dim, 512 * 8 * 8)
        
        self.decoder = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 64x64 -> 128x128
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 128x128 -> 256x256
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            # We use Sigmoid at the very end to squash pixel values between 0.0 and 1.0
            nn.Sigmoid() 
        )

    def forward(self, x):
        # 1. Encode
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        latent = self.fc_encode(x)
        
        # 2. Decode
        x = self.fc_decode(latent)
        # Reshape back to [Batch, Channels, Height, Width]
        x = x.view(-1, 512, 8, 8) 
        reconstruction = self.decoder(x)
        
        return reconstruction