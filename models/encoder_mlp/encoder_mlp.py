import torch
import torch.nn as nn

class EncoderMLP(nn.Module):
    def __init__(self, latent_dim=1024):
        super(EncoderMLP, self).__init__()
        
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

        # MLP taking 2 vectors of size latent_dim and outputting a 9-vector of relative transform parameters (6DOF rotation + 3D translation)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 9) # Output: [6DOF rotation (6), 3D translation (3) = 9 total parameters]
        )

    def forward(self, img1, img2):
        # Encode both images into latent vectors
        latent1 = self.encoder(img1)
        latent1 = latent1.view(latent1.size(0), -1) # Flatten to [Batch, 512*8*8]
        latent1 = self.fc_encode(latent1) # Map to [Batch, latent_dim]

        latent2 = self.encoder(img2)
        latent2 = latent2.view(latent2.size(0), -1) # Flatten to [Batch, 512*8*8]
        latent2 = self.fc_encode(latent2) # Map to [Batch, latent_dim]

        # Concatenate the two latent vectors and pass through MLP to get relative transform
        combined_latent = torch.cat((latent1, latent2), dim=1) # [Batch, latent_dim * 2]
        relative_transform = self.mlp(combined_latent) # [Batch, 9]

        rot_raw = relative_transform[:, :6] # First 6 values for rotation
        trans = relative_transform[:, 6:] # Last 3 values for translation

        rot_activated = torch.tanh(rot_raw) # Constrain rotation outputs to [-1, 1] for stability

        return torch.cat((rot_activated, trans), dim=1) # Final output: [Batch, 9]