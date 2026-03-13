import torch
import torch.nn as nn

class AutoencoderDual(nn.Module):
    def __init__(self, latent_channels=64): 
        super(AutoencoderDual, self).__init__()
        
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
        self.bottleneck_decode = nn.Conv2d(latent_channels, 512, kernel_size=1)
        
        # --- DECODER 1: TEXTURE (Image 1) ---
        # Uses Sigmoid to squash output between [0.0, 1.0]
        self.decoder_image = self._build_decoder_branch(out_channels=3, final_activation=nn.Sigmoid())
        
        # --- DECODER 2: DIFFERENCE (Image 2 - Image 1) ---
        # Uses Tanh to squash output between [-1.0, 1.0] because pixel diffs can be negative
        self.decoder_diff = self._build_decoder_branch(out_channels=3, final_activation=nn.Tanh())

    def _build_decoder_branch(self, out_channels, final_activation):
        """Helper function to build identical decoder branches with different final layers."""
        return nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
            final_activation 
        )

    def forward(self, img1, img2):
        # 1. Stack the two images along the channel dimension
        x = torch.cat([img1, img2], dim=1) # Shape: [Batch, 6, 256, 256]
        
        # 2. Encode to deep spatial features
        x = self.encoder(x)
        
        # 3. Compress to spatial latent space (This is what your MLP will eventually use)
        spatial_latent = self.bottleneck_encode(x)
        
        # 4. Decompress back to 512 channels for the decoders
        decoding_base = self.bottleneck_decode(spatial_latent)
        
        # 5. Branch out to the two task heads
        rec_image = self.decoder_image(decoding_base)
        rec_diff = self.decoder_diff(decoding_base)
        
        # Return both reconstructions and the latent space for future use
        return rec_image, rec_diff, spatial_latent