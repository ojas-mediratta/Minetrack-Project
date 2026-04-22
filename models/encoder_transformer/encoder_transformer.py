# import torch
# import torch.nn as nn
# from autoencoder_dual.autoencoder_dual import AutoencoderDual

# class EncoderTransformer(nn.Module):
#     def __init__(self, 
#                 latent_channels=64,
#                 num_layers=3, 
#                 nhead=8, 
#                 dim_feedforward=2048, 
#                 dropout=0.3, 
#                 num_outputs=9, 
#                 max_seq_len=100):
#         super(EncoderTransformer, self).__init__()
#         self.autoencoderDual = AutoencoderDual(latent_channels)
#         self.encoder = self.autoencoderDual.encoder
#         self.bottleneck_encode = self.autoencoderDual.bottleneck_encode

#         self.spatial_reduction = nn.Sequential(
#             nn.Conv2d(latent_channels, 128, kernel_size=3, stride=2, padding=1), # 8x8 -> 4x4
#             nn.BatchNorm2d(128),
#             nn.Dropout2d(0.3),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 4x4 -> 2x2
#             nn.BatchNorm2d(256),
#             nn.Dropout2d(0.3),
#             nn.ReLU(inplace=True)
#         )

#         # Learnable Positional Encoding -> randomly initialized
#         self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, 1024))

#         # Input/output will be in the form of [batch, seq, feature]
#         encoder_layer = nn.TransformerEncoderLayer(d_model=1024, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

#         # Regression head
#         self.regressor = nn.Sequential(
#             nn.Linear(256 * 2 * 2, 512),
#             nn.Dropout(0.3),
#             nn.ReLU(inplace=True),
#             nn.Linear(512, 256),
#             nn.Dropout(0.3),
#             nn.ReLU(inplace=True),
#             nn.Linear(256, num_outputs) # Output: 
#         )

#     def forward(self, x):
#         # x is [batch, seq_length, 3, 256, 256]
#         # Each time you want to encode pairs of images separately
#         b, s, _, h, w = x.shape
        
#         # Create overlapping pairs
#         x_prev, x_next = x[:,:-1,:,:,:], x[:,1:,:,:,:]
#         pairs = torch.cat([x_prev, x_next], dim=2).reshape(-1, 6, h, w)

#         # Pass flattened pairs (batch*seq, 6, 256, 256) through CNN
#         latents = self.encoder(pairs)
#         latents = self.bottleneck_encode(latents)           # [batch*(seq-1), 64, 8, 8]
#         features = self.spatial_reduction(latents)          # [batch*(seq-1), 256, 2, 2]
#         features = torch.flatten(features, start_dim=1)     # [batch*(seq-1), 1024]
#         t_input = features.view(b, s-1, -1)               # [batch, seq-1, 1024]
#         if t_input.size(1) > self.pos_embedding.size(1):
#             raise ValueError(
#                 f"Sequence too long: got {t_input.size(1)} tokens, "
#                 f"but max_seq_len={self.pos_embedding.size(1)}"
#             )
#         t_input = t_input + self.pos_embedding[:, :t_input.size(1), :]

#         t_out = self.transformer_encoder(t_input)
#         out = self.regressor(t_out)  # Take last time step

#         rotation, translation = torch.tanh(out[:, :, :6]), out[:, :, 6:] 
        
#         return torch.cat((rotation, translation), dim=2)

import torch
import torch.nn as nn
import numpy as np
from autoencoder_dual.autoencoder_dual import AutoencoderDual

class EncoderTransformer(nn.Module):
    def __init__(self, latent_channels=64, num_layers=3, nhead=8, num_outputs=9, max_seq_len=100):
        super(EncoderTransformer, self).__init__()
        self.autoencoderDual = AutoencoderDual(latent_channels)
        self.encoder = self.autoencoderDual.encoder
        self.bottleneck_encode = self.autoencoderDual.bottleneck_encode
        
        # Remove Dropout2d from spatial reduction for more stable regression features
        self.spatial_reduction = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # Fixed Sinusoidal Positional Encoding
        self.register_buffer('pos_encoding', self._generate_sinusoidal_pos_encoding(max_seq_len, 1024))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=1024, nhead=nhead, dim_feedforward=2048, 
            dropout=0.1, batch_first=True, norm_first=True # norm_first helps with training stability
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(256 * 2 * 2, 512),
            nn.Dropout(0.3),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.Dropout(0.3),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_outputs) # Output: 
        )


    def _generate_sinusoidal_pos_encoding(self, length, dim):
        encoding = torch.zeros(length, dim)
        position = torch.arange(0, length).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * -(np.log(10000.0) / dim))
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        return encoding.unsqueeze(0) # (1, L, D)

    def forward(self, x):
        b, s, c, h, w = x.shape
        x_prev, x_next = x[:,:-1], x[:,1:]
        pairs = torch.cat([x_prev, x_next], dim=2).reshape(-1, 6, h, w)

        features = self.encoder(pairs)
        features = self.bottleneck_encode(features)
        features = self.spatial_reduction(features)
        
        # [batch * (seq-1), 1024]
        t_input = torch.flatten(features, start_dim=1).view(b, s-1, 1024)
        
        # Add the fixed positional encoding
        t_input = t_input + self.pos_encoding[:, :s-1, :]

        # Standard Transformer processing
        t_out = self.transformer_encoder(t_input)
        out = self.regressor(t_out)

        # SE3 Output Splitting
        rotation = torch.tanh(out[:, :, :6])
        translation = out[:, :, 6:]
        return torch.cat((rotation, translation), dim=2)