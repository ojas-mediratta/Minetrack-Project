import torch
import torch.nn as nn
from autoencoder_dual.autoencoder_dual import AutoencoderDual

class EncoderLSTM(nn.Module):
    def __init__(self, latent_channels=64, hidden_dim=1024, layer_dim=2, num_outputs=9):
        super(EncoderLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim

        self.autoencoderDual = AutoencoderDual(latent_channels)
        self.encoder = self.autoencoderDual.encoder
        self.bottleneck_encode = self.autoencoderDual.bottleneck_encode

        self.spatial_reduction = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, stride=2, padding=1), # 8x8 -> 4x4
            nn.BatchNorm2d(128),
            nn.Dropout2d(0.3),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 4x4 -> 2x2
            nn.BatchNorm2d(256),
            nn.Dropout2d(0.3),
            nn.ReLU(inplace=True)
        )

        # Input/output will be in the form of [batch, seq, feature]
        self.lstm = nn.LSTM(input_size=1024, hidden_size=hidden_dim, num_layers=layer_dim, batch_first=True)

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

    def forward(self, x, h0=None, c0=None):
        # x is [batch, seq_length, 3, 256, 256]
        # Each time you want to encode pairs of images separately
        b, s, _, h, w = x.shape
        
        # Create overlapping pairs
        x_prev, x_next = x[:,:-1,:,:,:], x[:,1:,:,:,:]
        pairs = torch.cat([x_prev, x_next], dim=2).view(-1, 6, h, w)

        # Pass flattened pairs (batch*seq, 6, 256, 256) through CNN
        latents = self.encoder(pairs)
        latents = self.bottleneck_encode(latents)   # [batch*seq, 64, 8, 8]
        features = self.spatial_reduction(latents)  # [batch*seq, 1024]
        lstm_input = features.view(b, s-1, -1)      # [batch, seq-1, features]

        if h0 is None or c0 is None:
            h0 = torch.zeros(1*self.layer_dim, b, self.hidden_dim, device=x.device)
            c0 = torch.zeros(1*self.layer_dim, b, self.hidden_dim, device=x.device)

        out, (hn, cn) = self.lstm(lstm_input, (h0, c0))
        out = self.regressor(out[:, :, :])  # Take last time step

        rotation, translation = torch.tanh(out[:, :, :6]), out[:, :, 6:] 
        
        return torch.cat((rotation, translation), dim=2), hn, cn
    