import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import os
from autoencoder_standard.autoencoder import SimpleAutoencoder
# from dataset_utilities.frame_dataset import MinecraftFrameDataset
from dataset_utilities.extracted_frames_dataset import ExtractedFramesDataset
from torch.utils.data import DataLoader, random_split
from pytorch_msssim import ssim

class SSIM_L1_Loss(nn.Module):
    def __init__(self, alpha=0.85):
        super(SSIM_L1_Loss, self).__init__()
        self.alpha = alpha
        self.l1_loss = nn.L1Loss()

    def forward(self, predicted, target):
        # 1. Calculate L1 Loss (Mean Absolute Error)
        l1 = self.l1_loss(predicted, target)
        
        # 2. Calculate SSIM
        # data_range=1.0 because our images are normalized between 0.0 and 1.0
        # size_average=True returns a scalar loss for the batch
        ssim_val = ssim(predicted, target, data_range=1.0, size_average=True)
        
        # SSIM returns a score from 0 to 1 (1 is perfect). 
        # We want to MINIMIZE loss, so we use (1 - ssim_val)
        ssim_loss = 1.0 - ssim_val
        
        # 3. Combine them
        combined_loss = (self.alpha * ssim_loss) + ((1.0 - self.alpha) * l1)
        
        return combined_loss

def train_autoencoder(model, train_dataloader, val_dataloader, num_epochs=50, save_every=5, save_dir="checkpoints"):
    # 1. Setup Device (Automatically use your GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    # 2. Setup Loss and Optimizer
    # Mean Squared Error (MSE) compares the original pixel to the reconstructed pixel
    # criterion = nn.MSELoss() 
    criterion = SSIM_L1_Loss(alpha=0.85) # Custom loss that combines SSIM and L1 for better perceptual quality
    # Adam is the standard, highly effective optimizer for autoencoders
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 3. Create a folder to hold your saved models
    os.makedirs(save_dir, exist_ok=True)

    # Minimal metrics logging (one line per epoch)
    metrics_dir = "metrics"
    metrics_path = os.path.join(metrics_dir, "autoencoder_val_metrics.txt")
    os.makedirs(metrics_dir, exist_ok=True)
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("epoch\tval_loss\tval_psnr_db\n")

    # 4. The Main Loop
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
    }
    
    for epoch in range(1, num_epochs + 1):
        model.train() # Tell PyTorch we are in training mode
        running_loss = 0.0
        
        for batch_idx, frames in enumerate(train_dataloader):
            # Move your 256x256 image batch to the GPU
            # frames = frames.to(device)
            frames = frames.to(device, non_blocking=True).float() / 255.0

            # --- Forward Pass ---
            optimizer.zero_grad()              # Wipe the gradients from the last batch
            reconstructed = model(frames)      # Compress and decompress the image
            
            # Calculate the difference between the original and the reconstruction
            loss = criterion(reconstructed, frames)
            
            # --- Backward Pass (Learning) ---
            loss.backward()                    # Calculate how to adjust the weights
            optimizer.step()                   # Actually adjust the weights

            running_loss += loss.item()
            
            # Print a status update every 50 batches
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx}/{len(train_dataloader)}], Loss: {loss.item():.6f}")
        
        model.eval()  # Set the model to evaluation mode for validation
        val_loss = 0.0
        val_psnr = 0.0
        with torch.no_grad():  # Disable gradient calculations for validation
            for val_frames in val_dataloader:
                val_frames = val_frames.to(device, non_blocking=True).float() / 255.0
                val_reconstructed = model(val_frames)
                batch_loss = criterion(val_reconstructed, val_frames).item()
                val_loss += batch_loss

                # Compute a simple PSNR metric on the validation set for quantitative reconstruction quality
                mse = F.mse_loss(val_reconstructed, val_frames).item()
                if mse > 0:
                    psnr = 10 * math.log10(1.0 / mse)
                    val_psnr += psnr
        avg_val_loss = val_loss / len(val_dataloader)
        avg_val_psnr = val_psnr / len(val_dataloader)
        print(f"==> Epoch {epoch} Validation Loss: {avg_val_loss:.6f}, PSNR: {avg_val_psnr:.2f} dB")
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch}\t{avg_val_loss:.6f}\t{avg_val_psnr:.4f}\n")
        
        # Calculate the average loss across the entire epoch
        epoch_loss = running_loss / len(train_dataloader)
        print(f"==> Epoch {epoch} Complete. Average Loss: {epoch_loss:.6f}")
        history["epoch"].append(epoch)
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(avg_val_loss)

        # --- Checkpointing (Saving) ---
        if epoch % save_every == 0:
            checkpoint_path = os.path.join(save_dir, f"autoencoder_epoch_{epoch}.pth")
            # We save the 'state_dict' (the raw weights), not the entire class object. This is best practice.
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

    return history

# --- Execution ---
if __name__ == "__main__":
    # Assuming dataset and dataloader are already initialized from the previous step...
    # dataset = MinecraftFrameDataset(runs_directory="../data/nether/"
    dataset = ExtractedFramesDataset(extracted_dir="../data/nether/")
    total_size = len(dataset)
    val_size = int(0.10 * total_size)
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    # 1. Initialize your model
    autoencoder = SimpleAutoencoder(latent_dim=1024)
    
    # 2. Start training! (Saves every 2 epochs for demonstration)
    train_autoencoder(autoencoder, train_dataloader, val_dataloader, num_epochs=20, save_every=2)
