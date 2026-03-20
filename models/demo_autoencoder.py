import torch
import torch.nn as nn
import torch.optim as optim
import os
from autoencoder_standard.autoencoder import SimpleAutoencoder
from dataset_utilities.extracted_frames_dataset import ExtractedFramesDataset
from torch.utils.data import DataLoader
import cv2

def demo_autoencoder():
    # --- 1. Prepare the Dataset and DataLoader ---
    dataset = ExtractedFramesDataset(extracted_dir="../data/plains_data/")
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    
    # --- 2. Initialize the Autoencoder Model ---
    autoencoder = SimpleAutoencoder(latent_dim=1024)
    
    # load checkpoint
    checkpoint_dir = "./checkpoints"
    max_epoch = max([int(f.split("_")[-1].split(".")[0]) for f in os.listdir(checkpoint_dir) if f.startswith("autoencoder_epoch_")], default=0)
    checkpoint_path = os.path.join(checkpoint_dir, f"autoencoder_epoch_{max_epoch}.pth")
    print(f"using checkpoint: {checkpoint_path}")
    if os.path.exists(checkpoint_path):
        autoencoder.load_state_dict(torch.load(checkpoint_path))
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}. exiting")
        return
    
    # --- 3. Run a Demo Forward Pass ---
    autoencoder.eval()  # Set the model to evaluation mode (disables dropout, batchnorm, etc.)
    with torch.no_grad():  # Disable gradient calculations for inference
        for batch_idx, frames in enumerate(dataloader):
            # Move the batch to the GPU if available
            # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            device = "cpu" # to allow visual comparison of original and reconstructed images without needing to move data back and forth
            frames = frames.to(device, non_blocking=True).float() / 255.0
            autoencoder = autoencoder.to(device)
            
            # Forward pass through the autoencoder
            reconstructed = autoencoder(frames)
            
            print(f"Batch {batch_idx}: Original shape: {frames.shape}, Reconstructed shape: {reconstructed.shape}")

            # save the first original and reconstructed image for visual comparison
            original_img = frames[0].cpu().permute(1, 2, 0).numpy() * 255.0
            reconstructed_img = reconstructed[0].cpu().permute(1, 2, 0).numpy() * 255.0
            cv2.imwrite("original.png", cv2.cvtColor(original_img.astype('uint8'), cv2.COLOR_RGB2BGR))
            cv2.imwrite("reconstructed.png", cv2.cvtColor(reconstructed_img.astype('uint8'), cv2.COLOR_RGB2BGR))
            print("Saved original.png and reconstructed.png for visual comparison.")
            
            # For demonstration, we'll just process one batch
            break

if __name__ == "__main__":
    demo_autoencoder()