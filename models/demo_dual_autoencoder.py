import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from autoencoder_dual.autoencoder_dual import AutoencoderDual
from dataset_utilities.frame_transform_dataset import FrameTransformDataset
from torch.utils.data import DataLoader
import cv2

def demo_dual_autoencoder():
    # --- 1. Prepare the Dataset and DataLoader ---
    dataset = FrameTransformDataset(extracted_dir="../data/nether/", max_skip=20)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    # --- 2. Initialize the Dual Autoencoder Model ---
    model = AutoencoderDual(latent_channels=64)
    # load checkpoint
    checkpoint_dir = "./checkpoints_dual"
    max_epoch = max([int(f.split("_")[-1].split(".")[0]) for f in os.listdir(checkpoint_dir) if f.startswith("autoencoder_dual_epoch_")], default=0)
    checkpoint_path = os.path.join(checkpoint_dir, f"autoencoder_dual_epoch_{max_epoch}.pth")
    print(f"using checkpoint: {checkpoint_path}")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}. exiting")
        return
    
    # --- 3. Run a Demo Forward Pass ---
    model.eval()  # Set the model to evaluation mode (disables dropout, batchnorm, etc.)
    with torch.no_grad():  # Disable gradient calculations for inference
        for batch_idx, (frames, _) in enumerate(dataloader):
            # Move the batch to the GPU if available
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            frames = frames.to(device, non_blocking=True).float() / 255.0
            model = model.to(device)
            
            # convert frames from shape [Batch, 2, 3, H, W] to [Batch, 6, H, W] by concatenating the two images in the channel dimension
            img1 = frames[:, 0] # [Batch, 3, H, W]
            img2 = frames[:, 1] # [Batch, 3, H, W]

            # Forward pass through the dual autoencoder
            rec_image, rec_diff, _ = model(img1, img2)

            print(f"Batch {batch_idx}: Original shape: {frames.shape}, Reconstructed Image shape: {rec_image.shape}, Reconstructed Diff shape: {rec_diff.shape}")

            # show both originals and reconstructions for visual comparison
            original_img1 = img1[0].cpu().permute(1, 2, 0).numpy() * 255.0
            original_img2 = img2[0].cpu().permute(1, 2, 0).numpy() * 255.0
            reconstructed_img = rec_image[0].cpu().permute(1, 2, 0).numpy() * 255.0
            reconstructed_diff = rec_diff[0].cpu().permute(1, 2, 0).numpy() * 127.0 + 127.0 # shift diff to be in range [0, 255] for visualization
            viz_inputimgs = cv2.hconcat([cv2.cvtColor(original_img1.astype('uint8'), cv2.COLOR_RGB2BGR), cv2.cvtColor(original_img2.astype('uint8'), cv2.COLOR_RGB2BGR)])
            viz_reconimgs = cv2.hconcat([cv2.cvtColor(reconstructed_img.astype('uint8'), cv2.COLOR_RGB2BGR), cv2.cvtColor(reconstructed_diff.astype('uint8'), cv2.COLOR_RGB2BGR)])
            cv2.imshow("Originals (Left: img1, Right: img2)", viz_inputimgs)
            cv2.imshow("Reconstructions (Left: rec_img1, Right: rec_diff)", viz_reconimgs)
            k = cv2.waitKey(0) # Wait for a key press to move to the next batch
            if k == 27: # If 'Esc' key is pressed, exit the loop
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo_dual_autoencoder()