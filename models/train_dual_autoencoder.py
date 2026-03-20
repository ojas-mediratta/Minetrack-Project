import torch
import torch.nn as nn
import torch.optim as optim
import os
from autoencoder_dual.autoencoder_dual import AutoencoderDual
from dataset_utilities.frame_transform_dataset import FrameTransformDataset
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import v2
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

class L1_Loss(nn.Module):
    def __init__(self):
        super(L1_Loss, self).__init__()
        self.l1_loss = nn.L1Loss()

    def forward(self, predicted, target):
        return self.l1_loss(predicted, target)

def train_dual_autoencoder(model, train_dataloader, val_dataloader, num_epochs=50, save_every=5, save_dir="checkpoints_dual"):
    # 1. Setup Device (Automatically use your GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    # 2. Setup Loss and Optimizer
    criterion_img = SSIM_L1_Loss(alpha=0.85) # Custom loss that combines SSIM and L1 for better perceptual quality
    criterion_diff = L1_Loss() # L1 loss for the difference image
    diff_weight = 10. # You can adjust this weight to balance the importance of the two tasks
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    train_augmentations = v2.Compose([
        v2.ToImage(),                   # Convert to tensor-based image
        v2.ColorJitter(
            brightness=0.3,             # Randomly change brightness by +/- 30%
            contrast=0.3,               # Randomly change contrast by +/- 30%
            saturation=0.2,             # Randomly change saturation by +/- 20%
            hue=0.02                    # Slight hue shifts (good for different biomes)
        ),
        v2.GaussianBlur(
            kernel_size=3,              # Small kernel to keep it "slight"
            sigma=(0.1, 1.5)            # Range of blur intensity
        )
    ])

    # 3. Create a folder to hold your saved models
    os.makedirs(save_dir, exist_ok=True)

    # 4. The Main Loop
    history = {
        "epoch": [],
        "train_loss": [],
        "train_image_loss": [],
        "train_diff_loss": [],
        "val_image_loss": [],
        "val_diff_loss": [],
    }
    
    for epoch in range(1, num_epochs + 1):
        model.train() # Tell PyTorch we are in training mode
        running_loss = 0.0
        running_loss_img = 0.0
        running_loss_diff = 0.0
        
        for batch_idx, (frames, _) in enumerate(train_dataloader):
            # Move your 256x256 image batch to the GPU
            frames = frames.to(device, non_blocking=True).float() / 255.0
            frames = train_augmentations(frames) # apply augmentations to the whole sequence together to maintain consistency between frames

            # convert frames from shape [Batch, 2, 3, H, W] to [Batch, 6, H, W] by concatenating the two images in the channel dimension
            img1 = frames[:, 0] # [Batch, 3, H, W]
            img2 = frames[:, 1] # [Batch, 3, H, W]

            # forward pass
            optimizer.zero_grad()
            rec_image, rec_diff, _ = model(img1, img2)

            loss_img = criterion_img(rec_image, img1)
            loss_diff = criterion_diff(rec_diff, img2 - img1)
            loss = loss_img + (diff_weight * loss_diff)
            # backward pass and optimization step
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_loss_img += loss_img.item()
            running_loss_diff += loss_diff.item()

            # Print a status update every 50 batches
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx}/{len(train_dataloader)}], Image loss: {loss_img.item():.6f}, Diff loss: {loss_diff.item():.6f}, Combined Loss: {loss.item():.6f}")

        model.eval() # Switch to evaluation mode for validation
        val_loss_img = 0.0
        val_loss_diff = 0.0
        with torch.no_grad(): # Disable gradient calculations for validation
            for val_frames, _ in val_dataloader:
                val_frames = val_frames.to(device, non_blocking=True).float() / 255.0
                img1 = val_frames[:, 0]
                img2 = val_frames[:, 1]
                rec_image, rec_diff, _ = model(img1, img2)
                val_loss_img += criterion_img(rec_image, img1).item()
                val_loss_diff += criterion_diff(rec_diff, img2 - img1).item()
        avg_val_loss_img = val_loss_img / len(val_dataloader)
        avg_val_loss_diff = val_loss_diff / len(val_dataloader)
        avg_train_loss = running_loss / len(train_dataloader)
        avg_train_loss_img = running_loss_img / len(train_dataloader)
        avg_train_loss_diff = running_loss_diff / len(train_dataloader)
        print(f"==> Epoch {epoch} Validation Image Loss: {avg_val_loss_img:.6f}, Validation Diff Loss: {avg_val_loss_diff:.6f}")
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_image_loss"].append(avg_train_loss_img)
        history["train_diff_loss"].append(avg_train_loss_diff)
        history["val_image_loss"].append(avg_val_loss_img)
        history["val_diff_loss"].append(avg_val_loss_diff)
        # Save the model checkpoint every 'save_every' epochs
        if epoch % save_every == 0:
            checkpoint_path = os.path.join(save_dir, f"autoencoder_dual_epoch_{epoch}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved model checkpoint at: {checkpoint_path}")

    return history

if __name__ == "__main__":
    # Initialize your dataset and dataloader here
    dataset = FrameTransformDataset(extracted_dir="../data/plains_data/", max_skip=5)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
    val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)

    # Initialize your model here
    model = AutoencoderDual(latent_channels=64)

    # Train the model
    train_dual_autoencoder(model, train_dataloader, val_dataloader, num_epochs=50, save_every=5, save_dir="checkpoints_dual")
