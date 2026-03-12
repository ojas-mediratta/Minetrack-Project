import torch
import torch.nn as nn
import torch.optim as optim
import os
from encoder_mlp.encoder_mlp import EncoderMLP
from dataset_utilities.frame_transform_dataset import FrameTransformDataset
from geometry_utils import GeometryUtils
from torch.utils.data import DataLoader, random_split

def train_encoder_mlp(model, train_dataloader, val_dataloader, num_epochs=50, save_every=5, save_dir="checkpoints_mlp"):
    # 1. Setup Device (Automatically use your GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    # 2. Setup Loss and Optimizer
    criterion = GeometryUtils.total_se3_loss # Custom loss that combines geodesic rotation loss and L2 translation loss
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 3. Create a folder to hold your saved models
    os.makedirs(save_dir, exist_ok=True)

    # 4. The Main Loop
    model.train() # Tell PyTorch we are in training mode
    # for param in model.encoder.parameters():
    #     param.requires_grad = False # Freeze encoder parameters

    for epoch in range(1, num_epochs + 1):
        running_loss = 0.0
        
        for batch_idx, (img1, img2, gt_transform) in enumerate(train_dataloader):
            # Move your data to the GPU
            img1 = img1.to(device, non_blocking=True).float() / 255.0
            img2 = img2.to(device, non_blocking=True).float() / 255.0
            gt_transform = gt_transform.to(device, non_blocking=True).float()
            gt_transform = GeometryUtils.se3_to_6d_plus_trans(gt_transform) # Convert GT SE3 to 9D representation for loss calculation

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass through the model to get predicted relative transform
            pred_transform = model(img1, img2)

            # Compute loss between predicted and ground truth transforms
            loss = criterion(pred_transform, gt_transform)

            # Backward pass and optimization step
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Print a status update every 50 batches
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx}/{len(train_dataloader)}], Loss: {loss.item():.6f}")

        avg_loss = running_loss / len(train_dataloader)
        print(f"Epoch [{epoch}/{num_epochs}] - Loss: {avg_loss:.4f}")

        # Save the model checkpoint every 'save_every' epochs
        if epoch % save_every == 0:
            checkpoint_path = os.path.join(save_dir, f"encoder_mlp_epoch_{epoch}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

        model.eval() # Switch to evaluation mode after training
        val_loss = 0.0
        with torch.no_grad(): # Disable gradient calculations for validation
            for img1, img2, gt_transform in val_dataloader:
                img1 = img1.to(device, non_blocking=True).float() / 255.0
                img2 = img2.to(device, non_blocking=True).float() / 255.0
                gt_transform = gt_transform.to(device, non_blocking=True).float()
                gt_transform = GeometryUtils.se3_to_6d_plus_trans(gt_transform) # Convert GT SE3 to 9D representation for loss calculation
                pred_transform = model(img1, img2)
                loss = criterion(pred_transform, gt_transform)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_dataloader)
        print(f"Validation Loss: {avg_val_loss:.4f}")


if __name__ == "__main__":    # Initialize the dataset and dataloaders
    dataset = FrameTransformDataset(extracted_dir="../data/nether/", max_skip=50)
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    # Initialize the model
    model = EncoderMLP(latent_dim=1024)

    # retrieve encoder parameters from autoencoder checkpoint
    autoencoder_checkpoint = torch.load("checkpoints/autoencoder_epoch_20.pth", map_location="cpu")
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in autoencoder_checkpoint.items() if k in model_dict and "encoder" in k}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    # Train the model
    train_encoder_mlp(model, train_dataloader, val_dataloader, num_epochs=50, save_every=5)