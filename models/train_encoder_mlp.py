import torch
import torch.nn as nn
import torch.optim as optim
import os
from encoder_mlp.encoder_mlp import EncoderMLP
from dataset_utilities.short_seq_transform_dataset import ShortSeqTransformDataset
from dataset_utilities.frame_transform_dataset import FrameTransformDataset
try:
    from models.utils import SequenceLengthScheduler
except ModuleNotFoundError:
    from utils import SequenceLengthScheduler
from sequential_loss import SequentialLoss
from torch.utils.data import DataLoader, random_split

def train_encoder_mlp(model, train_dataloader, val_dataloader, scheduler: SequenceLengthScheduler, num_epochs=50, save_every=5, save_dir="checkpoints_mlp"):
    # 1. Setup Device (Automatically use your GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    # 2. Setup Loss and Optimizer
    criterion = SequentialLoss() # Custom loss that evaluates the cumulative trajectory error over a sequence of predicted transforms
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 3. Create a folder to hold your saved models
    os.makedirs(save_dir, exist_ok=True)

    # 4. The Main Loop
    model.train() # Tell PyTorch we are in training mode
    # for param in model.encoder.parameters():
    #     param.requires_grad = False # Freeze encoder parameters

    for epoch in range(1, num_epochs + 1):
        running_loss = 0.0
        
        for batch_idx, (frames, gt_transforms) in enumerate(train_dataloader):
            # get scheduled sequence length for this epoch
            seq_length = scheduler.get_length(epoch)
            # print(f"Epoch {epoch}, Batch {batch_idx}: Using sequence length {seq_length}")
            # DYNAMICALLY SLICE THE TENSORS
            # We slice the sequence dimension (dim=1) down to current_seq_len
            frames_sliced = frames[:, :seq_length]
            # Ground truth transforms are always 1 less than the number of frames
            gt_transforms_sliced = gt_transforms[:, :seq_length - 1]
            # Move your data to the GPU
            frames = frames_sliced.to(device, non_blocking=True).float() / 255.0 # Normalize pixel values to [0, 1]
            gt_transforms = gt_transforms_sliced.to(device, non_blocking=True).float()

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass through each consecutive pair of frames in the sequence
            pred_transforms = []
            for i in range(frames.size(1) - 1): # frames shape: [Batch, Seq_len, 3, H, W]
                img1 = frames[:, i]   # [Batch, 3, H, W]
                img2 = frames[:, i + 1] # [Batch, 3, H, W]
                out9 = model(img1, img2) # [Batch, 9]
                pred_transforms.append(out9)
            pred_transforms = torch.stack(pred_transforms, dim=1) # [Batch, Seq_len-1, 9]

            # Compute loss between predicted and ground truth transforms
            loss = criterion(pred_transforms, gt_transforms)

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
            for frames, gt_transforms in val_dataloader:
                frames = frames.to(device, non_blocking=True).float() / 255.0
                gt_transforms = gt_transforms.to(device, non_blocking=True).float()
                pred_transforms = []
                for i in range(frames.size(1) - 1):
                    img1 = frames[:, i]
                    img2 = frames[:, i + 1]
                    out9 = model(img1, img2)
                    pred_transforms.append(out9)
                pred_transforms = torch.stack(pred_transforms, dim=1)
                loss = criterion(pred_transforms, gt_transforms)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_dataloader)
        print(f"Validation Loss: {avg_val_loss:.4f}")


if __name__ == "__main__":    # Initialize the dataset and dataloaders
    MAX_SEQ_LENGTH = 4
    dataset = ShortSeqTransformDataset(extracted_dir="../data/rotation_only_data/", max_skip=40, seq_length=MAX_SEQ_LENGTH)
    # dataset = FrameTransformDataset(extracted_dir="../data/dataloader_test_data/", max_skip=1)
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # Initialize the model
    model = EncoderMLP(latent_dim=1024)

    # retrieve encoder parameters from autoencoder checkpoint
    autoencoder_checkpoint = torch.load("checkpoints/autoencoder_epoch_20.pth", map_location="cpu")
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in autoencoder_checkpoint.items() if k in model_dict and "encoder" in k}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    # try getting encoder MLP checkpoint
    # encoder_mlp_checkpoint_path = torch.load("checkpoints_mlp/encoder_mlp_epoch_100.pth", map_location="cpu")
    # model.load_state_dict(encoder_mlp_checkpoint_path)
    # print("Initialized model and loaded weights from checkpoint if available.")
    # schedule_config = {
    #     1: 2,  # Start with sequence length of 2 for the first epoch
    #     11: 3,  # Start with sequence length of 3 for the first epoch
    #     21: 4, # Increase to sequence length of 4 at epoch 11
    #     31: 'random' # After epoch 20, randomly sample sequence lengths between 3 and MAX_SEQ_LENGTH for each batch
    # }
    # toy schedule config for testing
    # schedule_config = {
    #     1: 3,  # Start with sequence length of 3 for the first epoch
    #     6: 4, # Increase to sequence length of 4 at epoch 6
    #     11: 5,
    #     16: 6,
    #     21: 'random'
    # }
    schedule_config = {
        1: 4,
    }

    scheduler = SequenceLengthScheduler(schedule_config, MAX_SEQ_LENGTH)


    # Train the model
    train_encoder_mlp(model, train_dataloader, val_dataloader, scheduler, num_epochs=50, save_every=5)