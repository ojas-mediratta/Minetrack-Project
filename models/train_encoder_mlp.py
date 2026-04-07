import torch
import torch.nn as nn
import torch.optim as optim
import os
import math
import csv
from encoder_mlp.encoder_mlp import EncoderMLP
from dataset_utilities.short_seq_transform_dataset import ShortSeqTransformDataset
from dataset_utilities.frame_transform_dataset import FrameTransformDataset
try:
    from models.utils import SequenceLengthScheduler, GeometryUtils
except ModuleNotFoundError:
    from utils import SequenceLengthScheduler, GeometryUtils
from sequential_loss import SequentialLoss
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.transforms import v2


def find_latest_checkpoint(checkpoint_dir, prefix):
    if not os.path.isdir(checkpoint_dir):
        return None

    max_epoch = -1
    latest_checkpoint = None
    for filename in os.listdir(checkpoint_dir):
        if not (filename.startswith(prefix) and filename.endswith(".pth")):
            continue
        try:
            epoch = int(filename.split("_")[-1].split(".")[0])
        except ValueError:
            continue
        if epoch > max_epoch:
            max_epoch = epoch
            latest_checkpoint = os.path.join(checkpoint_dir, filename)
    return latest_checkpoint


def load_dual_encoder_weights(model, checkpoint_path, map_location="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model_state = model.state_dict()
    transferable_prefixes = ("encoder.", "bottleneck_encode.")
    pretrained_state = {
        key: value for key, value in checkpoint.items()
        if key in model_state
        and value.shape == model_state[key].shape
        and any(key.startswith(prefix) for prefix in transferable_prefixes)
    }
    model_state.update(pretrained_state)
    model.load_state_dict(model_state)
    return sorted(pretrained_state.keys())


def write_history_csv(history, csv_path):
    if not history or not history.get("epoch"):
        return

    fieldnames = list(history.keys())
    rows = [
        {field: history[field][index] for field in fieldnames}
        for index in range(len(history["epoch"]))
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_encoder_mlp(model, train_dataloader, val_dataloader, scheduler: SequenceLengthScheduler, num_epochs=50, save_every=5, save_dir="checkpoints_mlp"):
    # 1. Setup Device (Automatically use your GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    # 2. Setup Loss and Optimizer
    criterion = SequentialLoss() # Custom loss that evaluates the cumulative trajectory error over a sequence of predicted transforms
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-7)

    # 3. Create a folder to hold your saved models
    os.makedirs(save_dir, exist_ok=True)

    # train_augmentations = v2.Compose([
    #     v2.ToImage(),                   # Convert to tensor-based image
    #     v2.ColorJitter(
    #         brightness=0.3,             # Randomly change brightness by +/- 30%
    #         contrast=0.3,               # Randomly change contrast by +/- 30%
    #         saturation=0.2,             # Randomly change saturation by +/- 20%
    #         hue=0.02                    # Slight hue shifts (good for different biomes)
    #     ),
    #     v2.GaussianBlur(
    #         kernel_size=3,              # Small kernel to keep it "slight"
    #         sigma=(0.1, 1.5)            # Range of blur intensity
    #     )
    # ])

    # Minimal metrics logging (one line per epoch)
    metrics_dir = "metrics"
    metrics_path = os.path.join(metrics_dir, "encoder_mlp_val_metrics.txt")
    os.makedirs(metrics_dir, exist_ok=True)
    if not os.path.exists(metrics_path):
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("epoch\tval_loss\trot_err_deg\ttrans_err\n")
    history_csv_path = os.path.join(save_dir, "training_history.csv")

    # 4. The Main Loop
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_rot_error_deg": [],
        "val_trans_error": [],
        "sequence_length": [],
        "learning_rate": [],
    }

    # Weighting of rotation vs translation loss, derived from dataset variance.
    rot_weight = 732
    trans_weight = 474
    mag_weight = 300

    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            running_loss = 0.0
            schedule_mode = scheduler.get_mode(epoch) if scheduler is not None else None

            for batch_idx, (frames, gt_transforms) in enumerate(train_dataloader):
                if scheduler is not None:
                    seq_length = scheduler.get_length(epoch)
                else:
                    seq_length = frames.size(1)

                frames_sliced = frames[:, :seq_length]
                gt_transforms_sliced = gt_transforms[:, :seq_length - 1]
                frames = frames_sliced.to(device, non_blocking=True).float() / 255.0
                gt_transforms = gt_transforms_sliced.to(device, non_blocking=True).float()

                optimizer.zero_grad()

                pred_transforms = []
                for i in range(frames.size(1) - 1): # frames shape: [Batch, Seq_len, 3, H, W]
                    imgs = frames[:, i:i+2] # Get the pair of frames for this step, shape: [Batch, 2, 3, H, W]
                    # imgs = train_augmentations(imgs) # apply augmentations to the pair of frames together to maintain consistency
                    img1 = imgs[:, 0]   # [Batch, 3, H, W]
                    img2 = imgs[:, 1] # [Batch, 3, H, W]
                    out9 = model(img1, img2) # [Batch, 9]
                    pred_transforms.append(out9)
                pred_transforms = torch.stack(pred_transforms, dim=1)

                loss = criterion(pred_transforms, gt_transforms, rot_weight=rot_weight, trans_weight=trans_weight, mag_weight=mag_weight)

                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                if batch_idx % 50 == 0:
                    print(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx}/{len(train_dataloader)}], Loss: {loss.item():.6f}")

            avg_loss = running_loss / len(train_dataloader)
            print(f"Epoch [{epoch}/{num_epochs}] - Loss: {avg_loss:.4f}")

            if epoch % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f"encoder_mlp_epoch_{epoch}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Saved checkpoint: {checkpoint_path}")

            model.eval()
            val_loss = 0.0
            val_rot_error_deg = 0.0
            val_trans_error = 0.0
            val_seq_length = None
            if scheduler is not None:
                val_seq_length = scheduler.max_seq_length if schedule_mode == "random" else schedule_mode

            with torch.no_grad():
                for frames, gt_transforms in val_dataloader:
                    if val_seq_length is not None:
                        frames = frames[:, :val_seq_length]
                        gt_transforms = gt_transforms[:, :val_seq_length - 1]

                    frames = frames.to(device, non_blocking=True).float() / 255.0
                    gt_transforms = gt_transforms.to(device, non_blocking=True).float()

                    pred_transforms = []
                    for i in range(frames.size(1) - 1):
                        img1 = frames[:, i]
                        img2 = frames[:, i + 1]
                        out9 = model(img1, img2)
                        pred_transforms.append(out9)
                    pred_transforms = torch.stack(pred_transforms, dim=1) # [Batch, Seq_len-1, 9]
                    loss = criterion(pred_transforms, gt_transforms, rot_weight, trans_weight, mag_weight)
                    val_loss += loss.item()

                    pred_se3 = GeometryUtils.representation_to_se3(pred_transforms.view(-1, 9))
                    gt_se3 = gt_transforms.view(-1, 4, 4)

                    rot_err_rad = GeometryUtils.geodesic_loss(
                        pred_se3[:, :3, :3],
                        gt_se3[:, :3, :3],
                    )
                    trans_err = torch.norm(
                        pred_se3[:, :3, 3] - gt_se3[:, :3, 3],
                        dim=1,
                    )

                    mean_rot_deg = (rot_err_rad.mean().item() * 180.0) / math.pi
                    mean_trans = trans_err.mean().item()
                    val_rot_error_deg += mean_rot_deg
                    val_trans_error += mean_trans

            avg_val_loss = val_loss / len(val_dataloader)
            avg_rot_error_deg = val_rot_error_deg / len(val_dataloader)
            avg_trans_error = val_trans_error / len(val_dataloader)
            print(
                f"Validation Loss: {avg_val_loss:.4f}, "
                f"RotErr (deg): {avg_rot_error_deg:.2f}, "
                f"TransErr: {avg_trans_error:.4f}"
            )
            lr_scheduler.step(avg_val_loss)
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(
                    f"{epoch}\t{avg_val_loss:.6f}\t{avg_rot_error_deg:.4f}\t{avg_trans_error:.6f}\n"
                )

            history["epoch"].append(epoch)
            history["train_loss"].append(avg_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_rot_error_deg"].append(avg_rot_error_deg)
            history["val_trans_error"].append(avg_trans_error)
            history["sequence_length"].append(
                scheduler.max_seq_length if schedule_mode == "random" else schedule_mode
            )
            history["learning_rate"].append(optimizer.param_groups[0]["lr"])
            write_history_csv(history, history_csv_path)
    except KeyboardInterrupt:
        print("Training interrupted. Returning partial history collected so far.")

    return history


if __name__ == "__main__":
    MAX_SEQ_LENGTH = 4
    dataset = ShortSeqTransformDataset(extracted_dir="../data/plains_data/", max_skip=3, seq_length=MAX_SEQ_LENGTH)
    # dataset = FrameTransformDataset(extracted_dir="../data/plains_data/", max_skip=8)
    total_size = len(dataset)
    train_size = int(0.95 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model = EncoderMLP(latent_channels=64)

    # retrieve encoder parameters from autoencoder checkpoint
    autoencoder_checkpoint = torch.load("checkpoints_dual/autoencoder_dual_epoch_15.pth", map_location="cpu")
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in autoencoder_checkpoint.items() if k in model_dict and ("encoder" in k or "bottleneck" in k)}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    # try getting encoder MLP checkpoint
    # encoder_mlp_checkpoint_path = torch.load("checkpoints_mlp/encoder_mlp_epoch_80.pth", map_location="cpu")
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
        1: 2,
        25: 3,
        40: 4,
    }

    scheduler = SequenceLengthScheduler(schedule_config, MAX_SEQ_LENGTH)

    train_encoder_mlp(model, train_dataloader, val_dataloader, scheduler=scheduler, num_epochs=30, save_every=5)
