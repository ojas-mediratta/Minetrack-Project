import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2


from dataset_utilities.frame_sequence_transform_dataset import FrameSequenceTransformDataset
from torch.utils.data import DataLoader
try:
    from models.utils import GeometryUtils
    from models.encoder_transformer.encoder_transformer import EncoderTransformer
except ModuleNotFoundError:
    from utils import GeometryUtils
    from encoder_transformer.encoder_transformer import EncoderTransformer


def demo_encoder_transformer():
    """Load a single run from the training data, run the trained EncoderMLP on
    every consecutive pair of frames, compose the resulting relative poses, and
    compare the predicted trajectory to the ground truth.

    The model produces a 9-dim vector that is converted back into an SE(3)
    matrix using :class:`GeometryUtils`.  Predicted relative transforms are
    chained together starting from the first ground-truth pose so that the two
    paths are aligned for easy visualization.
    """

    # --- 1. prepare the dataset ---
    dataset = FrameSequenceTransformDataset(extracted_dir="../data/plains_overfit/")
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # --- 2. create and load the model ---
    model = EncoderTransformer(latent_channels=32, num_layers=3, nhead=4, max_seq_len=16)
    checkpoint_dir = "./checkpoints_transformer"
    checkpoint_dir = "./checkpoints_transformer"
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    # max_epoch = max(
    #     [int(f.split("_")[-1].split(".")[0])
    #      for f in os.listdir(checkpoint_dir)
    #      if f.startswith("encoder_transformer_epoch_")],
    #     default=0,
    # )
    # max_epoch = 60
    max_epoch = 40
    checkpoint_path = os.path.join(checkpoint_dir, f"encoder_transformer_epoch_{max_epoch}.pth")
    print(f"Using checkpoint: {checkpoint_path}")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"Loaded weights from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}, exiting.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 
    # --- 3. run sequence in chunks of 4 ---
    seq_num = 3
    window_size = 16
    step_size = window_size - 1 # Move by 3 to cover all pairs without gaps

    with torch.no_grad():
        for batch_idx, (frames_seq, transforms_seq) in enumerate(loader):
            if batch_idx != seq_num:
                continue
            
            frames_seq = frames_seq.squeeze(0)  # [total_len, 3, 256, 256]
            transforms_seq = transforms_seq.squeeze(0)  # [total_len, 4, 4]
            total_len = frames_seq.size(0)

            gt_abs = [transforms_seq[i].cpu().numpy() for i in range(total_len)]
            all_pred_rel = []

            # Process the trajectory in windows of 4
            for start_idx in range(0, total_len - window_size + 1, step_size):
                # Extract the window: [4, 3, 256, 256]
                window_frames = frames_seq[start_idx : start_idx + window_size]
                
                # Normalize and move to device
                window_input = window_frames.unsqueeze(0).to(device).float() / 255.0
                
                # Forward pass: returns [1, 3, 9]
                rel_out = model(window_input)
                
                # Convert 9D to SE(3): [3, 4, 4]
                se3_window = GeometryUtils.representation_to_se3(rel_out.squeeze(0))
                
                for i in range(se3_window.size(0)):
                    all_pred_rel.append(se3_window[i].cpu().numpy())

            # Chain predicted transforms starting from first GT pose
            pred_abs = []
            current_pred = gt_abs[0].copy()
            pred_abs.append(current_pred)
            for r in all_pred_rel:
                current_pred = current_pred @ r
                pred_abs.append(current_pred)

            # extract (x,z) coordinates for plotting
            gt_coords = np.array([p[:3, 3] for p in gt_abs])
            pred_coords = np.array([p[:3, 3] for p in pred_abs])

            # extract yaw angles for plotting
            gt_abs = torch.tensor(np.array(gt_abs), dtype=torch.float32)
            gt_yaws = np.array(GeometryUtils.se3_to_yaw(gt_abs) * 180 / np.pi)  # convert to degrees for easier interpretation
            pred_abs = torch.tensor(np.array(pred_abs), dtype=torch.float32)
            pred_yaws = np.array(GeometryUtils.se3_to_yaw(pred_abs) * 180 / np.pi)  # convert to degrees for easier interpretation




            # --- 4. visualize ---
            plt.subplot(1, 2, 1)
            # plt.figure(figsize=(8, 8))
            plt.plot(gt_coords[:, 0], gt_coords[:, 2], "-o", label="ground truth")
            plt.plot(pred_coords[:, 0], pred_coords[:, 2], "-x", label="predicted")
            plt.title("Top-down trajectory (X-Z)   batch=0")
            plt.xlabel("World X")
            plt.ylabel("World Z")
            plt.axis("equal")
            plt.legend()
            plt.grid(alpha=0.3)
            # outpath = "encoder_transformer_1.0_epoch5_demo.png"
            # plt.savefig(outpath, dpi=300, bbox_inches="tight")
            # print(f"Saved plot to {outpath}")

            # for now just visualize yaw
            plt.subplot(1, 2, 2)
            # plt.figure(figsize=(10, 4))
            plt.plot(gt_yaws, "-o", label="ground truth")
            plt.plot(pred_yaws, "-x", label="predicted")
            plt.title("Yaw angle over time   batch=0")
            plt.xlabel("Frame Index")
            plt.ylabel("Yaw (degrees)")
            plt.legend()
            plt.grid(alpha=0.3)
            # outpath = "encoder_transformer_1.0_epoch5_demo_yaw.png"
            # plt.savefig(outpath, dpi=300, bbox_inches="tight")
            # print(f"Saved plot to {outpath}")
            plt.show()

            # only demo one sequence
            break


if __name__ == "__main__":
    demo_encoder_transformer()
