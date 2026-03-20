import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from encoder_mlp.encoder_mlp import EncoderMLP
from dataset_utilities.frame_sequence_transform_dataset import FrameSequenceTransformDataset
from torch.utils.data import DataLoader
try:
    from models.utils import GeometryUtils
except ModuleNotFoundError:
    from utils import GeometryUtils


def demo_encoder_mlp():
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
    model = EncoderMLP(latent_channels=64)
    checkpoint_dir = "./checkpoints_mlp"
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    max_epoch = max(
        [int(f.split("_")[-1].split(".")[0])
         for f in os.listdir(checkpoint_dir)
         if f.startswith("encoder_mlp_epoch_")],
        default=0,
    )
    max_epoch = 60
    checkpoint_path = os.path.join(checkpoint_dir, f"encoder_mlp_epoch_{max_epoch}.pth")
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

    # --- 3. run a single sequence ---
    seq_num = 0  # Change this index to visualize a different sequence from the dataset
    with torch.no_grad():
        for batch_idx, (frames_seq, transforms_seq) in enumerate(loader):
            if batch_idx != seq_num:
                continue
            # frames_seq: [1, seq_len, 3, 256, 256]
            # transforms_seq: [1, seq_len, 4, 4]
            frames_seq = frames_seq.squeeze(0)  # [seq_len, 3, 256, 256]
            transforms_seq = transforms_seq.squeeze(0)  # [seq_len, 4, 4]
            seq_len = frames_seq.size(0)

            # collect ground truth absolute poses
            gt_abs = [transforms_seq[i].cpu().numpy() for i in range(seq_len)]

            # predict relative transforms between adjacent frames
            pred_rel = []
            for i in range(seq_len - 1):
                img1 = frames_seq[i].unsqueeze(0).to(device).float() / 255.0
                img2 = frames_seq[i + 1].unsqueeze(0).to(device).float() / 255.0
                out9 = model(img1, img2)  # [1,9]
                se3 = GeometryUtils.representation_to_se3(out9)  # [1,4,4]
                # print(f"Predicted relative transform between frame {i} and {i+1}:")
                # print(se3[0].cpu().numpy())
                pred_rel.append(se3[0].cpu().numpy())
            #     img1_np = img1[0].cpu().permute(1, 2, 0).numpy() * 255.0
            #     img2_np = img2[0].cpu().permute(1, 2, 0).numpy() * 255.0
            #     viz_imgs = cv2.hconcat([cv2.cvtColor(img1_np.astype('uint8'), cv2.COLOR_RGB2BGR), cv2.cvtColor(img2_np.astype('uint8'), cv2.COLOR_RGB2BGR)])
            #     cv2.imshow("Input Image Pair", viz_imgs)
            #     k = cv2.waitKey(500) # Wait for 500ms before moving to the next pair
            #     if k == 27: # If 'Esc' key is pressed, exit the loop early
            #         break
            # cv2.destroyAllWindows()

            # print the first relative transform pair for sanity
            if len(pred_rel) > 0:
                print("First predicted relative transform (4x4):")
                print(pred_rel[0])
                print("First ground-truth relative transform (4x4):")
                gt_rel0 = np.linalg.inv(gt_abs[0]) @ gt_abs[1] if seq_len > 1 else None
                if gt_rel0 is not None:
                    print(gt_rel0)

            # chain predicted transforms to form an absolute trajectory
            pred_abs = []
            current_pred = gt_abs[0].copy()  # start from the first GT pose
            pred_abs.append(current_pred)
            for r in pred_rel:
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
            # outpath = "encoder_mlp_demo.png"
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
            # outpath = "encoder_mlp_demo_yaw.png"
            # plt.savefig(outpath, dpi=300, bbox_inches="tight")
            # print(f"Saved plot to {outpath}")
            plt.show()

            # only demo one sequence
            break


if __name__ == "__main__":
    demo_encoder_mlp()
