from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

from utils import GeometryUtils


def load_path_visualizer(repo_root: str | Path):
    repo_root = Path(repo_root)
    module_path = repo_root / "data_visualization" / "path-visualizer.py"
    spec = importlib.util.spec_from_file_location("path_visualizer", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load path visualizer from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_runs(source_root: str | Path, dataset_root: str | Path, run_names=None, overwrite=False):
    source_root = Path(source_root)
    dataset_root = Path(dataset_root)
    dataset_root.mkdir(parents=True, exist_ok=True)

    if run_names is None:
        run_dirs = sorted(path for path in source_root.iterdir() if path.is_dir() and path.name.startswith("run_"))
    else:
        run_dirs = [source_root / run_name for run_name in run_names]

    copied_paths = []
    for run_dir in run_dirs:
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        destination = dataset_root / run_dir.name
        if destination.exists():
            if not overwrite:
                copied_paths.append(destination)
                continue
            shutil.rmtree(destination)
        shutil.copytree(run_dir, destination)
        copied_paths.append(destination)

    return copied_paths


def summarize_processed_runs(dataset_root: str | Path):
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        return pd.DataFrame(columns=["run", "color_videos", "depth_videos", "raw_jsonl", "fixed_jsonl", "frame_pngs"])
    rows = []
    for run_dir in sorted(path for path in dataset_root.iterdir() if path.is_dir() and path.name.startswith("run_")):
        color_videos = sorted(run_dir.glob("color_*.mp4"))
        depth_videos = sorted(run_dir.glob("depth_*.mp4"))
        raw_jsonl = sorted(run_dir.glob("transforms_*.jsonl"))
        fixed_jsonl = sorted(run_dir.glob("tf_001_*.jsonl"))
        frame_pngs = sorted(run_dir.glob("color*_frame_*.png"))
        rows.append(
            {
                "run": run_dir.name,
                "color_videos": len(color_videos),
                "depth_videos": len(depth_videos),
                "raw_jsonl": len(raw_jsonl),
                "fixed_jsonl": len(fixed_jsonl),
                "frame_pngs": len(frame_pngs),
            }
        )
    return pd.DataFrame(rows)


def build_train_val_loaders(dataset, batch_size, val_fraction=0.2, num_workers=0, pin_memory=True, seed=42):
    total_size = len(dataset)
    val_size = max(1, int(total_size * val_fraction))
    train_size = total_size - val_size
    if train_size <= 0:
        raise ValueError("Dataset is too small to create both train and validation splits.")

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def plot_history(history, title, ylabel="Loss", columns=None):
    history_df = pd.DataFrame(history)
    if history_df.empty:
        raise ValueError("History is empty. Train a model first.")

    if columns is None:
        columns = [column for column in history_df.columns if column != "epoch"]

    plt.figure(figsize=(10, 5))
    for column in columns:
        if column not in history_df.columns:
            continue
        values = history_df[column]
        if values.dtype == object:
            continue
        plt.plot(history_df["epoch"], values, marker="o", label=column)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()
    return history_df


def show_dual_reconstruction(model, dataset, device=None, sample_index=0):
    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    frames, _ = dataset[sample_index]
    frames = frames.unsqueeze(0).to(device).float() / 255.0

    with torch.no_grad():
        img1 = frames[:, 0]
        img2 = frames[:, 1]
        rec_image, rec_diff, _ = model(img1, img2)

    original_1 = img1[0].cpu().permute(1, 2, 0).numpy()
    original_2 = img2[0].cpu().permute(1, 2, 0).numpy()
    reconstructed = rec_image[0].cpu().permute(1, 2, 0).numpy()
    reconstructed_diff = rec_diff[0].cpu().permute(1, 2, 0).numpy()
    true_diff = (img2 - img1)[0].cpu().permute(1, 2, 0).numpy()
    abs_error = np.abs(reconstructed - original_1)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes[0, 0].imshow(np.clip(original_1, 0.0, 1.0))
    axes[0, 0].set_title("Frame t")
    axes[0, 1].imshow(np.clip(original_2, 0.0, 1.0))
    axes[0, 1].set_title("Frame t+k")
    axes[0, 2].imshow(np.clip(reconstructed, 0.0, 1.0))
    axes[0, 2].set_title("Reconstructed t")

    diff_vmax = max(np.max(np.abs(true_diff)), 1e-8)
    axes[1, 0].imshow(np.clip((true_diff / (2 * diff_vmax)) + 0.5, 0.0, 1.0))
    axes[1, 0].set_title("True Diff")
    axes[1, 1].imshow(np.clip((reconstructed_diff / (2 * diff_vmax)) + 0.5, 0.0, 1.0))
    axes[1, 1].set_title("Reconstructed Diff")
    axes[1, 2].imshow(np.clip(abs_error / max(abs_error.max(), 1e-8), 0.0, 1.0))
    axes[1, 2].set_title("Abs Reconstruction Error")

    for axis in axes.ravel():
        axis.axis("off")
    plt.tight_layout()
    plt.show()


def _poses_to_dataframe(poses):
    coords = np.array([pose[:3, 3] for pose in poses])
    return pd.DataFrame(
        {
            "frame": np.arange(len(coords)),
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
        }
    )


def evaluate_encoder_mlp_sequence(model, frames_seq, transforms_seq, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    if frames_seq.dim() == 5:
        frames_seq = frames_seq.squeeze(0)
    if transforms_seq.dim() == 4:
        transforms_seq = transforms_seq.squeeze(0)

    gt_abs = [transforms_seq[i].cpu().numpy() for i in range(transforms_seq.size(0))]
    pred_rel = []

    with torch.no_grad():
        for frame_index in range(frames_seq.size(0) - 1):
            img1 = frames_seq[frame_index].unsqueeze(0).to(device).float() / 255.0
            img2 = frames_seq[frame_index + 1].unsqueeze(0).to(device).float() / 255.0
            pred_9d = model(img1, img2)
            pred_se3 = GeometryUtils.representation_to_se3(pred_9d)[0].cpu().numpy()
            pred_rel.append(pred_se3)

    pred_abs = [gt_abs[0].copy()]
    current_pose = gt_abs[0].copy()
    for relative_pose in pred_rel:
        current_pose = current_pose @ relative_pose
        pred_abs.append(current_pose)

    gt_abs_tensor = torch.tensor(np.array(gt_abs), dtype=torch.float32)
    pred_abs_tensor = torch.tensor(np.array(pred_abs), dtype=torch.float32)
    gt_yaw_deg = (GeometryUtils.se3_to_yaw(gt_abs_tensor).cpu().numpy() * 180.0) / np.pi
    pred_yaw_deg = (GeometryUtils.se3_to_yaw(pred_abs_tensor).cpu().numpy() * 180.0) / np.pi

    gt_coords = np.array([pose[:3, 3] for pose in gt_abs])
    pred_coords = np.array([pose[:3, 3] for pose in pred_abs])
    translation_error = np.linalg.norm(pred_coords - gt_coords, axis=1)

    return {
        "gt_abs": gt_abs,
        "pred_abs": pred_abs,
        "gt_coords": gt_coords,
        "pred_coords": pred_coords,
        "gt_yaw_deg": gt_yaw_deg,
        "pred_yaw_deg": pred_yaw_deg,
        "translation_error": translation_error,
        "gt_df": _poses_to_dataframe(gt_abs),
        "pred_df": _poses_to_dataframe(pred_abs),
    }


def evaluate_encoder_lstm_sequence(model, frames_seq, transforms_seq, device=None, chunk_frames=64):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    if frames_seq.dim() == 5:
        frames_seq = frames_seq.squeeze(0)
    if transforms_seq.dim() == 4:
        transforms_seq = transforms_seq.squeeze(0)

    gt_abs = [transforms_seq[i].cpu().numpy() for i in range(transforms_seq.size(0))]

    if chunk_frames < 2:
        raise ValueError("chunk_frames must be at least 2 for LSTM evaluation.")

    pred_chunks = []
    hidden_h = None
    hidden_c = None
    start = 0

    with torch.no_grad():
        while start < frames_seq.size(0) - 1:
            end = min(start + chunk_frames, frames_seq.size(0))
            frames_chunk = frames_seq[start:end].unsqueeze(0).to(device).float() / 255.0
            pred_9d, hidden_h, hidden_c = model(frames_chunk, hidden_h, hidden_c)
            pred_chunks.append(pred_9d.squeeze(0).cpu())

            if hidden_h is not None:
                hidden_h = hidden_h.detach()
            if hidden_c is not None:
                hidden_c = hidden_c.detach()

            if end == frames_seq.size(0):
                break
            start = end - 1

    pred_9d_full = torch.cat(pred_chunks, dim=0)
    pred_se3 = GeometryUtils.representation_to_se3(pred_9d_full).cpu().numpy()

    pred_abs = [gt_abs[0].copy()]
    current_pose = gt_abs[0].copy()
    for relative_pose in pred_se3:
        current_pose = current_pose @ relative_pose
        pred_abs.append(current_pose)

    gt_abs_tensor = torch.tensor(np.array(gt_abs), dtype=torch.float32)
    pred_abs_tensor = torch.tensor(np.array(pred_abs), dtype=torch.float32)
    gt_yaw_deg = (GeometryUtils.se3_to_yaw(gt_abs_tensor).cpu().numpy() * 180.0) / np.pi
    pred_yaw_deg = (GeometryUtils.se3_to_yaw(pred_abs_tensor).cpu().numpy() * 180.0) / np.pi

    gt_coords = np.array([pose[:3, 3] for pose in gt_abs])
    pred_coords = np.array([pose[:3, 3] for pose in pred_abs])
    translation_error = np.linalg.norm(pred_coords - gt_coords, axis=1)

    return {
        "gt_abs": gt_abs,
        "pred_abs": pred_abs,
        "gt_coords": gt_coords,
        "pred_coords": pred_coords,
        "gt_yaw_deg": gt_yaw_deg,
        "pred_yaw_deg": pred_yaw_deg,
        "translation_error": translation_error,
        "gt_df": _poses_to_dataframe(gt_abs),
        "pred_df": _poses_to_dataframe(pred_abs),
    }


def evaluate_sequence_model(model, frames_seq, transforms_seq, device=None):
    if hasattr(model, "lstm"):
        return evaluate_encoder_lstm_sequence(model, frames_seq, transforms_seq, device=device)
    return evaluate_encoder_mlp_sequence(model, frames_seq, transforms_seq, device=device)


def plot_odometry_diagnostics(result, title_prefix="EncoderMLP"):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(result["gt_coords"][:, 0], result["gt_coords"][:, 2], "-o", label="Ground Truth")
    axes[0].plot(result["pred_coords"][:, 0], result["pred_coords"][:, 2], "-x", label="Predicted")
    axes[0].set_title(f"{title_prefix}: Top-Down Trajectory")
    axes[0].set_xlabel("World X")
    axes[0].set_ylabel("World Z")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(result["gt_yaw_deg"], "-o", label="Ground Truth")
    axes[1].plot(result["pred_yaw_deg"], "-x", label="Predicted")
    axes[1].set_title(f"{title_prefix}: Yaw Over Time")
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Yaw (deg)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(result["translation_error"], "-o")
    axes[2].set_title(f"{title_prefix}: Translation Error")
    axes[2].set_xlabel("Frame Index")
    axes[2].set_ylabel("Euclidean Error")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
