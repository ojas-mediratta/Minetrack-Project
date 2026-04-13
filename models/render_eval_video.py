from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

matplotlib.use("Agg")

from dataset_utilities.frame_sequence_transform_dataset import FrameSequenceTransformDataset
from encoder_mlp.encoder_mlp import EncoderMLP
from train_encoder_mlp import find_latest_checkpoint
from utils import GeometryUtils


def read_rgb_tensor(img_path: str, device: torch.device) -> torch.Tensor:
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError(f"Failed to read image: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return tensor.to(device)


def load_model(checkpoint_path: str, latent_channels: int = 64) -> tuple[EncoderMLP, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EncoderMLP(latent_channels=latent_channels)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model = model.to(device)
    model.eval()
    return model, device


def compute_predicted_trajectory(model: EncoderMLP, device: torch.device, frame_paths, gt_abs):
    pred_abs = [gt_abs[0].copy()]
    current_pose = gt_abs[0].copy()

    with torch.no_grad():
        for frame_index in range(len(frame_paths) - 1):
            img1 = read_rgb_tensor(frame_paths[frame_index], device)
            img2 = read_rgb_tensor(frame_paths[frame_index + 1], device)
            pred_9d = model(img1, img2)
            pred_rel = GeometryUtils.representation_to_se3(pred_9d)[0].cpu().numpy()
            current_pose = current_pose @ pred_rel
            pred_abs.append(current_pose.copy())

    return pred_abs


def compute_plot_limits(gt_coords, pred_coords, padding_ratio: float = 0.08):
    all_coords = np.concatenate([gt_coords[:, [0, 2]], pred_coords[:, [0, 2]]], axis=0)
    min_x, min_z = np.min(all_coords, axis=0)
    max_x, max_z = np.max(all_coords, axis=0)
    span_x = max(max_x - min_x, 1e-6)
    span_z = max(max_z - min_z, 1e-6)
    pad_x = span_x * padding_ratio
    pad_z = span_z * padding_ratio
    return (min_x - pad_x, max_x + pad_x), (min_z - pad_z, max_z + pad_z)


def render_matplotlib_panel(
    gt_coords,
    pred_coords,
    frame_index: int,
    translation_error: float,
    title: str,
    width: int,
    height: int,
    x_limits,
    z_limits,
):
    dpi = 100
    fig_width = width / dpi
    fig_height = height / dpi

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_xlim(*x_limits)
    ax.set_ylim(*z_limits)

    ax.plot(
        gt_coords[: frame_index + 1, 0],
        gt_coords[: frame_index + 1, 2],
        "-o",
        linewidth=2.0,
        markersize=3.0,
        label="Ground Truth",
    )
    ax.plot(
        pred_coords[: frame_index + 1, 0],
        pred_coords[: frame_index + 1, 2],
        "-x",
        linewidth=2.0,
        markersize=3.0,
        label="Predicted",
    )

    ax.scatter(gt_coords[0, 0], gt_coords[0, 2], s=80, marker="o", label="Start")
    ax.scatter(gt_coords[-1, 0], gt_coords[-1, 2], s=100, marker="X", label="End")
    ax.scatter(gt_coords[frame_index, 0], gt_coords[frame_index, 2], s=70, marker="o", color=ax.lines[0].get_color(), alpha=0.95)
    ax.scatter(pred_coords[frame_index, 0], pred_coords[frame_index, 2], s=70, marker="x", color=ax.lines[1].get_color(), alpha=0.95)

    ax.set_title(title)
    ax.set_xlabel("World X")
    ax.set_ylabel("World Z")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend()

    ax.text(
        0.02,
        0.03,
        f"Translation Error: {translation_error:.3f}",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 6},
    )

    fig.tight_layout()
    canvas.draw()
    buffer = np.asarray(canvas.buffer_rgba())
    panel_rgb = cv2.cvtColor(buffer, cv2.COLOR_RGBA2RGB)
    plt.close(fig)
    return cv2.cvtColor(panel_rgb, cv2.COLOR_RGB2BGR)


def render_side_by_side_video(
    frame_paths,
    gt_coords,
    pred_coords,
    output_path: str,
    title: str,
    fps: int = 60,
    left_width: int = 640,
    right_width: int = 960,
    canvas_height: int = 720,
    mirror_gameplay: bool = False,
):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (left_width + right_width, canvas_height))
    if not video_writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    total_frames = len(frame_paths)
    translation_error = np.linalg.norm(pred_coords - gt_coords, axis=1)
    x_limits, z_limits = compute_plot_limits(gt_coords, pred_coords)

    try:
        for frame_index, img_path in enumerate(frame_paths):
            frame_bgr = cv2.imread(img_path)
            if frame_bgr is None:
                raise ValueError(f"Failed to read image while rendering video: {img_path}")

            left_panel = cv2.resize(frame_bgr, (left_width, canvas_height), interpolation=cv2.INTER_AREA)
            if mirror_gameplay:
                left_panel = cv2.flip(left_panel, 1)
            right_panel = render_matplotlib_panel(
                gt_coords=gt_coords,
                pred_coords=pred_coords,
                frame_index=frame_index,
                translation_error=translation_error[frame_index],
                title=title,
                width=right_width,
                height=canvas_height,
                x_limits=x_limits,
                z_limits=z_limits,
            )

            cv2.putText(left_panel, f"Frame {frame_index + 1}/{total_frames}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            combined = np.concatenate([left_panel, right_panel], axis=1)
            video_writer.write(combined)

            if (frame_index + 1) % 300 == 0 or frame_index == total_frames - 1:
                print(f"Rendered {frame_index + 1}/{total_frames} frames...")
    finally:
        video_writer.release()


def main():
    repo_root = Path(__file__).resolve().parents[1]

    # Update these defaults to match your local repo layout.
    # --dataset-dir should point to a processed evaluation dataset directory
    # that contains run_* folders with tf_001_*.jsonl files and extracted PNG frames.
    # Example: repo_root / "data" / "plains_eval"
    #
    # --checkpoint-dir should point to the MLP experiment folder containing
    # encoder_mlp_epoch_*.pth checkpoints. If --checkpoint-path is not provided,
    # the script will automatically load the latest checkpoint from this directory.
    # Example: repo_root / "models" / "checkpoints_mlp" / "plains_mlp_march_4"
    #
    # --checkpoint-path can be used to force one exact checkpoint file instead.
    # This is useful when comparing specific epochs across runs.

    parser = argparse.ArgumentParser(description="Render a side-by-side evaluation video for an MLP trajectory rollout.")
    parser.add_argument("--dataset-dir", default=str(repo_root / "data" / "plains_eval"))
    parser.add_argument("--sequence-index", type=int, default=0)
    parser.add_argument("--checkpoint-dir", default=str(repo_root / "models" / "checkpoints_mlp" / "plains_mlp_march_4"))
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--output-path", default=str(repo_root / "models" / "artifacts" / "plains_eval_mlp_side_by_side.mp4"))
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--left-width", type=int, default=640)
    parser.add_argument("--right-width", type=int, default=900)
    parser.add_argument("--canvas-height", type=int, default=640)
    parser.add_argument("--mirror-gameplay", action="store_true", help="Horizontally mirror only the gameplay panel in the rendered video.")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(args.checkpoint_dir, "encoder_mlp_epoch_")
    if checkpoint_path is None:
        raise FileNotFoundError(f"No MLP checkpoint found in {args.checkpoint_dir}")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = FrameSequenceTransformDataset(extracted_dir=args.dataset_dir)
    if args.sequence_index >= len(dataset.samples):
        raise IndexError(f"sequence_index {args.sequence_index} is out of range for dataset with {len(dataset.samples)} runs")

    frame_sequence = dataset.samples[args.sequence_index]
    frame_paths = [img_path for img_path, _ in frame_sequence]
    gt_abs = [transform for _, transform in frame_sequence]

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Rendering sequence {args.sequence_index} from {args.dataset_dir}")
    print(f"Output path: {output_path}")

    model, device = load_model(checkpoint_path)
    pred_abs = compute_predicted_trajectory(model, device, frame_paths, gt_abs)

    gt_coords = np.array([pose[:3, 3] for pose in gt_abs], dtype=np.float32)
    pred_coords = np.array([pose[:3, 3] for pose in pred_abs], dtype=np.float32)
    sequence_title = f"{Path(args.dataset_dir).name} | seq {args.sequence_index}: Top-Down Trajectory"

    render_side_by_side_video(
        frame_paths=frame_paths,
        gt_coords=gt_coords,
        pred_coords=pred_coords,
        output_path=str(output_path),
        title=sequence_title,
        fps=args.fps,
        left_width=args.left_width,
        right_width=args.right_width,
        canvas_height=args.canvas_height,
        mirror_gameplay=args.mirror_gameplay,
    )

    print("Done.")


if __name__ == "__main__":
    main()
