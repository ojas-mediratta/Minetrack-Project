from __future__ import annotations

import math

import numpy as np
import torch

try:
    from models.utils import GeometryUtils
except ModuleNotFoundError:
    from utils import GeometryUtils


def compose_relative_poses(relative_poses, start_pose=None):
    relative_poses_np = np.asarray(relative_poses, dtype=np.float32)
    if relative_poses_np.ndim != 3 or relative_poses_np.shape[1:] != (4, 4):
        raise ValueError("relative_poses must have shape [num_steps, 4, 4].")

    if start_pose is None:
        current_pose = np.eye(4, dtype=np.float32)
    else:
        current_pose = np.asarray(start_pose, dtype=np.float32).copy()

    absolute_poses = [current_pose.copy()]
    for relative_pose in relative_poses_np:
        current_pose = current_pose @ relative_pose
        absolute_poses.append(current_pose.copy())
    return absolute_poses


def poses_to_coords(poses):
    poses_np = np.asarray(poses, dtype=np.float32)
    return poses_np[:, :3, 3]


def poses_to_yaw_deg(poses):
    pose_tensor = torch.tensor(np.asarray(poses, dtype=np.float32))
    yaw_deg = GeometryUtils.se3_to_yaw(pose_tensor).cpu().numpy()
    return (yaw_deg * 180.0) / math.pi


def cumulative_path_length(coords):
    coords_np = np.asarray(coords, dtype=np.float32)
    if len(coords_np) == 0:
        return np.array([], dtype=np.float32)
    if len(coords_np) == 1:
        return np.zeros(1, dtype=np.float32)

    step_lengths = np.linalg.norm(np.diff(coords_np, axis=0), axis=1)
    return np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(step_lengths, dtype=np.float32)])


def evaluate_odometry_sequence(gt_abs, pred_abs):
    gt_abs_np = np.asarray(gt_abs, dtype=np.float32)
    pred_abs_np = np.asarray(pred_abs, dtype=np.float32)

    if gt_abs_np.shape != pred_abs_np.shape:
        raise ValueError("gt_abs and pred_abs must have the same shape.")
    if gt_abs_np.ndim != 3 or gt_abs_np.shape[1:] != (4, 4):
        raise ValueError("Pose sequences must have shape [num_frames, 4, 4].")

    gt_coords = poses_to_coords(gt_abs_np)
    pred_coords = poses_to_coords(pred_abs_np)
    translation_error = np.linalg.norm(pred_coords - gt_coords, axis=1)

    gt_cumulative_distance = cumulative_path_length(gt_coords)
    pred_cumulative_distance = cumulative_path_length(pred_coords)
    gt_path_length = float(gt_cumulative_distance[-1]) if len(gt_cumulative_distance) else 0.0
    pred_path_length = float(pred_cumulative_distance[-1]) if len(pred_cumulative_distance) else 0.0
    path_length_ratio = pred_path_length / max(gt_path_length, 1e-8)
    endpoint_error = float(translation_error[-1]) if len(translation_error) else 0.0
    max_translation_error = float(np.max(translation_error)) if len(translation_error) else 0.0
    mean_translation_error = float(np.mean(translation_error)) if len(translation_error) else 0.0
    drift_per_1000_frames = endpoint_error * (1000.0 / max(len(translation_error), 1))

    gt_yaw_deg = poses_to_yaw_deg(gt_abs_np)
    pred_yaw_deg = poses_to_yaw_deg(pred_abs_np)

    gt_pose_tensor = torch.tensor(gt_abs_np[:, :3, :3], dtype=torch.float32)
    pred_pose_tensor = torch.tensor(pred_abs_np[:, :3, :3], dtype=torch.float32)
    rotation_error_deg = (
        GeometryUtils.geodesic_loss(pred_pose_tensor, gt_pose_tensor).cpu().numpy() * 180.0 / math.pi
    )

    return {
        "gt_abs": gt_abs_np,
        "pred_abs": pred_abs_np,
        "gt_coords": gt_coords,
        "pred_coords": pred_coords,
        "gt_yaw_deg": gt_yaw_deg,
        "pred_yaw_deg": pred_yaw_deg,
        "rotation_error_deg": rotation_error_deg,
        "translation_error": translation_error,
        "gt_cumulative_distance": gt_cumulative_distance,
        "pred_cumulative_distance": pred_cumulative_distance,
        "gt_path_length": gt_path_length,
        "pred_path_length": pred_path_length,
        "path_length_ratio": path_length_ratio,
        "endpoint_error": endpoint_error,
        "max_translation_error": max_translation_error,
        "mean_translation_error": mean_translation_error,
        "mean_rotation_error_deg": float(np.mean(rotation_error_deg)) if len(rotation_error_deg) else 0.0,
        "drift_per_1000_frames": drift_per_1000_frames,
    }
