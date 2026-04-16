import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.utils import GeometryUtils
except ModuleNotFoundError:
    from utils import GeometryUtils


class SequentialLoss(nn.Module):
    def __init__(self):
        super(SequentialLoss, self).__init__()

    @staticmethod
    def _compose_prefix_poses(relative_poses):
        batch_size, seq_len, _, _ = relative_poses.shape
        absolute_poses = []
        current_pose = torch.eye(4, device=relative_poses.device, dtype=relative_poses.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
        for index in range(seq_len):
            current_pose = torch.bmm(current_pose, relative_poses[:, index])
            absolute_poses.append(current_pose)
        return torch.stack(absolute_poses, dim=1)

    @staticmethod
    def _windowed_rollout_translation_loss(pred_transforms_se3, gt_transforms_se3, rollout_horizons):
        seq_len = pred_transforms_se3.size(1)
        losses = []
        for horizon in rollout_horizons:
            if horizon <= 0 or horizon > seq_len:
                continue

            pred_window_poses = []
            gt_window_poses = []
            for start_idx in range(seq_len - horizon + 1):
                pred_window = pred_transforms_se3[:, start_idx]
                gt_window = gt_transforms_se3[:, start_idx]
                for offset in range(1, horizon):
                    pred_window = torch.bmm(pred_window, pred_transforms_se3[:, start_idx + offset])
                    gt_window = torch.bmm(gt_window, gt_transforms_se3[:, start_idx + offset])
                pred_window_poses.append(pred_window)
                gt_window_poses.append(gt_window)

            pred_window_poses = torch.stack(pred_window_poses, dim=1)
            gt_window_poses = torch.stack(gt_window_poses, dim=1)
            losses.append(
                F.smooth_l1_loss(pred_window_poses[:, :, :3, 3], gt_window_poses[:, :, :3, 3])
            )

        if not losses:
            return pred_transforms_se3.new_tensor(0.0)
        return torch.stack(losses).mean()

    def forward(
        self,
        pred_transforms_9d,
        gt_transforms_se3,
        rot_weight=1.0,
        trans_weight=1.0,
        mag_weight=1.0,
        rollout_weight=1.0,
        rollout_horizons=(4, 8, 16),
        return_components=False,
    ):
        batch_size, seq_len, _ = pred_transforms_9d.shape

        pred_transforms_se3 = GeometryUtils.representation_to_se3(pred_transforms_9d.reshape(-1, 9))
        pred_transforms_se3 = pred_transforms_se3.reshape(batch_size, seq_len, 4, 4)
        gt_transforms_se3 = gt_transforms_se3.to(pred_transforms_se3.device)

        step_rot_loss = GeometryUtils.geodesic_loss(
            pred_transforms_se3[:, :, :3, :3].reshape(-1, 3, 3),
            gt_transforms_se3[:, :, :3, :3].reshape(-1, 3, 3),
        ).mean()
        step_trans_loss = F.smooth_l1_loss(
            pred_transforms_se3[:, :, :3, 3].contiguous(),
            gt_transforms_se3[:, :, :3, 3].contiguous(),
        )

        pred_abs_poses = self._compose_prefix_poses(pred_transforms_se3)
        gt_abs_poses = self._compose_prefix_poses(gt_transforms_se3)

        rollout_trans_loss = self._windowed_rollout_translation_loss(
            pred_transforms_se3,
            gt_transforms_se3,
            rollout_horizons,
        )
        path_length_loss = F.smooth_l1_loss(
            torch.cumsum(torch.norm(pred_transforms_se3[:, :, :3, 3], dim=-1), dim=1),
            torch.cumsum(torch.norm(gt_transforms_se3[:, :, :3, 3], dim=-1), dim=1),
        )
        endpoint_loss = F.smooth_l1_loss(
            pred_abs_poses[:, -1, :3, 3].contiguous(),
            gt_abs_poses[:, -1, :3, 3].contiguous(),
        )
        total_loss = (
            rot_weight * step_rot_loss
            + trans_weight * step_trans_loss
            + mag_weight * path_length_loss
            + rollout_weight * (rollout_trans_loss + endpoint_loss)
        )

        if return_components:
            return {
                "total_loss": total_loss,
                "step_rot_loss": step_rot_loss,
                "step_trans_loss": step_trans_loss,
                "rollout_trans_loss": rollout_trans_loss,
                "path_length_loss": path_length_loss,
                "endpoint_loss": endpoint_loss,
            }
        return total_loss
