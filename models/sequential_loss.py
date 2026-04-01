import torch
import torch.nn as nn
try:
    from models.utils import GeometryUtils
except ModuleNotFoundError:
    from utils import GeometryUtils

class SequentialLoss(nn.Module):
    """
    Custom loss function that computes the total trajectory error over a sequence of predicted relative transforms.
    This is designed to be used in the demo_encoder_mlp.py script where we want to evaluate the cumulative error
    of the predicted trajectory compared to the ground truth trajectory.

    The loss is computed by:
    1. Converting each predicted relative transform (in 9D representation) back to SE(3) using GeometryUtils.
    2. Composing the predicted relative transforms sequentially to get the predicted absolute poses.
    3. Comparing the predicted absolute poses to the ground truth absolute poses using a combination of geodesic rotation loss and L2 translation loss.

    This loss can be used as an evaluation metric to quantify how well the model's predictions align with the ground truth trajectory over an entire sequence.
    """

    def __init__(self):
        super(SequentialLoss, self).__init__()

    def forward(self, pred_transforms_9d, gt_transforms_se3, rot_weight=1.0, trans_weight=1.0, mag_weight=1.0):
        """
        pred_transforms_9d: Tensor of shape (Batch, Seq_len-1, 9) - predicted relative transforms in 9D representation
        gt_transforms_se3: Tensor of shape (Batch, Seq_len-1, 4, 4) - ground truth relative transforms in SE(3) representation

        Returns:
            total_loss: Scalar tensor representing the average loss over the batch and sequence
        """
        # print(f"Predicted transforms shape: {pred_transforms_9d.shape}, GT transforms shape: {gt_transforms_se3.shape}")
        batch_size, seq_len_minus_one, _ = pred_transforms_9d.shape
        seq_len = seq_len_minus_one + 1

        # Step 1: Convert predicted relative transforms from 9D to SE(3)
        pred_transforms_se3 = GeometryUtils.representation_to_se3(pred_transforms_9d.view(-1, 9)) # (Batch*(Seq_len-1), 4, 4)
        pred_transforms_se3 = pred_transforms_se3.view(batch_size, seq_len_minus_one, 4, 4) # (Batch, Seq_len-1, 4, 4)
        gt_transforms_se3 = gt_transforms_se3.to(pred_transforms_se3.device) # Ensure GT is on the same device
        # print(f"Converted predicted transforms to SE(3) shape: {pred_transforms_se3.shape}")

        # Step 2: Compose predicted relative transforms to get predicted absolute poses
        pred_abs_poses = [pred_transforms_se3[:, 0]] # Start with first relative transform
        gt_abs_poses = [gt_transforms_se3[:, 0]] # First GT pose is the starting point
        for i in range(seq_len_minus_one - 1):
            # print("unsqueezed tensor shape:", pred_abs_poses[-1].shape) # (Batch, 1, 4, 4)
            # print("predicted relative transform shape:", pred_transforms_se3[:, i].shape) # (Batch, 4, 4)
            pred_rel = pred_transforms_se3[:, i+1] # (Batch, 4, 4)
            new_abs = torch.bmm(pred_abs_poses[-1], pred_rel).squeeze(1) # Compose with last absolute pose
            pred_abs_poses.append(new_abs)
            # now aggregate ground truth absolute poses for the same time step
            gt_abs_poses.append(torch.bmm(gt_abs_poses[-1], gt_transforms_se3[:, i+1]).squeeze(1))
        pred_abs_poses = torch.stack(pred_abs_poses, dim=1) # (Batch, Seq_len, 4, 4)
        gt_abs_poses = torch.stack(gt_abs_poses, dim=1) # (Batch, Seq_len, 4, 4)

        # Step 3: Compute the loss
        total_loss = 0.0
        # print(f"Predicted absolute poses shape: {pred_abs_poses.shape}, GT absolute poses shape: {gt_transforms_se3.shape}")
        for b in range(batch_size):
            for t in range(seq_len - 1):
                pred_pose = pred_abs_poses[b, t]
                gt_pose = gt_abs_poses[b, t]
                # print(f"Batch {b}, Time {t}:")
                # print(f"Predicted pose:\n{pred_pose}")
                # print(f"Ground truth pose:\n{gt_pose}")
                rot_loss = GeometryUtils.geodesic_loss(pred_pose[:3, :3].unsqueeze(0), gt_pose[:3, :3].unsqueeze(0))
                trans_loss = torch.norm(pred_pose[:3, 3] - gt_pose[:3, 3])
                norm_pred = torch.norm(pred_pose[:3, 3])
                norm_gt = torch.norm(gt_pose[:3, 3])
                norm_pred_rot = torch.norm(pred_pose[:3, :3] - torch.eye(3, device=pred_pose.device))
                norm_gt_rot = torch.norm(gt_pose[:3, :3] - torch.eye(3, device=gt_pose.device))
                mag_loss = torch.abs(norm_pred - norm_gt) + torch.abs(norm_pred_rot - norm_gt_rot)
                total_loss += rot_loss * rot_weight + trans_loss * trans_weight + mag_loss * mag_weight

        total_loss /= (batch_size * seq_len)
        return total_loss