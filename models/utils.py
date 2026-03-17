import torch
import torch.nn.functional as F
import random

class GeometryUtils:
    @staticmethod
    def se3_to_6d_plus_trans(matrix: torch.Tensor):
        """
        Converts a batch of 4x4 SE(3) matrices to 6D rotation + 3D translation.
        Input: (Batch, 4, 4)
        Output: (Batch, 9) -> [rot_6d (6), trans (3)]
        """
        batch_size = matrix.size(0)
        # Extract rotation (top-left 3x3)
        rotation_matrix = matrix[:, :3, :3]
        # Extract translation (top-right 3x1)
        translation = matrix[:, :3, 3]
        
        # 6D rotation is just the first two columns of the rotation matrix
        # (Batch, 3, 2) -> flatten to (Batch, 6)
        rot_6d = rotation_matrix[:, :, :2].reshape(batch_size, 6)
        
        return torch.cat([rot_6d, translation], dim=-1)

    @staticmethod
    def representation_to_se3(regressed_vec: torch.Tensor):
        """
        Converts the network's 9D output back to a batch of 4x4 SE(3) matrices.
        Uses Gram-Schmidt to ensure the rotation matrix is orthogonal (SO3).
        Input: (Batch, 9)
        Output: (Batch, 4, 4)
        """
        batch_size = regressed_vec.size(0)
        rot_6d = regressed_vec[:, :6].view(-1, 3, 2)
        trans = regressed_vec[:, 6:]

        # Gram-Schmidt Orthogonalization
        x_raw = rot_6d[:, :, 0] # (Batch, 3)
        y_raw = rot_6d[:, :, 1] # (Batch, 3)

        x = F.normalize(x_raw, dim=-1)
        z = torch.cross(x, y_raw, dim=-1)
        z = F.normalize(z, dim=-1)
        y = torch.cross(z, x, dim=-1)

        # Stack into (Batch, 3, 3)
        rot_matrix = torch.stack([x, y, z], dim=-1)

        # Assemble SE3 (Batch, 4, 4)
        se3 = torch.eye(4, device=regressed_vec.device).repeat(batch_size, 1, 1)
        se3[:, :3, :3] = rot_matrix
        se3[:, :3, 3] = trans
        
        return se3
    
    @staticmethod
    def se3_to_yaw(se3_matrix: torch.Tensor):
        """
        Extracts the yaw angle (rotation around Y-axis) from a batch of SE(3) matrices.
        Input: (Batch, 4, 4)
        Output: (Batch,) yaw angles in radians
        """
        R = se3_matrix[:, :3, :3]
        # Assuming the rotation order is XYZ, we can extract yaw as follows:
        yaw = torch.atan2(R[:, 0, 2], R[:, 0, 0]) # atan2(r13, r11)
        return yaw
    
    @staticmethod
    def geodesic_loss(R_pred, R_gt, eps=1e-7):
        """
        Computes the geodesic distance between two batches of rotation matrices.
        Input: (Batch, 3, 3)
        Output: (Batch,) scalar loss per item
        """
        # Compute relative rotation: R_pred * R_gt^T
        R_rel = torch.bmm(R_pred, R_gt.transpose(1, 2))
        
        # Trace of a batch of 3x3 matrices
        # (Sum of diagonal elements for each matrix in batch)
        trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
        
        # Formula: acos((tr(R) - 1) / 2)
        # Clamping is mandatory to avoid NaNs at 1 or -1
        argument = (trace - 1) / 2
        argument = torch.clamp(argument, -1 + eps, 1 - eps)
        
        return torch.acos(argument)

    @staticmethod
    def total_se3_loss(pred_9d, gt_9d, rot_weight=1.0, trans_weight=1.0):
        """
        Combines Geodesic Rotation Loss and L2 Translation Loss.
        """
        # 1. Convert 9D to SE3 components
        # (Assuming you use the conversion utility from before)
        pred_se3 = GeometryUtils.representation_to_se3(pred_9d)
        gt_se3 = GeometryUtils.representation_to_se3(gt_9d)
        
        # 2. Extract Parts
        R_pred, t_pred = pred_se3[:, :3, :3], pred_se3[:, :3, 3]
        R_gt, t_gt = gt_se3[:, :3, :3], gt_se3[:, :3, 3]
        
        # 3. Calculate Individual Losses
        loss_rot = GeometryUtils.geodesic_loss(R_pred, R_gt).mean()
        loss_trans = F.mse_loss(t_pred, t_gt)
        
        # 4. Weighted Sum
        return (rot_weight * loss_rot) + (trans_weight * loss_trans)
    
    @staticmethod
    def total_se3_loss_gtse3(pred_9d, gt_se3, rot_weight=1.0, trans_weight=1.0):
        """
        Variant of total_se3_loss that accepts ground truth in SE(3) format directly.
        """
        pred_se3 = GeometryUtils.representation_to_se3(pred_9d)
        
        R_pred, t_pred = pred_se3[:, :3, :3], pred_se3[:, :3, 3]
        R_gt, t_gt = gt_se3[:, :3, :3], gt_se3[:, :3, 3]
        
        loss_rot = GeometryUtils.geodesic_loss(R_pred, R_gt).mean()
        loss_trans = F.mse_loss(t_pred, t_gt)
        
        return (rot_weight * loss_rot) + (trans_weight * loss_trans)


class SequenceLengthScheduler:
    def __init__(self, schedule_config, max_seq_length):
        """
        schedule_config: dict mapping epoch to sequence_length.
                         e.g., {1: 3, 11: 4, 21: 'random'}
        max_seq_length: The maximum length your dataset outputs.
        """
        # Sort the schedule by epoch just to be safe
        self.schedule = sorted(schedule_config.items(), key=lambda x: x[0])
        self.max_seq_length = max_seq_length

    def get_length(self, epoch):
        # Find the active configuration for the current epoch
        current_mode = self.get_mode(epoch)

        # If we are in the randomization phase, pick a length for this specific batch
        if current_mode == 'random':
            return random.randint(2, self.max_seq_length)
        else:
            return current_mode

    def get_mode(self, epoch):
        # Find the active configuration for the current epoch
        current_mode = self.schedule[0][1]
        for milestone_epoch, mode in self.schedule:
            if epoch >= milestone_epoch:
                current_mode = mode
            else:
                break
        return current_mode


if __name__ == "__main__":
    # test the utilities with dummy data
    batch_size = 4
    dummy_9d = torch.rand(batch_size, 9) * 2 - 1  # Random values in range [-1, 1]
    se3_initial = GeometryUtils.representation_to_se3(dummy_9d)
    recon_9d = GeometryUtils.se3_to_6d_plus_trans(se3_initial)
    se3_final = GeometryUtils.representation_to_se3(recon_9d)
    print("Initial 9D:", dummy_9d)
    print("Reconstructed 9D:", recon_9d)
    print("Initial SE3:", se3_initial)
    print("Reconstructed SE3:", se3_final)
