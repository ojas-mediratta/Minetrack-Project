import torch
import numpy as np
from frame_transform_dataset import FrameTransformDataset
from torch.utils.data import DataLoader
import cv2

if __name__ == "__main__":
    dataset = FrameTransformDataset(extracted_dir="../../data/dataloader_test_data/", max_skip=2)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    for img1, img2, gt_transform in loader:
        print("Image 1 shape:", img1.shape)  # Should be [1, 3, H, W]
        print("Image 2 shape:", img2.shape)  # Should be [1, 3, H, W]
        print("Ground truth transform shape:", gt_transform.shape)  # Should be [1, 4, 4]

        # Convert the first image back to numpy for visualization
        img1_np = img1[0].permute(1, 2, 0).numpy()  # Shape: [H, W, 3]
        img1_np = cv2.cvtColor(img1_np, cv2.COLOR_RGB2BGR)  # Convert back to BGR for OpenCV

        # convert second image back to numpy for visualization
        img2_np = img2[0].permute(1, 2, 0).numpy()  # Shape: [H, W, 3]
        img2_np = cv2.cvtColor(img2_np, cv2.COLOR_RGB2BGR)  # Convert back to BGR for OpenCV

        # Display the images side by side with the ground truth transform printed in the console. The images should be the first two frames of a sequence, and the ground truth transform should represent the relative pose between them.
        combined_img = np.hstack((img1_np, img2_np))
        cv2.imshow("Frame 1 (Left) and Frame 2 (Right)", combined_img)
        # print("Ground truth transform:\n", gt_transform[0].numpy())
        # get yaw
        yaw = np.arctan2(gt_transform[0, 0, 2], gt_transform[0, 0, 0]) * 180 / np.pi
        position = gt_transform[0, :3, 3].numpy()
        print(f"Ground truth relative transform: yaw={yaw:.2f} degrees, position={position}")
        k = cv2.waitKey(0)  # Wait for a key press to move to the next pair of frames
        if k == 27:  # Press 'Esc' to exit early
            break