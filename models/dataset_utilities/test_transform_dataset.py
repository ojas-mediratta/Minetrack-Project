import torch
import numpy as np
from frame_transform_dataset import FrameTransformDataset
from short_seq_transform_dataset import ShortSeqTransformDataset
from extracted_frames_dataset import ExtractedFramesDataset
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import cv2

dataset_to_test = "ShortSeqTransformDataset" # Change this to "FrameTransformDataset" to test the FrameTransformDataset instead

if __name__ == "__main__":
    match dataset_to_test:
        case "ExtractedFramesDataset":
            dataset = ExtractedFramesDataset(extracted_dir="../../data/plains_data/")
            loader = DataLoader(dataset, batch_size=1, shuffle=True)

            for batch_idx, frame in enumerate(loader):
                viz_img = frame[0].permute(1, 2, 0).numpy()  # Shape: [H, W, 3]
                viz_img = cv2.cvtColor(viz_img, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV
                cv2.imshow("Extracted Frame", viz_img)
                k = cv2.waitKey(0)  # Wait indefinitely until a key is pressed
                if k == 27:  # Press 'Esc' to exit early
                    break
            cv2.destroyAllWindows()
        case "FrameTransformDataset":
            dataset = FrameTransformDataset(extracted_dir="../../data/plains_data/", max_skip=10)
            loader = DataLoader(dataset, batch_size=1, shuffle=True)

            for imgs, gt_transform in loader:
                gt_transform = gt_transform[0]  # Shape: [1, 4, 4]
                img1, img2 = imgs[:, 0], imgs[:, 1]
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
                yaw = float(np.arctan2(gt_transform[0, 0, 2], gt_transform[0, 0, 0]) * 180 / np.pi)
                position = gt_transform[0, :3, 3].numpy()
                print(f"Ground truth relative transform: yaw={yaw:.2f} degrees, position={position}")
                k = cv2.waitKey(0)  # Wait for a key press to move to the next pair of frames
                if k == 27:  # Press 'Esc' to exit early
                    break
        case "ShortSeqTransformDataset":
            train_augmentations = v2.Compose([
                v2.ToImage(),                   # Convert to tensor-based image
                v2.ColorJitter(
                    brightness=0.3,             # Randomly change brightness by +/- 30%
                    contrast=0.3,               # Randomly change contrast by +/- 30%
                    saturation=0.2,             # Randomly change saturation by +/- 20%
                    hue=0.02                    # Slight hue shifts (good for different biomes)
                ),
                v2.GaussianBlur(
                    kernel_size=3,              # Small kernel to keep it "slight"
                    sigma=(0.1, 1.5)            # Range of blur intensity
                )
            ])
            dataset = ShortSeqTransformDataset(extracted_dir="../../data/plains_overfit/", max_skip=2, seq_length=5)
            loader = DataLoader(dataset, batch_size=1, shuffle=False)

            for frames_seq, transforms_seq in loader:
                print("Frames sequence shape:", frames_seq.shape)  # Should be [1, seq_len, 3, H, W]
                print("Transforms sequence shape:", transforms_seq.shape)  # Should be [1, seq_len-1, 4, 4]
                
                for frame_num in range(frames_seq.size(1)):
                    # frame = frames_seq[0, frame_num].permute(1, 2, 0).numpy()  # Shape: [H, W, 3]
                    frame = frames_seq[0, frame_num]  # Shape: [3, H, W]
                    frame = frame.float() / 255.0
                    frame = train_augmentations(frame)  # Apply augmentations to the whole sequence together to maintain consistency between frames
                    frame = frame.permute(1, 2, 0).numpy()  # Shape: [H, W, 3]
                    frame = (frame * 255.0).astype(np.uint8)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # Convert back to BGR for OpenCV
                    cv2.imshow(f"Frame {frame_num}", frame)
                    k = cv2.waitKey(0)  # Wait for a key press to move to the next frame
                    if k == 27:  # Press 'Esc' to exit early
                        break
                print("Ground truth relative transforms between consecutive frames:")
                for i in range(transforms_seq.size(1)):
                    gt_transform = transforms_seq[0, i].numpy()
                    yaw = np.arctan2(gt_transform[0, 2], gt_transform[0, 0]) * 180 / np.pi
                    position = gt_transform[:3, 3]
                    print(f"Between frame {i} and frame {i+1}: yaw={yaw:.2f} degrees, position={position}")
                cv2.destroyAllWindows()
                break