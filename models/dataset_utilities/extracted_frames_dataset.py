import os
import glob
import torch
import cv2
from torch.utils.data import Dataset

class ExtractedFramesDataset(Dataset):
    def __init__(self, extracted_dir):
        # Grab all PNG files and sort them
        self.image_paths = sorted(glob.glob(os.path.join(extracted_dir, "**/color*.png"), recursive=True))
        print(f"Found {len(self.image_paths)} extracted frames.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. Read the image using OpenCV
        img_bgr = cv2.imread(self.image_paths[idx])
        
        # 2. Convert BGR (OpenCV default) to RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 3. Convert to PyTorch format [C, H, W] as raw uint8 bytes
        frame_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)
        
        return frame_tensor