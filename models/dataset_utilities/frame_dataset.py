import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from decord import VideoReader, cpu

class MinecraftFrameDataset(Dataset):
    def __init__(self, runs_directory):
        self.video_paths = glob.glob(os.path.join(runs_directory, "**/color*.mp4"), recursive=True)
        self.frame_counts = []
        
        print(f"Scanning {len(self.video_paths)} videos for frame counts...")
        
        # 1. Count frames and immediately close the readers
        for path in self.video_paths:
            vr = VideoReader(path, ctx=cpu(0))
            self.frame_counts.append(len(vr))
            del vr # Explicitly close the C++ handle in the main process
            
        self.cumulative_counts = np.cumsum(self.frame_counts)
        self.total_frames = self.cumulative_counts[-1] if len(self.cumulative_counts) > 0 else 0
        
        # 2. Setup an empty dictionary for the workers to use
        self.worker_readers = {}
        
        print(f"Scan complete. Total frames: {self.total_frames}")

    def __len__(self):
        return self.total_frames

    def __getitem__(self, idx):
        # Figure out WHICH video this global index belongs to
        video_idx = np.searchsorted(self.cumulative_counts, idx, side='right')
        
        # Figure out the LOCAL frame index
        if video_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_counts[video_idx - 1]

        # --- THE FIX: LAZY INITIALIZATION ---
        # If this specific worker hasn't opened this video yet, open it now.
        if video_idx not in self.worker_readers:
            self.worker_readers[video_idx] = VideoReader(self.video_paths[video_idx], ctx=cpu(0))

        # Read the frame
        frame_np = self.worker_readers[video_idx][local_idx].asnumpy()
        
        # Convert to PyTorch format [C, H, W] and normalize
        # frame_tensor = torch.from_numpy(frame_np).permute(2, 0, 1).float() / 255.0
        frame_tensor = torch.from_numpy(frame_np).permute(2, 0, 1)

        return frame_tensor

# --- How to use it in your training loop ---
if __name__ == "__main__":
    # Point this to your main output folder containing all the "run_X" folders
    dataset = MinecraftFrameDataset(runs_directory="../../data/nether/")
    
    # Shuffle=True gives you the random sampling you need for an Autoencoder
    # num_workers > 0 allows Python to fetch frames in the background while the GPU trains
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    # Test the loader
    for batch in dataloader:
        print(f"Batch shape: {batch.shape}") # Expected: [32, 3, 256, 256]
        print(f"Min val: {batch.min():.4f}, Max val: {batch.max():.4f}")
        break