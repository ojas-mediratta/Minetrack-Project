import torch
import numpy as np
from frame_transform_dataset import FrameTransformDataset

if __name__ == "__main__":
    dataset = FrameTransformDataset(extracted_dir="../../data/nether/")
    print(f"Dataset length: {len(dataset)}")

    # Test the first few samples
    for i in range(5000,5000+5):
        frame_1, frame_2, transform = dataset[i]
        print(f"Sample {i}:")
        print(f"  Frame 1 shape: {frame_1.shape}, dtype: {frame_1.dtype}")
        print(f"  Frame 2 shape: {frame_2.shape}, dtype: {frame_2.dtype}")
        print(f"  Transform shape: {transform.shape}, dtype: {transform.dtype}")
        print(f"  Transform:\n{transform}\n")