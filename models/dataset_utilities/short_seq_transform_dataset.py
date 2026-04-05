import os
import glob
import json
import re
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset
from torchvision.transforms import v2
try:
    from dataset_utilities.frame_transform_dataset import FrameTransformDataset
except ModuleNotFoundError:
    from frame_transform_dataset import FrameTransformDataset

class ShortSeqTransformDataset(Dataset):
    # train_augmentations = v2.Compose([
    #     v2.ToImage(),                   # Convert to tensor-based image
    #     v2.ToDtype(torch.float32, scale=True), # Normalize to [0, 1]
    #     v2.ColorJitter(
    #         brightness=0.3,             # Randomly change brightness by +/- 30%
    #         contrast=0.3,               # Randomly change contrast by +/- 30%
    #         saturation=0.2,             # Randomly change saturation by +/- 20%
    #         hue=0.02                    # Slight hue shifts (good for different biomes)
    #     ),
    #     v2.GaussianBlur(
    #         kernel_size=3,              # Small kernel to keep it "slight"
    #         sigma=(0.1, 1.5)            # Range of blur intensity
    #     ),
    #     # Optional: Adds a tiny bit of salt-and-pepper style noise
    #     v2.RandomGrayscale(p=0.05),
    #     v2.ToDtype(torch.uint8, scale=True)             # Convert back to uint8 for consistency with model input
    # ])
    def __init__(self, extracted_dir, max_skip=20, seq_length=5):
        self.runs = []
        self.max_skip = max_skip
        self.seq_length = seq_length

        self.jsonl_paths = sorted(glob.glob(os.path.join(extracted_dir, "**/tf_001_*.jsonl"), recursive=True))
        # check every transforms JSONL file to see if a corresponding tf_001 file exists
        # if none does, error out since it means the data is not properly preprocessed by fix_transforms.py
        for jsonl_path in glob.glob(os.path.join(extracted_dir, "**/*.jsonl"), recursive=True):
            if os.path.basename(jsonl_path).startswith("tf_001_"):
                continue
            corresponding_tf_001_path = os.path.join(os.path.dirname(jsonl_path), "tf_001_" + os.path.basename(jsonl_path).replace("transforms_", ""))
            if not os.path.exists(corresponding_tf_001_path):
                raise ValueError(f"Expected to find corresponding tf_001 JSONL file for {jsonl_path}, but it does not exist. Please ensure all data is preprocessed by fix_transforms.py.")
        print(f"Found {len(self.jsonl_paths)} JSONL files.")

        for jsonl_path in self.jsonl_paths:
            run_dir = os.path.dirname(jsonl_path)
            image_paths = sorted(glob.glob(os.path.join(run_dir, "color*.png")))

            if len(image_paths) < 2:
                continue

            transforms_by_frame = self._load_transforms_by_frame(jsonl_path)
            if not transforms_by_frame:
                continue

            run_samples = self._build_run_samples(image_paths, transforms_by_frame)
            if run_samples:
                self.runs.append(run_samples)
        print(f"built dataset with {self.__len__()} samples of frame sequences with length {self.seq_length} and max_skip {self.max_skip}")

    def __len__(self):
        return sum(len(run) for run in self.runs) - (self.seq_length - 1) * len(self.runs) # we subtract seq_length-1 from each run since we can't use the last seq_length-1 frames of each run due to lack of future transforms for those frames
    
    def __getitem__(self, idx):
        # print(f"Getting item at index {idx} from ShortSeqTransformDataset with seq_length={self.seq_length} and max_skip={self.max_skip}")
        if idx < self.__len__():
            cumulative = 0
            for run in self.runs:
                if idx < cumulative + len(run) - self.seq_length + 1:
                    frames = []
                    gt_transforms = []
                    current_idx = idx - cumulative
                    for i in range(self.seq_length):
                        # print(f"  Sequence frame {i}: using frame at index {current_idx} from run with {len(run)} frames")
                        img_path, transform = run[current_idx]
                        frame = self._read_rgb_tensor(img_path)
                        frames.append(frame)
                        gt_transforms.append(transform)
                        current_idx = current_idx + min(np.random.randint(1, self.max_skip + 1), (len(run) - 1) - current_idx - (self.seq_length - 2 - i)) # randomly skip some frames to add variability, but ensure we don't go out of bounds
                    # compute relative transforms between consecutive frames in the sequence
                    relative_transforms = []
                    for i in range(self.seq_length - 1):
                        relative_transform = np.linalg.inv(gt_transforms[i]) @ gt_transforms[i + 1]
                        relative_transforms.append(relative_transform)
                    frames = torch.stack(frames) # [seq_length, 3, H, W]
                    # frames = self.train_augmentations(frames) # apply augmentations to the whole sequence together to maintain consistency between frames
                    relative_transforms = torch.tensor(np.stack(relative_transforms), dtype=torch.float32) # [seq_length-1, 4, 4]
                    return frames, relative_transforms
                cumulative += len(run) - self.seq_length + 1
        raise IndexError("Index out of range")

    def _read_rgb_tensor(self, img_path):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img_rgb).permute(2, 0, 1)

    def _build_run_samples(self, image_paths, transforms_by_frame):
        run_samples = []
        skipped_invalid_images = 0

        for i in range(len(image_paths) - 1):
            img_path = image_paths[i]
            if not FrameTransformDataset._is_valid_image_file(img_path):
                skipped_invalid_images += 1
                continue

            frame_id = FrameTransformDataset._extract_frame_id(img_path)
            if frame_id is None:
                continue

            tf = transforms_by_frame.get(frame_id)
            if tf is None:
                # Allow missing transform for frame 1 since it can be degenerate from capture, but all other frames should have transforms
                if frame_id == 1:
                    print("skipping missing transform for frame 1 since it can be degenerate from capture")
                    continue
                else:
                    raise ValueError(f"Expected to find a transform for frame {image_paths[i]} in JSONL, but it is missing. Please ensure all data is preprocessed by fix_transforms.py.")

            # generate transform matrix for each transform and then compute the relative transform between them

            transform = FrameTransformDataset._create_transform(tf["x"], tf["y"], tf["z"], tf["yaw"], tf["pitch"])

            run_samples.append((img_path, transform))

        if skipped_invalid_images > 0:
            print(f"Skipped {skipped_invalid_images} invalid image files while building ShortSeqTransformDataset samples.")

        return run_samples

    def _load_transforms_by_frame(self, jsonl_path):
        transforms_by_frame = {}

        with open(jsonl_path, "r", encoding="utf-8") as file:
            for line_num, raw_line in enumerate(file, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    # expect correct JSON since it has been preprocessed by fix_transforms.py, which also ensures all required keys are present
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Failed to parse line {line_num} in {jsonl_path}."
                    ) from error

                if not all(key in row for key in ("frame", "x", "y", "z", "yaw", "pitch")):
                    continue

                frame = int(row["frame"])
                transforms_by_frame[frame] = {
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "yaw": float(row["yaw"]),
                    "pitch": float(row["pitch"]),
                }

        return transforms_by_frame
