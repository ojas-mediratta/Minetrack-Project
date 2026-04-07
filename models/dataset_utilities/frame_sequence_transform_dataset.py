import os
import glob
import json
import re
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset

class FrameSequenceTransformDataset(Dataset):
    def __init__(self, extracted_dir):
        self.samples = []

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
        # each sample is a complete frame sequence from a run, represented as a list of (frame_path, transform) pairs
        for jsonl_path in self.jsonl_paths:
            run_dir = os.path.dirname(jsonl_path)
            image_paths = sorted(glob.glob(os.path.join(run_dir, "color*.png")))

            if len(image_paths) < 2:
                continue

            transforms_by_frame = self._load_transforms_by_frame(jsonl_path)
            if not transforms_by_frame:
                continue
            # create SE3 transforms for each frame and build a list of (frame_path, transform) pairs for the entire sequence

            frame_sequence = []
            skipped_invalid_images = 0
            for img_path in image_paths:
                if not self._is_valid_image_file(img_path):
                    skipped_invalid_images += 1
                    continue

                frame_name = os.path.basename(img_path)
                frame_id = self._extract_frame_id(frame_name)
                # strip out first frame since it can be degenerate from capture
                if frame_id is not None and frame_id < 0:
                    continue
                if frame_id is None:
                    raise ValueError(f"Failed to extract frame ID from image filename: {frame_name}. Expected format: *_frame_{{number}}.png")
                if frame_id not in transforms_by_frame and frame_id != 1: # allow frame 1 to be missing since it can be degenerate from capture, but all other frames should have transforms
                    raise ValueError(f"Expected to find a transform for frame {frame_name} in {jsonl_path}, but it is missing. Please ensure all data is preprocessed by fix_transforms.py.")
                if frame_id == 1 and frame_id not in transforms_by_frame:
                    print("skipping missing transform for frame 1 since it can be degenerate from capture")
                    continue
                transform_data = transforms_by_frame[frame_id]
                transform = self._create_transform(
                    transform_data["x"],
                    transform_data["y"],
                    transform_data["z"],
                    transform_data["yaw"],
                    transform_data["pitch"]
                )
                frame_sequence.append((img_path, transform))
            if skipped_invalid_images > 0:
                print(f"Skipped {skipped_invalid_images} invalid image files while building a frame sequence.")
            if frame_sequence:
                self.samples.append(frame_sequence) # Each sample is a list of (frame_path, transform) pairs representing the entire sequence of frames in a run
        print(f"Built {len(self.samples)} frame sequences.")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_sequence = self.samples[idx] # Each sample is a list containing a single frame sequence
        frames = []
        transforms = []
        for img_path, transform in frame_sequence:
            frames.append(self._read_rgb_tensor(img_path))
            transforms.append(transform)
        frames_tensor = torch.stack(frames) # Shape: [Sequence Length, 3, 256, 256]
        transforms_tensor = torch.tensor(np.array(transforms, dtype=np.float32)) # Shape: [Sequence Length, 4, 4]
        return frames_tensor, transforms_tensor
    
    def _read_rgb_tensor(self, img_path):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img_rgb).permute(2, 0, 1)
    
    @staticmethod
    def _extract_frame_id(image_path):
        match = re.search(r"_frame_(\d+)\.png$", image_path)
        if match is None:
            return None
        return int(match.group(1))

    @staticmethod
    def _is_valid_image_file(img_path):
        return os.path.isfile(img_path) and os.path.getsize(img_path) > 0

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

    @staticmethod
    def _wrap_angle_deg(angle_deg):
        return ((angle_deg + 180.0) % 360.0) - 180.0

    @staticmethod
    def _create_rotation_matrix(yaw_deg, pitch_deg):
        # Minecraft uses a Y-up coordinate system with yaw=0 facing +Z and increasing clockwise.
        # We can create a rotation matrix by applying yaw (around Y) then pitch (around X).
        r_yaw = R.from_euler("y", yaw_deg, degrees=True)
        r_pitch = R.from_euler("x", pitch_deg, degrees=True)
        r = r_yaw * r_pitch
        return r.as_matrix()
    
    @staticmethod
    def _create_transform(x, y, z, yaw_deg, pitch_deg):
        rotation_matrix = FrameSequenceTransformDataset._create_rotation_matrix(yaw_deg, pitch_deg)
        transform = np.eye(4)
        transform[:3, :3] = rotation_matrix
        transform[:3, 3] = [x, y, z]
        return transform
