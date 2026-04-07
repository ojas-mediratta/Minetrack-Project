import os
import glob
import json
import re
import torch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset

class FrameTransformDataset(Dataset):
    def __init__(self, extracted_dir, max_skip=20):
        self.runs = []
        self.max_skip = max_skip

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

    def __len__(self):
        return sum(len(run) for run in self.runs) - self.max_skip * len(self.runs) # we subtract max_skip from each run since we can't use the last max_skip frames of each run due to lack of future transforms for those frames

    def __getitem__(self, idx):
        if idx < self.__len__():
            cumulative = 0
            for run in self.runs:
                if idx < cumulative + len(run) - self.max_skip:
                    # first image
                    img_path1, transform1 = run[idx - cumulative]
                    frame1 = self._read_rgb_tensor(img_path1)
                    # second image
                    img_path2, transform2 = run[idx - cumulative + np.random.randint(1, self.max_skip + 1)] # randomly sample the second frame from the next max_skip frames to add some variability to the training data
                    frame2 = self._read_rgb_tensor(img_path2)
                    # relative transform
                    relative_transform = np.linalg.inv(transform1) @ transform2
                    return torch.stack([frame1, frame2], dim=0), torch.tensor(relative_transform, dtype=torch.float32).view(1,4,4)
                cumulative += len(run) - self.max_skip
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
            if not self._is_valid_image_file(img_path):
                skipped_invalid_images += 1
                continue

            frame_id = self._extract_frame_id(img_path)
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

            transform = self._create_transform(tf["x"], tf["y"], tf["z"], tf["yaw"], tf["pitch"])

            run_samples.append((img_path, transform))

        if skipped_invalid_images > 0:
            print(f"Skipped {skipped_invalid_images} invalid image files while building FrameTransformDataset samples.")

        return run_samples

    @staticmethod
    def _is_valid_image_file(img_path):
        return os.path.isfile(img_path) and os.path.getsize(img_path) > 0

    @staticmethod
    def _extract_frame_id(image_path):
        match = re.search(r"_frame_(\d+)\.png$", image_path)
        if match is None:
            return None
        return int(match.group(1))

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
        rotation_matrix = FrameTransformDataset._create_rotation_matrix(yaw_deg, pitch_deg)
        transform = np.eye(4)
        transform[:3, :3] = rotation_matrix
        transform[:3, 3] = [x, y, z]
        return transform
