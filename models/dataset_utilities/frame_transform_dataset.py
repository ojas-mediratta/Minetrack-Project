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

        for jsonl_path in self.jsonl_paths:
            run_dir = os.path.dirname(jsonl_path)
            image_paths = sorted(glob.glob(os.path.join(run_dir, "*.png")))

            if len(image_paths) < 2:
                continue

            transforms_by_frame = self._load_transforms_by_frame(jsonl_path)
            if not transforms_by_frame:
                continue

            run_samples = self._build_run_samples(image_paths, transforms_by_frame)
            self.samples.extend(run_samples)

        print(f"Built {len(self.samples)} consecutive frame pairs.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path_1, img_path_2, rel_transform = self.samples[idx]

        frame_1 = self._read_rgb_tensor(img_path_1)
        frame_2 = self._read_rgb_tensor(img_path_2)
        transform_tensor = torch.tensor(rel_transform, dtype=torch.float32)

        return frame_1, frame_2, transform_tensor

    def _read_rgb_tensor(self, img_path):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img_rgb).permute(2, 0, 1)

    def _build_run_samples(self, image_paths, transforms_by_frame):
        run_samples = []

        # Images are named with 1-based frame ids (e.g., ..._frame_0000001.png),
        # while JSONL frame ids are typically 0-based with an initial -1 row.
        # Mapping image frame N -> JSONL frame (N - 1) aligns both streams.
        for i in range(len(image_paths) - 1):
            frame_id_1 = self._extract_frame_id(image_paths[i])
            frame_id_2 = self._extract_frame_id(image_paths[i + 1])
            if frame_id_1 is None or frame_id_2 is None:
                continue

            if frame_id_2 != frame_id_1 + 1:
                continue

            t1 = transforms_by_frame.get(frame_id_1)
            t2 = transforms_by_frame.get(frame_id_2)
            if t1 is None or t2 is None:
                continue

            # generate transform matrix for each transform and then compute the relative transform between them

            transform_1 = self._create_transform(t1["x"], t1["y"], t1["z"], t1["yaw"], t1["pitch"])
            transform_2 = self._create_transform(t2["x"], t2["y"], t2["z"], t2["yaw"], t2["pitch"])
            relative_transform = np.linalg.inv(transform_1) @ transform_2

            run_samples.append((image_paths[i], image_paths[i + 1], relative_transform))

        return run_samples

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