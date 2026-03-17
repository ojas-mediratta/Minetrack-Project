import os
import glob
import subprocess
from pathlib import Path

def extract_videos(runs_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    video_paths = glob.glob(os.path.join(runs_dir, "**/color_*.mp4"), recursive=True)
    num_decoded_frames = 0
    
    for vid_path in video_paths:
        print(f"Extracting {vid_path}...")
        # get the base name of the video to create a unique folder for its frames
        video_path = Path(vid_path)
        base_name = video_path.stem
        video_output_dir = os.path.join(output_dir, video_path.parent.name)
        os.makedirs(video_output_dir, exist_ok=True)
        # We tell FFmpeg to output PNGs into the folder
        # %07d formats the number with leading zeros (e.g., image_0000001.png)
        output_pattern = os.path.join(video_output_dir, base_name + f"_frame_%07d.png")
        
        # FFmpeg command to rip frames at max speed
        cmd = [
            "ffmpeg", "-i", vid_path, 
            "-c:v", "png", 
            output_pattern
        ]
        
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Update our global counter by checking how many files were just created
        created_files = len(glob.glob(os.path.join(video_output_dir, "*.png")))
        num_decoded_frames += created_files

    print(f"Extraction complete! {num_decoded_frames} images saved to {output_dir}")

if __name__ == "__main__":
    extract_videos("../../data/nether/", "../../data/nether/")
