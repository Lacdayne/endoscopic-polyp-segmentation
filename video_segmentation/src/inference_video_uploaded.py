import os
import cv2
import numpy as np
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
parser.add_argument("--split", default="test")
args = parser.parse_args()

video_name = args.video
project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

MASK_DIR = os.path.join(project_root, "output", "test_results_uploaded", os.path.splitext(video_name)[0])
FRAME_DIR = os.path.join(project_root, "data", args.split, "frames_uploaded", os.path.splitext(video_name)[0])
OUTPUT_VIDEO_DIR = os.path.join(project_root, "output", "highlight_videos_overlay_uploaded")
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

FPS = 25
OVERLAY_COLOR = (0, 0, 255)
ALPHA = 0.4

if not os.path.isdir(MASK_DIR) or not os.path.isdir(FRAME_DIR):
    raise FileNotFoundError("Không tìm thấy mask hoặc frame cho video upload")

save_video_path = os.path.join(OUTPUT_VIDEO_DIR, f"{video_name}.mp4")

mask_files = sorted(os.listdir(MASK_DIR))
if len(mask_files) == 0:
    raise ValueError("Không có mask nào để tạo video")

first_frame = cv2.imread(os.path.join(FRAME_DIR, mask_files[0]))
h, w = first_frame.shape[:2]
writer = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))

for mask_name in tqdm(mask_files):
    mask_path = os.path.join(MASK_DIR, mask_name)
    frame_path = os.path.join(FRAME_DIR, mask_name)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    frame = cv2.imread(frame_path)
    if mask is None or frame is None:
        continue

    mask = cv2.resize(mask, (w, h))
    mask_bin = (mask > 127).astype(np.uint8)

    overlay = frame.copy()
    overlay[mask_bin == 1] = OVERLAY_COLOR
    frame_out = cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0)
    writer.write(frame_out)

writer.release()
print(f"✅ Video overlay cho {video_name} lưu tại: {save_video_path}")
