import os
import cv2
import numpy as np
from tqdm import tqdm



MASK_DIR = "output/test_results"         # mask nhị phân
FRAME_DIR = "data/test/frames"           # frame gốc
OUTPUT_VIDEO_DIR = "output/highlight_videos_overlay"
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

FPS = 25  # tốc độ video đầu ra
OVERLAY_COLOR = (0, 0, 255)  # đỏ BGR
ALPHA = 0.4  # độ trong suốt của overlay

for video_name in sorted(os.listdir(MASK_DIR)):
    mask_video_path = os.path.join(MASK_DIR, video_name)
    frame_video_path = os.path.join(FRAME_DIR, video_name)
    if not os.path.isdir(mask_video_path):
        continue

    print(f"\nĐang tạo video overlay cho: {video_name}")
    save_video_path = os.path.join(OUTPUT_VIDEO_DIR, f"{video_name}.mp4")

    mask_files = sorted(os.listdir(mask_video_path))
    if len(mask_files) == 0:
        continue

    # đọc 1 frame để lấy kích thước
    first_frame = cv2.imread(os.path.join(frame_video_path, mask_files[0]))
    h, w = first_frame.shape[:2]
    writer = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))

    for mask_name in tqdm(mask_files):
        mask_path = os.path.join(mask_video_path, mask_name)
        frame_path = os.path.join(frame_video_path, mask_name)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        frame = cv2.imread(frame_path)
        if mask is None or frame is None:
            continue

        # resize mask về đúng kích thước frame
        mask = cv2.resize(mask, (w, h))

        # nhị phân hóa mask
        mask_bin = (mask > 127).astype(np.uint8)

        # tạo overlay màu đỏ
        overlay = frame.copy()
        overlay[mask_bin == 1] = OVERLAY_COLOR

        # ghép overlay với frame gốc
        frame_out = cv2.addWeighted(overlay, ALPHA, frame, 1 - ALPHA, 0)

        writer.write(frame_out)

    writer.release()
    print(f"Video lưu tại: {save_video_path}")

print("\nHoàn tất! Video highlight với overlay lưu trong:", OUTPUT_VIDEO_DIR)

# python -m src.inference_video_seg