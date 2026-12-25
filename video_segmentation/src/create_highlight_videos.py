# create_highlight_videos.py
import os
import cv2
import numpy as np
from tqdm import tqdm

MASK_DIR = "output/test_results"         # mask nhị phân
FRAME_DIR = "data/test/frames"           # frame gốc
SEGMENT_DIR = "output/segmentation_vis"  # ảnh có khung contour
OUTPUT_VIDEO_DIR = "output/highlight_videos"
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

# Tham số
AREA_RATIO_THRESHOLD = 0.05  # Giữ frame nếu vùng trắng ≥ 5% ảnh
FPS = 25                     # tốc độ video đầu ra

for video_name in sorted(os.listdir(MASK_DIR)):
    mask_video_path = os.path.join(MASK_DIR, video_name)
    frame_video_path = os.path.join(FRAME_DIR, video_name)
    seg_video_path = os.path.join(SEGMENT_DIR, video_name)
    if not (os.path.isdir(mask_video_path) and os.path.isdir(seg_video_path)):
        continue

    print(f"\nĐang tạo video highlight cho: {video_name}")
    save_video_path = os.path.join(OUTPUT_VIDEO_DIR, f"{video_name}.mp4")

    # Đọc danh sách frame
    mask_files = sorted(os.listdir(mask_video_path))
    example_frame_path = os.path.join(seg_video_path, mask_files[0])
    frame_example = cv2.imread(example_frame_path)
    if frame_example is None:
        continue

    height, width = frame_example.shape[:2]
    writer = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (width, height))

    kept_frames = 0

    for mask_name in tqdm(mask_files):
        mask_path = os.path.join(mask_video_path, mask_name)
        seg_path = os.path.join(seg_video_path, mask_name)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        seg_frame = cv2.imread(seg_path)
        if mask is None or seg_frame is None:
            continue

        # Resize khớp
        mask = cv2.resize(mask, (width, height))

        # Tính diện tích vùng trắng (vùng bệnh)
        area_ratio = np.sum(mask > 127) / (mask.shape[0] * mask.shape[1])

        # Nếu vùng đủ lớn → thêm frame vào video
        if area_ratio >= AREA_RATIO_THRESHOLD:
            writer.write(seg_frame)
            kept_frames += 1

    writer.release()
    print(f"Video lưu tại: {save_video_path} ({kept_frames} frames được giữ lại)")

print("\nHoàn tất! Video highlight lưu tại:", OUTPUT_VIDEO_DIR)


# venv/Scripts/activate

# python -m src.create_highlight_videos