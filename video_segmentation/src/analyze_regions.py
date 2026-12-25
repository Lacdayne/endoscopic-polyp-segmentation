#analyze_regions.py
import os
import cv2
import numpy as np
from tqdm import tqdm

MASK_DIR = "output/test_results"         # mask đầu ra từ bước trước
FRAME_DIR = "data/test/frames"           # frame gốc
OUTPUT_DIR = "output/segmentation_vis"   # lưu ảnh có contour + thông tin
os.makedirs(OUTPUT_DIR, exist_ok=True)

for video_name in sorted(os.listdir(MASK_DIR)):
    mask_video_path = os.path.join(MASK_DIR, video_name)
    frame_video_path = os.path.join(FRAME_DIR, video_name)
    if not os.path.isdir(mask_video_path):
        continue

    print(f"\nPhân vùng video: {video_name}")
    save_dir = os.path.join(OUTPUT_DIR, video_name)
    os.makedirs(save_dir, exist_ok=True)

    mask_files = sorted(os.listdir(mask_video_path))
    for mask_name in tqdm(mask_files):
        mask_path = os.path.join(mask_video_path, mask_name)
        frame_path = os.path.join(frame_video_path, mask_name)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        frame = cv2.imread(frame_path)
        if mask is None or frame is None:
            continue

        # Resize mask khớp kích thước frame
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))

        # Bỏ vùng góc có chữ overlay
        mask[:100, :200] = 0

        # Tự động threshold theo Otsu
        _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Tìm contour
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if area < 500:
                continue

            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, f"{int(area)}", (x, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)



        # Lưu ảnh có overlay
        save_path = os.path.join(save_dir, mask_name)
        cv2.imwrite(save_path, frame)

print("\nPhân vùng hoàn tất! Kết quả lưu trong:", OUTPUT_DIR)


# venv/Scripts/activate

# python -m src.analyze_regions