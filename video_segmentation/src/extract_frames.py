# src/extract_frames.py
import cv2, os, argparse

def extract(video_path, out_dir, prefix="frame"):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fname = f"{prefix}_{idx:06d}.jpg"
        cv2.imwrite(os.path.join(out_dir, fname), frame)
        idx += 1
    cap.release()
    print(f"[OKE] {os.path.basename(video_path)} → {idx} frames")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Chọn split để tách frames")
    args = parser.parse_args()

    base_dir = "data"
    videos_dir = os.path.join(base_dir, args.split, "videos")
    out_dir = os.path.join(base_dir, args.split, "frames")
    
    os.makedirs(out_dir, exist_ok=True)
    videos = [v for v in os.listdir(videos_dir) if v.lower().endswith((".avi", ".mp4", ".mov", ".mkv"))]

    print(f"[OKE] Tìm thấy {len(videos)} video trong {videos_dir}")
    for video_name in videos:
        video_path = os.path.join(videos_dir, video_name)
        video_base = os.path.splitext(video_name)[0]
        out_subdir = os.path.join(out_dir, video_base)
        extract(video_path, out_subdir)
    print(f"[OKE] Hoàn tất tách tất cả video trong {args.split}!")

# venv/Scripts/activate

# Tách frames cho train
# python src/extract_frames.py --split train

# Tách frames cho val
# python src/extract_frames.py --split val

# Tách frames cho test
# python src/extract_frames.py --split test


