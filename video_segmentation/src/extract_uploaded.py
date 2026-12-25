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
    parser.add_argument("--split", default="test")
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    video_path = f"data/{args.split}/videos/{args.video}"
    out_dir = f"data/{args.split}/frames_uploaded/{os.path.splitext(args.video)[0]}"

    extract(video_path, out_dir)
