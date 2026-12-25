# src/inference_uploaded.py
import os
import sys
import cv2
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
import argparse

# ===== Chuẩn bị path =====
project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)
from src.unet_convlstm import UNetConvLSTM

# ===== Nhận tham số =====
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True, help="Tên video (VD: sample.mp4)")
parser.add_argument("--split", default="test")
args = parser.parse_args()

# ===== Cấu hình =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = 5
CHECKPOINT_PATH = os.path.join(project_root, "src", "checkpoints", "best_epoch_24.pth")

VIDEO_NAME = os.path.splitext(args.video)[0]
VIDEO_PATH = os.path.join(project_root, "data", args.split, "videos", args.video)
FRAME_DIR = os.path.join(project_root, "data", args.split, "frames_uploaded", VIDEO_NAME)
OUTPUT_DIR = os.path.join(project_root, "output", "uploaded_results", VIDEO_NAME)
os.makedirs(FRAME_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== Bước 1: Tách frames nếu chưa có =====
if not os.listdir(FRAME_DIR):
    cap = cv2.VideoCapture(VIDEO_PATH)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fname = f"frame_{idx:06d}.jpg"
        cv2.imwrite(os.path.join(FRAME_DIR, fname), frame)
        idx += 1
    cap.release()
    print(f"[INFO] Đã tách {idx} frames cho video '{args.video}'.")

# ===== Bước 2: Load model =====
model = UNetConvLSTM()
ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt.get("model", ckpt))
model.to(DEVICE).eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# ===== Hàm dự đoán =====
@torch.no_grad()
def predict_sequence(seq_paths):
    frames = [transform(Image.open(p).convert('RGB')) for p in seq_paths]
    tensor = torch.stack(frames).unsqueeze(1).to(DEVICE)
    output = torch.sigmoid(model(tensor))
    mask = output[-1, 0].cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    mask = (mask * 255).astype(np.uint8)
    return mask

# ===== Bước 3: Dự đoán trên từng frame =====
frame_files = sorted([f for f in os.listdir(FRAME_DIR) if f.lower().endswith(('.jpg','.png'))])
if len(frame_files) < SEQ_LEN:
    raise ValueError(f"Video {args.video} có ít hơn {SEQ_LEN} frame!")

print(f"[PROCESS] Inference video '{args.video}' | {len(frame_files)} frames")

for i in tqdm(range(len(frame_files) - SEQ_LEN + 1)):
    seq_paths = [os.path.join(FRAME_DIR, frame_files[j]) for j in range(i, i+SEQ_LEN)]
    mask = predict_sequence(seq_paths)
    mask_name = frame_files[i + SEQ_LEN - 1]
    cv2.imwrite(os.path.join(OUTPUT_DIR, mask_name), mask)

print(f"[✅ DONE] Inference video {args.video} hoàn tất! Kết quả lưu trong: {OUTPUT_DIR}")
