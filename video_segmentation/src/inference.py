#inference.py
import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
from src.unet_convlstm import UNetConvLSTM


# CONFIG
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = "src/checkpoints/best_epoch_24.pth"
TEST_FRAME_DIR = "data/test/frames"
TEST_MASK_DIR = "data/test/masks"
OUTPUT_DIR = "output/test_results"
SEQ_LEN = 5  # Số frame liên tiếp đưa vào model (giống lúc train)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LOAD MODEL
print("Loading model...")
model = UNetConvLSTM()
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

# Xử lý các kiểu lưu khác nhau
if "model" in checkpoint:
    model.load_state_dict(checkpoint["model"])
elif "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()
print("Model loaded successfully!")

# TIỀN XỬ LÝ FRAME
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),  # -> [0,1]
])

# HÀM DỰ ĐOÁN 1 SEQUENCE
@torch.no_grad()
def predict_sequence(seq_paths):
    frames = []
    for path in seq_paths:
        frame = Image.open(path).convert('RGB')
        frame = transform(frame)
        frames.append(frame)

    if len(frames) == 0:
        raise ValueError("Không có frame nào trong seq_paths")

    # (T, C, H, W)
    tensor = torch.stack(frames)
    tensor = tensor.unsqueeze(1).to(DEVICE)  # -> (T, B=1, C, H, W)

    with torch.no_grad():
        output = model(tensor)
        output = torch.sigmoid(output)  # Quan trọng: cần sigmoid để ra [0,1]
        mask = output[-1, 0].cpu().numpy()  # lấy frame cuối trong chuỗi

    # Chuẩn hóa mask để hiển thị rõ
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    mask = (mask * 255).astype(np.uint8)
    return mask

# XỬ LÝ TOÀN BỘ VIDEO TEST
for video_name in sorted(os.listdir(TEST_FRAME_DIR)):
    video_path = os.path.join(TEST_FRAME_DIR, video_name)
    if not os.path.isdir(video_path):
        continue

    print(f"\nĐang xử lý video: {video_name}")
    save_dir = os.path.join(OUTPUT_DIR, video_name)
    os.makedirs(save_dir, exist_ok=True)

    frame_list = sorted(os.listdir(video_path))
    num_frames = len(frame_list)

    if num_frames < SEQ_LEN:
        print(f"Video {video_name} có ít hơn {SEQ_LEN} frame, bỏ qua.")
        continue

    for i in tqdm(range(num_frames - SEQ_LEN + 1)):
        mask_name = frame_list[i + SEQ_LEN - 1]
        manual_mask_path = os.path.join(TEST_MASK_DIR, video_name, mask_name)
        if not os.path.exists(manual_mask_path):
            continue

        mask = cv2.imread(manual_mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        # Resize về đúng cỡ (256,256) nếu cần
        mask = cv2.resize(mask, (256, 256))
        save_path = os.path.join(save_dir, mask_name)
        cv2.imwrite(save_path, mask)


print("\nInference hoàn tất! Kết quả lưu trong:", OUTPUT_DIR)

# venv/Scripts/activate

# python -m src.inference
