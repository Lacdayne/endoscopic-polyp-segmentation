# src/generate_masks_uploaded.py
import os
import sys
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import argparse

# Cấu hình đường dẫn
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from U2NET.model import U2NET

def predict_mask(image_pil, net, transform, device):
    tensor = transform(image_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        d1, *_ = net(tensor)
        pred = torch.sigmoid(d1[:, 0, :, :])
        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        mask = (pred * 255).cpu().numpy().astype(np.uint8)[0]
    return mask

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    video_base = os.path.splitext(args.video)[0]

    # Thư mục frames của video upload
    input_dir = os.path.join(project_root, "data", args.split, "frames_uploaded", video_base)
    output_dir = os.path.join(project_root, "data", args.split, "masks_uploaded", video_base)
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(project_root, "U2NET", "saved_models", "u2net", "u2net_epoch50_320px.pth")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    net = U2NET(3, 1)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    transform = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor()
    ])

    frame_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith((".jpg", ".png"))])
    print(f"[INFO] Tìm thấy {len(frame_files)} frames cho video {video_base}")

    for f in frame_files:
        img_path = os.path.join(input_dir, f)
        image = Image.open(img_path).convert("RGB")
        mask = predict_mask(image, net, transform, device)
        mask = cv2.resize(mask, (image.width, image.height))
        save_path = os.path.join(output_dir, f)
        success, encoded_img = cv2.imencode('.jpg', mask)
        if success:
            with open(save_path, mode='wb') as out:
                encoded_img.tofile(out)

    print(f"[OKE] Đã tạo xong masks cho video: {video_base}")
