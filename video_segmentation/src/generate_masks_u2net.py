# src/generate_masks_u2net.py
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Chọn split để tạo mask")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.normpath(os.path.join(base_dir, ".."))

    model_path = os.path.join(project_root, "U2NET", "saved_models", "u2net", "u2net_epoch50_320px.pth")
    input_dir = os.path.join(project_root, "data", args.split, "frames")
    output_dir = os.path.join(project_root, "data", args.split, "masks")
    os.makedirs(output_dir, exist_ok=True)

    # Thiết bị
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    print(f"Model path: {model_path} | Exists: {os.path.exists(model_path)}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy file model: {model_path}")

    # Load model
    print("Loading U2NET model ...")
    net = U2NET(3, 1)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    print("Model loaded successfully!\n")

    # Transform ảnh đầu vào
    transform = transforms.Compose([
        transforms.Resize((320, 320)),
        transforms.ToTensor()
    ])
    
    # Hàm xử lý 1 ảnh
    def predict_mask(image_pil):
        tensor = transform(image_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            d1, *_ = net(tensor)
            pred = torch.sigmoid(d1[:, 0, :, :])
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            mask = (pred * 255).cpu().numpy().astype(np.uint8)[0]
        return mask

    # Duyệt qua từng video (thư mục con trong frames)
    videos = [v for v in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, v))]
    print(f"[INFO] Tìm thấy {len(videos)} video trong {input_dir}")

    for video_name in videos:
        frames_dir = os.path.join(input_dir, video_name)
        masks_dir = os.path.join(output_dir, video_name)
        os.makedirs(masks_dir, exist_ok=True)
        
        image_files = [f for f in os.listdir(frames_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"\nVideo: {video_name} | Tổng số frames: {len(image_files)}")

        for i, filename in enumerate(sorted(image_files)):
            img_path = os.path.join(frames_dir, filename)
            image = Image.open(img_path).convert("RGB")
            mask = predict_mask(image)

            # Resize lại đúng kích thước gốc
            mask = cv2.resize(mask, (image.width, image.height))

            save_path = os.path.join(masks_dir, filename)
            success, encoded_img = cv2.imencode('.jpg', mask)
            if success:
                with open(save_path, mode='wb') as f:
                    encoded_img.tofile(f)
            else:
                print(f"[ERR] Ghi file thất bại: {save_path}")

        print(f"[OKE] Đã tạo xong masks cho video: {video_name}")

    print(f"\n[OKE] Hoàn tất! Tất cả mask đã được lưu trong: {output_dir}")

# venv/Scripts/activate

# Sinh mask cho tập train
# python src/generate_masks_u2net.py --split train

# Sinh mask cho tập val
# python src/generate_masks_u2net.py --split val

# Sinh mask cho tập test
# python src/generate_masks_u2net.py --split test