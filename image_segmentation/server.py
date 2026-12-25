import os
from flask import Flask, request, jsonify, send_file, send_from_directory
import cv2
import torch
import numpy as np
from model.u2net import U2NET
from flask_cors import CORS
import albumentations as A
from albumentations.pytorch import ToTensorV2

app = Flask(__name__)
CORS(app)

BASE_DIR = r"D:\U-2-NET"
UPLOAD_DIR = os.path.join(BASE_DIR, "web", "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "web", "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.route("/")
def home():
    return send_from_directory(os.path.join(BASE_DIR, "web"), "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(os.path.join(BASE_DIR, "web"), path)

# ============================
# MODEL
# ============================
MODEL_PATH = os.path.join(BASE_DIR, "results", "batch8_lr1e-4_ep100_main",
                          "best_model_batch8_lr1e-4_ep100_main.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = U2NET(3, 1).to(device)

# Load checkpoint robust
checkpoint = torch.load(MODEL_PATH, map_location=device)
res = model.load_state_dict(checkpoint, strict=False)
print("Load checkpoint result:", res)
model.eval()

# ============================
# Transform giống training
# ============================
infer_transform = A.Compose([
    A.Resize(320, 320),  # giống training
    ToTensorV2()
])

# ============================
# Predict mask
# ============================
def predict_mask(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    aug = infer_transform(image=img_rgb)
    img_t = aug["image"].unsqueeze(0).to(device).float()

    with torch.no_grad():
        outputs = model(img_t)

    pred = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

    # DEBUG
    out_cpu = pred[0,0].detach().cpu()
    print(f"[DEBUG] raw pred -> min: {out_cpu.min():.4f}, max: {out_cpu.max():.4f}, mean: {out_cpu.mean():.4f}")

    pred_np = torch.sigmoid(pred[0,0]).cpu().numpy()
    pred_np = cv2.resize(pred_np, (frame.shape[1], frame.shape[0]))

    # Chuẩn hóa mask để overlay rõ hơn
    pred_np = (pred_np - pred_np.min()) / (pred_np.max() - pred_np.min() + 1e-8)

    print(f"[DEBUG] Mask stats -> min: {pred_np.min():.4f}, max: {pred_np.max():.4f}, mean: {pred_np.mean():.4f}")
    return pred_np  # trả về giá trị float 0~1

# ============================
# Overlay mask
# ============================
def overlay_mask(frame, mask, alpha=0.4):
    overlay = frame.copy().astype(np.float32)
    mask_3ch = np.stack([mask]*3, axis=-1)
    overlay = (1 - alpha*mask_3ch) * overlay + alpha*mask_3ch * np.array([255,0,255], dtype=np.float32)  # tím
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay

# ============================
# ROUTES
# ============================
@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "Không có ảnh"}), 400
    f = request.files["image"]
    save_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(save_path)
    return jsonify({"filename": f.filename})

@app.route("/process", methods=["POST"])
def process():
    data = request.get_json()
    filename = data.get("filename")
    path = os.path.join(UPLOAD_DIR, filename)
    frame = cv2.imread(path)
    mask = predict_mask(frame)
    over = overlay_mask(frame, mask)
    out_path = os.path.join(OUTPUT_DIR, "overlay_" + filename)
    cv2.imwrite(out_path, over)
    return jsonify({"result": "overlay_" + filename})

@app.route("/result/<filename>")
def result(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    return send_file(path, mimetype="image/png")

if __name__ == "__main__":
    app.run(port=5001, debug=True)
