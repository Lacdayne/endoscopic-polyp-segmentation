import sys
import os

# Thêm src và U2NET/model vào sys.path để Python tìm module
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "U2NET", "model"))

from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# ---- Import U2NET ----
from u2net import U2NET

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "U2NET", "saved_models", "u2net", "u2net_epoch50_320px.pth")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Load U2NET model ----
model = U2NET(3, 1).to(device)
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint)
model.eval()

# ---- Transform ảnh ----
transform = transforms.Compose([
    transforms.Resize((320, 320)),  # theo size train U2Net
    transforms.ToTensor()
])

# ---- Predict mask cho frame đơn ----
def predict_mask(frame):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    tensor = transform(img).unsqueeze(0).to(device)  # [1, C, H, W]
    with torch.no_grad():
        mask = model(tensor)[0]  # U2NET output [B, 1, H, W]
        mask = torch.sigmoid(mask)  # đảm bảo output trong [0,1]
        mask = mask.squeeze().cpu().numpy()
    return (mask > 0.5).astype("uint8")

# ---- Overlay mask ----
def overlay_mask(frame, mask, alpha=0.4):
    m = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    red_layer = np.zeros_like(frame)
    red_layer[:, :, 2] = 255
    return np.where(m[..., None] > 0,
                    (1 - alpha) * frame + alpha * red_layer,
                    frame).astype(np.uint8)

# ---- Route upload video ----
@app.route("/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "Không có video!"}), 400
    f = request.files["video"]
    save_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(save_path)
    return jsonify({"message": "Upload thành công", "filename": f.filename})

# ---- Route xem video gốc ----
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

# ---- Route xử lý video ----
@app.route("/process", methods=["POST"])
def process_video():
    data = request.get_json()
    filename = data.get("filename")
    path = os.path.join(UPLOAD_DIR, filename)

    cap = cv2.VideoCapture(path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_name = f"overlay_{os.path.splitext(filename)[0]}.mp4"
    out_path = os.path.join(OUTPUT_DIR, out_name)

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        mask = predict_mask(frame)
        over = overlay_mask(frame, mask)
        writer.write(over)

    cap.release()
    writer.release()
    return jsonify({"message": "Xử lý xong", "result": out_name})

# ---- Route xem video overlay ----
@app.route("/result/<name>")
def result(name):
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.exists(path):
        return "Video không tồn tại", 404

    def generate():
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                yield chunk

    return Response(generate(), mimetype="video/mp4")

if __name__ == "__main__":
    app.run(port=5000, debug=True)
