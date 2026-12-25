"""Portable local Flask launcher for the original image frontend.
The historical server.py is preserved without modification.
"""
import argparse
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory
from model.u2net import U2NET

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT/"results/batch8_lr1e-4_ep100_main/best_model_batch8_lr1e-4_ep100_main.pth"

def create_app(checkpoint, threshold=0.5, size=320, scale="raw255"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = U2NET(3,1).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    model.eval()
    uploads, outputs = ROOT/"web/uploads", ROOT/"web/outputs"
    uploads.mkdir(parents=True, exist_ok=True); outputs.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

    @app.get("/")
    def home():
        return send_from_directory(ROOT/"web","index.html")

    @app.get("/<path:name>")
    def assets(name):
        if name not in {"style.css","script.js","favicon.ico"}:
            return "",404
        return send_from_directory(ROOT/"web",name)

    @app.post("/upload")
    def upload():
        f=request.files.get("image")
        if f is None:
            return jsonify(error="Missing image"),400
        ext=Path(f.filename or "").suffix.lower()
        if ext not in {".jpg",".jpeg",".png",".webp"}:
            return jsonify(error="Unsupported image extension"),400
        name=uuid4().hex+ext
        f.save(uploads/name)
        if cv2.imread(str(uploads/name)) is None:
            (uploads/name).unlink(missing_ok=True)
            return jsonify(error="Unreadable image"),400
        return jsonify(filename=name)

    @app.post("/process")
    def process():
        name=(request.get_json(silent=True) or {}).get("filename")
        if not isinstance(name,str) or Path(name).name != name or not (uploads/name).is_file():
            return jsonify(error="Invalid uploaded file"),400
        frame=cv2.imread(str(uploads/name))
        if frame is None:
            return jsonify(error="Unreadable image"),400
        rgb=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(size,size))
        x=torch.from_numpy(rgb).permute(2,0,1).float().unsqueeze(0).to(device)
        if scale=="unit":
            x=x/255.0
        with torch.inference_mode():
            prob=model(x)[0][0,0]
        if not torch.isfinite(prob).all():
            return jsonify(error="Non-finite model output"),500
        mask=(prob.cpu().numpy()>=threshold).astype("uint8")
        mask=cv2.resize(mask,(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_NEAREST)>0
        result=frame.copy()
        result[mask]=(0.6*frame[mask]+0.4*np.array([255,0,255])).astype("uint8")
        out="overlay_"+Path(name).stem+".png"
        if not cv2.imwrite(str(outputs/out),result):
            return jsonify(error="Unable to save result"),500
        return jsonify(result=out)

    @app.get("/result/<name>")
    def result(name):
        return send_from_directory(outputs,name)
    return app

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=DEFAULT)
    p.add_argument("--size",type=int,default=320)
    p.add_argument("--threshold",type=float,default=0.5)
    p.add_argument("--scale",choices=["raw255","unit"],default="raw255")
    a=p.parse_args()
    if a.size<64 or a.size%32 or not 0<=a.threshold<=1:
        p.error("Use size >=64 divisible by 32 and threshold in [0,1]")
    create_app(a.checkpoint,a.threshold,a.size,a.scale).run(host="127.0.0.1",port=5001,debug=False)
