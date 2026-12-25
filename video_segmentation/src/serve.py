"""Portable local Flask launcher for the original video frontend.
Uses the frame-wise teacher model by default. Original server.py is unchanged.
"""
import argparse
from pathlib import Path
from uuid import uuid4
import torch
from flask import Flask, request, jsonify, send_from_directory
from predict_video import ROOT, process_video, load_teacher, load_temporal

DEFAULT = ROOT/"U2NET/saved_models/u2net/u2net_epoch50_320px.pth"

def create_app(checkpoint, mode="framewise", size=320, threshold=0.5, scale="raw255"):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=(load_teacher if mode=="framewise" else load_temporal)(checkpoint,device)
    uploads, outputs=ROOT/"uploads", ROOT/"outputs"
    uploads.mkdir(parents=True,exist_ok=True); outputs.mkdir(parents=True,exist_ok=True)
    app=Flask(__name__,static_folder=None)
    app.config["MAX_CONTENT_LENGTH"]=200*1024*1024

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
        f=request.files.get("video")
        if f is None:
            return jsonify(error="Missing video"),400
        ext=Path(f.filename or "").suffix.lower()
        if ext not in {".mp4",".avi",".mov",".mkv",".webm"}:
            return jsonify(error="Unsupported video extension"),400
        name=uuid4().hex+ext
        f.save(uploads/name)
        return jsonify(filename=name)
    @app.get("/uploads/<name>")
    def uploaded(name):
        return send_from_directory(uploads,name,conditional=True)
    @app.post("/process")
    def process():
        name=(request.get_json(silent=True) or {}).get("filename")
        if not isinstance(name,str) or Path(name).name!=name or not (uploads/name).is_file():
            return jsonify(error="Invalid uploaded file"),400
        out="overlay_"+uuid4().hex+".mp4"
        try:
            info=process_video(uploads/name,outputs/out,checkpoint,mode,size,threshold,scale,device,model=model)
        except (ValueError,RuntimeError,IOError) as e:
            (outputs/out).unlink(missing_ok=True)
            return jsonify(error=str(e)),400
        return jsonify(result=out,**info)
    @app.get("/result/<name>")
    def result(name):
        return send_from_directory(outputs,name,conditional=True)
    return app

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=None)
    p.add_argument("--mode",choices=["framewise","temporal"],default="framewise")
    p.add_argument("--size",type=int,default=320)
    p.add_argument("--threshold",type=float,default=0.5)
    p.add_argument("--scale",choices=["raw255","unit"],default="raw255")
    a=p.parse_args()
    if a.size<64 or a.size%32 or not 0<=a.threshold<=1:
        p.error("Use size >=64 divisible by 32 and threshold in [0,1]")
    if a.mode=="temporal" and a.checkpoint is None:
        p.error("Temporal mode requires --checkpoint")
    create_app(a.checkpoint or DEFAULT,a.mode,a.size,a.threshold,a.scale).run(host="127.0.0.1",port=5000,debug=False)
