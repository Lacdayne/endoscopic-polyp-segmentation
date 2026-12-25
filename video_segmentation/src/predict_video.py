"""Portable video overlay inference with existing checkpoints; no training."""
import argparse
from collections import deque
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from U2NET.model import U2NET
from predict_temporal import load_model as load_temporal, predict_frames

def load_teacher(checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = U2NET(3, 1).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()

def teacher_mask(model, frame, size, threshold, device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size))
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    with torch.inference_mode():
        prob = model(x)[0][0, 0]
    if not torch.isfinite(prob).all():
        raise ValueError("Non-finite teacher output")
    mask = (prob.cpu().numpy() >= threshold).astype("uint8") * 255
    return cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

def overlay(frame, mask):
    result = frame.copy()
    pixels = mask > 0
    result[pixels] = (0.6 * frame[pixels] + 0.4 * np.array([0, 0, 255])).astype("uint8")
    return result

def process_video(source, output, checkpoint, mode="framewise", size=320, threshold=0.5,
                  scale="raw255", device=None, limit=None, model=None):
    """Temporal mode outputs only frames with a complete five-frame window (N-4 frames)."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("Output must be a new path")
    if size < 64 or size % 32 or not 0 <= threshold <= 1:
        raise ValueError("Use a size >=64 divisible by 32 and threshold in [0,1]")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        model = load_teacher(checkpoint, device) if mode == "framewise" else load_temporal(checkpoint, device)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open input video")
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    codec = None
    seen = written = 0
    frames = deque(maxlen=5)
    try:
        for name in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*name), fps, (width, height))
            if writer.isOpened():
                codec = name
                break
            writer.release()
        if codec is None:
            raise RuntimeError("No supported MP4 encoder (avc1/mp4v)")
        while limit is None or seen < limit:
            ok, frame = cap.read()
            if not ok:
                break
            seen += 1
            if mode == "framewise":
                result = overlay(frame, teacher_mask(model, frame, size, threshold, device))
            else:
                frames.append(frame)
                if len(frames) < 5:
                    continue
                mask = predict_frames(model, list(frames), size, scale, threshold, device)
                result = overlay(frames[2], mask)
            writer.write(result)
            written += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if written == 0 and output.exists():
            output.unlink()
    if not written:
        raise ValueError("No output frames; temporal mode requires at least five inputs")
    return {"mode": mode, "input_frames": seen, "output_frames": written, "codec": codec,
            "size": size, "threshold": threshold, "audio_preserved": False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", choices=["framewise", "temporal"], default="framewise")
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--scale", choices=["raw255","unit"], default="raw255")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="Optional input-frame cap for smoke tests")
    a = p.parse_args()
    print(process_video(a.input,a.output,a.checkpoint,a.mode,a.size,a.threshold,a.scale,a.device,a.limit))

if __name__ == "__main__":
    main()
