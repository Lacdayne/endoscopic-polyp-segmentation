"""New, checkpoint-compatible inference entry point. Historical training stays unchanged."""
import argparse
from pathlib import Path
import cv2
import torch
from unet_convlstm import UNetConvLSTM

def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    for key in ("model", "model_state", "model_state_dict", "state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    model = UNetConvLSTM().to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()

def predict_frames(model, frames, size, scale, threshold, device):
    """Predict the central frame, without accessing labels or reapplying sigmoid."""
    tensors = []
    for frame in frames:
        if frame is None:
            raise ValueError("Unreadable input frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size))
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
        if scale == "unit":
            tensor = tensor / 255.0
        tensors.append(tensor)
    x = torch.stack(tensors).unsqueeze(1).to(device)
    with torch.inference_mode():
        prob = model(x)[0, 0].cpu().numpy()
    if not torch.isfinite(torch.from_numpy(prob)).all():
        raise ValueError("Model produced non-finite probabilities")
    center = frames[len(frames)//2]
    mask = (prob >= threshold).astype("uint8") * 255
    return cv2.resize(mask, (center.shape[1], center.shape[0]),
                      interpolation=cv2.INTER_NEAREST)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--scale", choices=["raw255", "unit"], default="raw255",
                   help="Explicit pixel scaling; raw255 mirrors the historical ToTensorV2 training path.")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.size < 32 or not 0 <= a.threshold <= 1:
        p.error("size must be at least 32 and threshold must be in [0,1]")
    files = sorted(x for x in a.frames_dir.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 5:
        p.error("At least five ordered image files are required.")
    if a.output_dir.resolve() == a.frames_dir.resolve():
        p.error("Output must not overwrite source frames.")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        p.error("Choose an empty output directory to preserve historical predictions.")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    model = load_model(a.checkpoint, device)
    for i in range(len(files)-4):
        batch = [cv2.imread(str(f)) for f in files[i:i+5]]
        mask = predict_frames(model, batch, a.size, a.scale, a.threshold, device)
        path = a.output_dir / (files[i+2].stem + ".png")
        if not cv2.imwrite(str(path), mask):
            raise IOError(f"Cannot write {path}")
    print(f"Saved {len(files)-4} center-frame predictions to {a.output_dir}")

if __name__ == "__main__":
    main()
