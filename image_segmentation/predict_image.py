"""New inference entry point using existing U2NET checkpoints; no retraining."""
import argparse
from pathlib import Path
import cv2
import torch
from model.u2net import U2NET

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--scale", choices=["raw255", "unit"], default="raw255")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.size < 64 or not 0 <= a.threshold <= 1:
        p.error("size must be at least 64; threshold must be between 0 and 1")
    if a.output.exists() or a.output.resolve() == a.image.resolve():
        p.error("Choose a new output file.")
    device = torch.device(a.device)
    state = torch.load(a.checkpoint, map_location=device, weights_only=True)
    for key in ("model", "model_state", "model_state_dict", "state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    model = U2NET(3, 1).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    frame = cv2.imread(str(a.image))
    if frame is None:
        p.error("Cannot read image.")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (a.size, a.size))
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device)
    if a.scale == "unit":
        x = x / 255.0
    with torch.inference_mode():
        prob = model(x)[0][0, 0]
    if not torch.isfinite(prob).all():
        raise ValueError("Non-finite output")
    mask = (prob.cpu().numpy() >= a.threshold).astype("uint8") * 255
    mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(a.output), mask):
        raise IOError(f"Cannot write {a.output}")
    print(f"Saved mask to {a.output}")

if __name__ == "__main__":
    main()
