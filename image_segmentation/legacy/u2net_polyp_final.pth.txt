# =========================================
# U2NET Polyp Segmentation - Full Training + Metrics
# =========================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from tqdm import tqdm
import numpy as np
import json
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

from model.u2net import U2NET  # import model

# =====================
# 1. Dataset
# =====================
class PolypDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.transform:
            image = self.transform(image)
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0) / 255.0

        return image, mask

# =====================
# 2. DataLoader
# =====================
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = PolypDataset(
    "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/train/images",
    "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/train/masks",
    transform
)
val_dataset = PolypDataset(
    "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/val/images",
    "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/val/masks",
    transform
)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)

# =====================
# 3. Model setup
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = U2NET(3, 1).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =====================
# 4. Training configuration
# =====================
num_epochs = 100
save_dir = "results"
os.makedirs(save_dir, exist_ok=True)
save_freq = 10  # Lưu checkpoint mỗi 10 epoch
checkpoint_path = os.path.join(save_dir, "checkpoint.pth")
log_file_txt = os.path.join(save_dir, "training_log.txt")

# =====================
# 5. Resume training if checkpoint exists
# =====================
start_epoch = 0
train_losses, val_losses = [], []

if os.path.exists(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    start_epoch = ckpt["epoch"] + 1
    train_losses = ckpt.get("train_losses", [])
    val_losses = ckpt.get("val_losses", [])
    print(f"Resuming training from epoch {start_epoch}")
else:
    print("No checkpoint found, starting from scratch.")

# =====================
# 6. Training loop
# =====================
for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0

    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)[0]  # chỉ dùng d0
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss = 0.0
    preds, gts = [], []

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = torch.sigmoid(model(imgs)[0])
            loss = criterion(outputs, masks)
            val_loss += loss.item()

            preds.append(outputs.cpu().numpy().flatten())
            gts.append(masks.cpu().numpy().flatten())

    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    # Metrics
    preds_arr = np.concatenate(preds)
    gts_arr = np.concatenate(gts)
    binary_preds = (preds_arr > 0.5).astype(np.uint8)
    binary_gts = (gts_arr > 0.5).astype(np.uint8)

    acc = accuracy_score(binary_gts, binary_preds)
    f1 = f1_score(binary_gts, binary_preds)
    auc = roc_auc_score(binary_gts, preds_arr)
    cm = confusion_matrix(binary_gts, binary_preds)

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
          f"Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    # =====================
    # 7. Save periodic checkpoint
    # =====================
    if (epoch + 1) % save_freq == 0 or (epoch + 1) == num_epochs:
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved at epoch {epoch+1}")

    # =====================
    # 8. Update training log TXT
    # =====================
    log_file_txt = os.path.join(save_dir, "training_log.txt")

    # Ghi header nếu file chưa tồn tại
    if epoch == start_epoch and not os.path.exists(log_file_txt):
        with open(log_file_txt, "w") as f:
            f.write("Epoch, Train Loss, Val Loss, Accuracy, F1, AUC\n")

    # Append dữ liệu mỗi epoch
    with open(log_file_txt, "a") as f:
        f.write(f"{epoch+1}, {train_loss:.4f}, {val_loss:.4f}, "
                f"{acc:.4f}, {f1:.4f}, {auc:.4f}\n")

# =====================
# 9. Save final model
# =====================
torch.save(model.state_dict(), os.path.join(save_dir, "u2net_polyp_final.pth"))
print("\nTraining completed. Model saved at:", os.path.join(save_dir, "u2net_polyp_final.pth"))

# =====================
# 10. Plot Loss Curve
# =====================
plt.figure(figsize=(6,4))
plt.plot(range(1,len(train_losses)+1), train_losses, label="Train Loss")
plt.plot(range(1,len(val_losses)+1), val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.savefig(os.path.join(save_dir, "loss_curve_optimal.png"))
plt.show()

# =====================
# 11. Plot Confusion Matrix
# =====================
plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (Validation)")
plt.savefig(os.path.join(save_dir, "confusion_matrix_optimal.png"))
plt.show()
