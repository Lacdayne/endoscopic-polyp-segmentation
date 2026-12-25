# ==========================
# U²-Net Polyp Segmentation
# Huấn luyện từ đầu + đánh giá
# ==========================
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
import cv2
import json
from model.u2net import U2NET  # import model

# =====================
# 1. Dataset Loader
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
transform = transforms.Compose([
    transforms.ToTensor()
])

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

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)

# =====================
# 3. Model setup
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = U2NET(3, 1).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# =====================
# 4. Training loop
# =====================
num_epochs = 30
train_losses, val_losses = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)[0]
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)[0]
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    print(f"Epoch [{epoch+1}/{num_epochs}]  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# =====================
# 5. Save model & plot
# =====================
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/u2net_polyp.pth")

plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("results/loss_curve.png")
plt.close()

print("\nTraining done. Model saved at: results/u2net_polyp.pth")

# =====================
# 6. Evaluation (on val set)
# =====================
print("\nEvaluating model on validation set...")

model.eval()
preds, gts = [], []

with torch.no_grad():
    for imgs, masks in tqdm(val_loader, desc="Evaluating"):
        imgs = imgs.to(device)
        outputs = torch.sigmoid(model(imgs)[0])
        preds.append(outputs.cpu().numpy().flatten())
        gts.append(masks.numpy().flatten())

# Gộp tất cả batch lại thành 1 mảng lớn
preds = np.concatenate(preds)
gts = np.concatenate(gts)


threshold = 0.5
binary_preds = (preds > threshold).astype(np.uint8)
binary_gts = (gts > 0.5).astype(np.uint8)   # ép ground truth về nhị phân 0/1

# ==========================
# Tính metrics
# ==========================
acc = accuracy_score(binary_gts, binary_preds)
f1 = f1_score(binary_gts, binary_preds)
auc = roc_auc_score(binary_gts, preds)
cm = confusion_matrix(binary_gts, binary_preds)


# =====================
# 7. Save metrics
# =====================
metrics = {
    "Accuracy": float(acc),
    "F1-Score": float(f1),
    "AUC": float(auc)
}

with open("results/metrics.txt", "w") as f:
    f.write(json.dumps(metrics, indent=4))

plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (Validation)")
plt.savefig("results/confusion_matrix.png")
plt.close()

print("\nEvaluation done!")
print(json.dumps(metrics, indent=4))

