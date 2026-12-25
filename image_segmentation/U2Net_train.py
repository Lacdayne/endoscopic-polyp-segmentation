import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from tqdm import tqdm
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from albumentations import (
    HorizontalFlip, VerticalFlip, RandomRotate90,
    RandomBrightnessContrast, Compose, GaussNoise, ElasticTransform
)
from albumentations.pytorch import ToTensorV2
from model.u2net import U2NET


# Dataset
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
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        else:
            image = transforms.ToTensor()(image)
            mask = torch.tensor(mask, dtype=torch.float32)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        mask = mask.float() / 255.0
        image = image.float()
        return image, mask



# Tăng cường dữ liệu
train_transform = Compose([
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.3),
    RandomRotate90(p=0.3),
    RandomBrightnessContrast(0.1, 0.1, p=0.4),
    GaussNoise(p=0.1),
    ElasticTransform(p=0.1),
    ToTensorV2()
], additional_targets={"mask": "mask"})

val_transform = Compose([
    ToTensorV2()
])

train_dataset = PolypDataset(
    "/kaggle/input/dataset/Kvasir-SEG/Kvasir-SEG/train/images", # thay đổi theo chỗ lưu data
    "/kaggle/input/dataset/Kvasir-SEG/Kvasir-SEG/train/masks", # thay đổi theo chỗ lưu data
    transform=train_transform
)
val_dataset = PolypDataset(
    "/kaggle/input/dataset/Kvasir-SEG/Kvasir-SEG/val/images", # thay đổi theo chỗ lưu data
    "/kaggle/input/dataset/Kvasir-SEG/Kvasir-SEG/val/masks", # thay đổi theo chỗ lưu data
    transform=val_transform
)

batch_size = 8
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

# Khởi tạo model + các hàm loss
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = U2NET(3, 1).to(device)


def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)



def focal_loss(pred, target, alpha=0.8, gamma=2.0):
    pred = torch.sigmoid(pred)
    pt = pred * target + (1 - pred) * (1 - target)
    loss = -((alpha * target + (1 - alpha) * (1 - target)) *
             ((1 - pt) ** gamma) * torch.log(pt + 1e-6))
    return loss.mean()


def focal_dice_loss(pred, target):
    return focal_loss(pred, target) + dice_loss(pred, target)


def dice_coef(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


bce = nn.BCEWithLogitsLoss()


def bce_dice_loss(pred, target):
    return bce(pred, target) + dice_loss(pred, target)


optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)


# Cấu hình train + checkpoint
num_epochs = 100
save_prefix = f"batch{batch_size}_lr1e-4_ep{num_epochs}_main"
save_dir = os.path.join("results", save_prefix)
os.makedirs(save_dir, exist_ok=True)

checkpoint_path = os.path.join(save_dir, f"checkpoint_{save_prefix}.pth")
best_model_path = os.path.join(save_dir, f"best_model_{save_prefix}.pth")
log_file_csv = os.path.join(save_dir, f"training_log_{save_prefix}.csv")

start_epoch = 0
train_losses, val_losses = [], []
best_val_loss = float('inf')
early_stop_patience = 20
early_stop_counter = 0

if os.path.exists(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    start_epoch = ckpt["epoch"] + 1
    train_losses = ckpt.get("train_losses", [])
    val_losses = ckpt.get("val_losses", [])
    best_val_loss = min(val_losses) if len(val_losses) > 0 else float('inf')
    print(f"Resuming from epoch {start_epoch}, best val_loss so far = {best_val_loss:.4f}")



#--- Train ---
def remove_small_objects(mask, min_size=100):
    mask = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_size:
            mask[labels == i] = 0
    return mask


for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0

    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)[0]
        # loss = focal_dice_loss(outputs, masks)
        loss = bce_dice_loss(outputs, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # --- Validation ---
    model.eval()
    val_loss = 0.0
    preds, gts = [], []

    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)[0]
            # val_loss += focal_dice_loss(outputs, masks).item()
            val_loss += bce_dice_loss(outputs, masks).item()
            probs = torch.sigmoid(outputs).cpu().numpy()
            masks_np = masks.cpu().numpy()

            for b in range(probs.shape[0]):
                pred_mask = (probs[b, 0] > 0.55).astype(np.uint8)
                pred_mask = remove_small_objects(pred_mask, min_size=100)
                gt_mask = (masks_np[b, 0] > 0.5).astype(np.uint8)
                preds.append(pred_mask.flatten())
                gts.append(gt_mask.flatten())

    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    scheduler.step(val_loss)

    preds_arr = np.concatenate(preds)
    gts_arr = np.concatenate(gts)
    binary_preds = (preds_arr > 0.55).astype(np.uint8)
    binary_gts = (gts_arr > 0.5).astype(np.uint8)

    f1 = f1_score(binary_gts, binary_preds)
    auc = roc_auc_score(binary_gts, preds_arr)
    cm = confusion_matrix(binary_gts, binary_preds)
    dice_val = dice_coef(torch.tensor(preds_arr), torch.tensor(gts_arr))

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | F1: {f1:.4f} | Dice: {dice_val:.4f} | AUC: {auc:.4f}")

    # ModelCheckpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"Mô hình được cải tiến! Đã lưu mô hình tốt nhất với val_loss = {best_val_loss:.4f}")
        early_stop_counter = 0
    else:
        early_stop_counter += 1
        print(f"Không có sự cải thiện cho {early_stop_counter}/{early_stop_patience} epochs")

    # EarlyStopping
    if early_stop_counter >= early_stop_patience:
        print(f"Early stopping được kích hoạt tại epoch {epoch + 1}")
        break

    # Checkpoint
    if (epoch + 1) % 10 == 0 or (epoch + 1) == num_epochs:
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses
        }, checkpoint_path)

    # Ghi log
    if epoch == start_epoch and not os.path.exists(log_file_csv):
        with open(log_file_csv, "w") as f:
            f.write("Epoch,Train Loss,Val Loss,F1,Dice,AUC\n")
    with open(log_file_csv, "a") as f:
        f.write(f"{epoch + 1},{train_loss:.4f},{val_loss:.4f},{f1:.4f},{dice_val:.4f},{auc:.4f}\n")


# 6. Lưu model cuối
final_model_path = os.path.join(save_dir, f"u2net_polyp_{save_prefix}.pth")
torch.save(model.state_dict(), final_model_path)

# Loss curve
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.savefig(os.path.join(save_dir, f"loss_curve_{save_prefix}.png"))
plt.show()

# confusion matrix
cm_percent = cm.astype('float') / cm.sum(axis=0, keepdims=True) * 100  # chuẩn hóa theo cột

plt.figure(figsize=(4, 4))
sns.heatmap(cm_percent, annot=True, fmt=".1f", cmap="Blues", cbar_kws={'label': 'Percentage (%)'})
plt.title("Confusion Matrix (Validation) - Column Normalized (%)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, f"confusion_matrix_{save_prefix}_percent_col.png"))
plt.show()