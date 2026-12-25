import os
import glob
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Cấu hình
ckpt_path = "/content/best_model_batch8_lr1e-4_ep50.pth"  # đổi path cho phù hợp
val_img_dir = "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/val/images" # đổi path cho phù hợp
val_mask_dir = "/content/drive/MyDrive/Polyp_segmentation/processed/Kvasir-SEG/val/masks" # đổi path cho phù hợp
image_size = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


infer_transform = A.Compose([
    A.Resize(image_size, image_size, mask_interpolation=cv2.INTER_NEAREST),
    ToTensorV2()
])


img_paths = sorted(glob.glob(os.path.join(val_img_dir, "*")))
mask_paths = sorted(glob.glob(os.path.join(val_mask_dir, "*")))

# Model
from model.u2net import U2NET
model = U2NET(3, 1).to(device)

ckpt = torch.load(ckpt_path, map_location=device)
print("Checkpoint keys:", list(ckpt.keys())[:10])

if isinstance(ckpt, dict) and "model_state" in ckpt:
    state = ckpt["model_state"]
elif isinstance(ckpt, dict) and "state_dict" in ckpt:
    state = ckpt["state_dict"]
else:
    state = ckpt

res = model.load_state_dict(state, strict=False)
print("Load state_dict result:", res)
model.eval()

# Hàm đánh giá
def calc_metrics(pred_bin, gt_bin):
    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    dice = (2 * inter) / (pred.sum() + gt.sum() + 1e-8)
    iou = inter / (np.logical_or(pred, gt).sum() + 1e-8)
    precision = inter / (pred.sum() + 1e-8)
    recall = inter / (gt.sum() + 1e-8)
    return dice, iou, precision, recall

# --- inference ---
dice_list, iou_list, p_list, r_list = [], [], [], []

with torch.no_grad():
    for idx, (img_path, mask_path) in enumerate(tqdm(zip(img_paths, mask_paths), total=len(img_paths))):
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        aug = infer_transform(image=img_rgb, mask=mask)
        img_t = aug["image"].unsqueeze(0).float().to(device)
        mask_t = aug["mask"]
        if torch.is_tensor(mask_t):
            gt_mask = (mask_t.cpu().numpy() > 0.5).astype(np.uint8)
        else:
            gt_mask = (mask_t > 127).astype(np.uint8)



        output = model(img_t)
        if isinstance(output, (list, tuple)):
            out_tensor = output[0]
        else:
            out_tensor = output

        out_cpu = out_tensor.detach().cpu()
        if out_cpu.min() < 0:
            pred = torch.sigmoid(out_tensor)
        else:
            pred = out_tensor

        pred_np = pred.squeeze().detach().cpu().numpy()
        pred_bin = (pred_np > 0.5).astype(np.uint8)

        d, iou, p, r = calc_metrics(pred_bin, gt_mask)
        dice_list.append(d)
        iou_list.append(iou)
        p_list.append(p)
        r_list.append(r)

        # in ra 10 sample
        if idx < 10:
            img_vis = img_rgb.copy()
            gt_vis = mask.copy()

            pred_vis = (pred_bin * 255).astype(np.uint8)

            overlay_gt = img_vis.copy()
            overlay_pred = img_vis.copy()
            overlay_gt[gt_vis > 127] = [0, 255, 0]     #mask thật xanh lá
            overlay_pred[pred_vis > 127] = [255, 0, 255]  #mask dự đoán - tím

            alpha = 0.4
            overlay_gt = cv2.addWeighted(img_vis, 1 - alpha, overlay_gt, alpha, 0)
            overlay_pred = cv2.addWeighted(img_vis, 1 - alpha, overlay_pred, alpha, 0)

            plt.figure(figsize=(18, 4))
            titles = [
                "Ảnh gốc",
                "Mask thật",
                "Mask dự đoán",
                "Overlay Mask thật",
                f"Overlay Mask dự đoán\nDice={d:.3f}, IoU={iou:.3f}"
            ]
            imgs = [img_vis, gt_vis, pred_vis, overlay_gt, overlay_pred]

            for i in range(5):
                plt.subplot(1, 5, i + 1)
                if i in [1, 2]:
                    plt.imshow(imgs[i], cmap='gray', vmin=0, vmax=255)
                else:
                    plt.imshow(imgs[i])
                plt.title(titles[i], fontsize=20)
                plt.axis('off')

            plt.tight_layout()
            plt.show()

# ===== tính trung bình =====
mean_dice = np.mean(dice_list)
mean_iou = np.mean(iou_list)
mean_p = np.mean(p_list)
mean_r = np.mean(r_list)

print("\n===== TRUNG BÌNH TRÊN TẬP =====")
print(f"Dice:      {mean_dice:.4f}")
print(f"IoU:       {mean_iou:.4f}")
print(f"Precision: {mean_p:.4f}")
print(f"Recall:    {mean_r:.4f}")


# Trung bình các metric
metrics = ['Dice', 'IoU', 'Precision', 'Recall']
values = [mean_dice, mean_iou, mean_p, mean_r]

plt.figure(figsize=(6,5))
plt.bar(metrics, values, color=['orange','blue','green','red'])
plt.ylim(0,1)
plt.title("Average Evaluation Metrics on Validation Set", fontsize=13)
for i, v in enumerate(values):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.show()


# Phân bố điểm từng ảnh
plt.figure(figsize=(7,5))
plt.boxplot([dice_list, iou_list, p_list, r_list],
            labels=['Dice','IoU','Precision','Recall'],
            patch_artist=True,
            boxprops=dict(facecolor='lightblue'))
plt.title('Distribution of Metrics across Validation Images', fontsize=13)
plt.ylabel('Score')
plt.grid(True, alpha=0.3)
plt.show()


# Mối tương quan giữa IoU và Dice
plt.figure(figsize=(6,6))
plt.scatter(iou_list, dice_list, alpha=0.6, color='purple')
plt.xlabel("IoU")
plt.ylabel("Dice")
plt.title("IoU vs Dice per Image", fontsize=13)
plt.grid(True, alpha=0.3)
plt.show()


# Phân bố điểm Dice
plt.figure(figsize=(6,4))
plt.hist(dice_list, bins=20, color='orange', edgecolor='black', alpha=0.7)
plt.title('Histogram of Dice Scores on Validation Set', fontsize=13)
plt.xlabel('Dice Score')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)
plt.show()
