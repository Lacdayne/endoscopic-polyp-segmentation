# file: train.py
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from src.unet_convlstm import UNetConvLSTM
from src.dataset_seq import SequenceSegDataset
from src.losses import BCE_DICE
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm


def train_loop():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Siêu tham số ---
    seq_len = 5
    base_ch = 32
    batch_size = 4
    lr = 1e-4
    num_epochs = 40
    save_every = 5
    num_workers = min(8, os.cpu_count() // 2)
    accumulation_steps = 2

    # --- Model ---
    model = UNetConvLSTM(in_ch=3, out_ch=1, base_ch=base_ch, seq_len=seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    scaler = GradScaler()
    criterion = BCE_DICE(bce_weight=0.5)

    # --- Đường dẫn dữ liệu ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.normpath(os.path.join(base_dir, "../data"))
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    train_frames = os.path.join(data_root, "train/frames")
    train_masks = os.path.join(data_root, "train/masks")
    val_frames = os.path.join(data_root, "val/frames")
    val_masks = os.path.join(data_root, "val/masks")

    print(f"Train frames: {train_frames} | Exists: {os.path.exists(train_frames)}")
    print(f"Val frames  : {val_frames} | Exists: {os.path.exists(val_frames)}")

    # --- Augment ---
    train_transform = A.Compose([
        A.Resize(320, 320),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ToTensorV2()
    ], additional_targets={'mask': 'mask'})

    val_transform = A.Compose([
        A.Resize(320, 320),
        ToTensorV2()
    ], additional_targets={'mask': 'mask'})

    # --- Dataset ---
    train_ds = SequenceSegDataset(train_frames, train_masks, seq_len=seq_len, transform=train_transform)
    val_ds   = SequenceSegDataset(val_frames, val_masks, seq_len=seq_len, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Batch size: {batch_size}")

    # --- Resume nếu có checkpoint ---
    latest_ckpt = os.path.join(ckpt_dir, "latest.pth")
    start_epoch, best_val_loss = 1, float('inf')
    if os.path.exists(latest_ckpt):
        print(f"Resume from {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        start_epoch = ckpt['epoch'] + 1

    # --- Huấn luyện ---
    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", unit="batch")
        optimizer.zero_grad()

        for i, (seq, mask) in enumerate(loop):
            seq, mask = seq.to(device), mask.to(device)
            if seq.ndim == 5:
                seq = seq.permute(1, 0, 2, 3, 4).contiguous()

            with autocast(dtype=torch.float16):
                with autocast(dtype=torch.float16):
                    seq = seq.float()  # thêm dòng này
                    pred = model(seq)
                loss = criterion(pred, mask) / accumulation_steps
                if torch.isnan(loss) or loss.item() < 0:
                    print(f"Warning: unexpected loss value = {loss.item():.4f}")


            scaler.scale(loss).backward()
            if (i + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * accumulation_steps
            loop.set_postfix(loss=epoch_loss / (i + 1))

        avg_loss = epoch_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seq, mask in val_loader:
                seq, mask = seq.to(device), mask.to(device)
                if seq.ndim == 5:
                    seq = seq.permute(1, 0, 2, 3, 4).contiguous()
                with autocast(dtype=torch.float16):
                    pred = model(seq)
                    loss = criterion(pred, mask)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        scheduler.step()
        print(f"[OKE] Epoch {epoch}: train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}, LR={scheduler.get_last_lr()[0]:.6f}")

        # --- Lưu checkpoint ---
        ckpt = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_val_loss': best_val_loss
        }
        torch.save(ckpt, os.path.join(ckpt_dir, "latest.pth"))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, os.path.join(ckpt_dir, f"best_epoch_{epoch}.pth"))
            print(f"Saved best model: best_epoch_{epoch}.pth")

        if epoch % save_every == 0:
            torch.save(ckpt, os.path.join(ckpt_dir, f"epoch_{epoch}.pth"))
            print(f"Saved periodic checkpoint: epoch_{epoch}.pth")

    print("Training completed!")


if __name__ == "__main__":
    train_loop()

# venv/Scripts/activate

# python -m src.train