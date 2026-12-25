# file: dataset_seq.py
import os, glob
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_images(path):
    exts = ('*.png', '*.jpg', '*.jpeg')
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(path, e)))
    return sorted(files)


class SequenceSegDataset(Dataset):
    def __init__(self, frames_root, masks_root, seq_len=5, transform=None, temporal_aug_prob=0.3):
        self.seq_len = seq_len
        self.half = seq_len // 2
        self.transform = transform
        self.samples = []
        self.frames_root = frames_root
        self.masks_root = masks_root

        videos = [d for d in os.listdir(frames_root) if os.path.isdir(os.path.join(frames_root, d))]
        print(f"Found {len(videos)} videos under frames")

        for vid in videos:
            frames = get_images(os.path.join(frames_root, vid))
            n = len(frames)
            print(f"  - {vid}: {n} frames")
            for mid in range(self.half, n - self.half):
                self.samples.append((vid, mid))

        print(f"Total samples loaded: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid, mid = self.samples[idx]
        frame_paths = get_images(os.path.join(self.frames_root, vid))
        mask_paths = get_images(os.path.join(self.masks_root, vid))

        seq_frames = []
        for i in range(mid - self.half, mid + self.half + 1):
            img = np.array(Image.open(frame_paths[i]).convert('RGB'))
            seq_frames.append(img)

        mask = np.array(Image.open(mask_paths[mid]).convert('L'))

        if self.transform:
            # Đảm bảo augment đồng bộ cho cả chuỗi
            seed = np.random.randint(2147483647)
            aug_frames = []
            for f in seq_frames:
                np.random.seed(seed)
                augmented = self.transform(image=f, mask=mask)
                aug_frames.append(augmented['image'])
                aug_mask = augmented['mask']
        else:
            aug_frames = [torch.from_numpy(f).permute(2, 0, 1).float() / 255.0 for f in seq_frames]
            aug_mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0

        # Nếu transform có ToTensorV2 thì ảnh đã là Tensor rồi
        if isinstance(aug_frames[0], np.ndarray):
            seq_tensors = [torch.from_numpy(f).permute(2, 0, 1).float() / 255.0 for f in aug_frames]
            mask_tensor = torch.from_numpy(aug_mask).unsqueeze(0).float() / 255.0
        else:
            seq_tensors = aug_frames
            mask_tensor = aug_mask.unsqueeze(0) if aug_mask.ndim == 2 else aug_mask

        # Stack sequence và đảm bảo float32
        seq_tensor = torch.stack(seq_tensors).float()  # (T, C, H, W)
        mask_tensor = mask_tensor.float()

        # Gán seq = seq_tensor trước khi return
        seq = seq_tensor
        return seq, mask_tensor

