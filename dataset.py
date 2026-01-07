import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from torchvision import transforms as T
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

#---------------------------------------------------------------------------------------------------------------------------------------
#(Video path, Label path)
#---------------------------------------------------------------------------------------------------------------------------------------

def build_pairs_from_dirs(video_dir, label_dir, strict=True):
    video_dir = Path(video_dir)
    label_dir = Path(label_dir)

    videos = sorted(video_dir.glob("*.mp4"))
    pairs, missing = [], []

    for vf in videos:
        candidates = [
            label_dir / f"{vf.stem}.npy",
            label_dir / f"{vf.stem}_Manual_vector.npy",
        ]

        stem2 = vf.stem.replace("_Cut_rgb_h264", "").replace("_rgb_h264", "")
        if stem2 != vf.stem:
            candidates += [
                label_dir / f"{stem2}.npy",
                label_dir / f"{stem2}_Manual_vector.npy",
            ]

        lf = next((c for c in candidates if c.exists()), None)

        if lf is None:
            missing.append(vf.name)
            if strict: 
                raise FileNotFoundError(f"Missing label for video: {vf}")
            continue

        pairs.append((vf, lf))

    if not pairs:
        raise RuntimeError(f"No valid (video,label) pairs found in {video_dir} and {label_dir}")

    if missing:
        print(f"[WARN] labels missing for {len(missing)} videos (showing up to 10): {missing[:10]}")

    return pairs


#---------------------------------------------------------------------------------------------------------------------------------------
#  Dataset processing by window
#---------------------------------------------------------------------------------------------------------------------------------------

class CacaWindowDataset(Dataset):
    def __init__(self, pairs, seq_len=32, stride=16, resize=(224, 224),
                 is_train=True, adversarial_noise=True, noise_std=0.01, noise_prob=0.3):

        self.pairs = pairs
        self.seq_len = seq_len
        self.stride = stride
        self.resize = resize
        self.is_train = is_train

        self.adversarial_noise = adversarial_noise and is_train
        self.noise_std = noise_std
        self.noise_prob = noise_prob

        # augmentation / preprocessing
        if is_train:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=90),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.Resize(resize), 
                T.ToTensor(),
                T.Normalize(mean=[0.485] * 3, std=[0.229] * 3)
            ])
        else:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize(resize),
                T.ToTensor(),
                T.Normalize(mean=[0.485] * 3, std=[0.229] * 3)
            ])

        # Create a global index: (vid_idx, start, end) 
        self.index = []
        self.labels_cache = []  # Video-level Label Caching

        for vid_idx, (vp, lp) in enumerate(self.pairs):
            labels = torch.from_numpy(np.load(lp)).float()
            self.labels_cache.append(labels)

            num_frames = len(labels)
            for start in range(0, num_frames - self.seq_len + 1, self.stride):
                self.index.append((vid_idx, start, start + self.seq_len))

    def __len__(self):
        return len(self.index) 

    def __getitem__(self, idx):

        #Deterministic
        vid_idx, start, end = self.index[idx]
        video_path, _ = self.pairs[vid_idx]

        labels = self.labels_cache[vid_idx][start:end]          # [T]
        frames = self._read_frames(video_path, start, end)      # [T, C, H, W]

        #Stochastic
        if self.adversarial_noise:
            frames = self._add_adversarial_noise(frames)
            frames = self._add_temporal_adversarial_noise(frames)
            frames = self._add_spatial_adversarial_noise(frames)

        return frames, labels, vid_idx, start

    def _read_frames(self, video_path, start_idx, end_idx):
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        frames = []
        for _ in range(end_idx - start_idx):
            ret, frame = cap.read()
            if not ret:
                cap.release()
                raise RuntimeError(f"Frame read failed: {video_path}, start={start_idx}")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_rgb = cv2.merge([gray, gray, gray])
            frames.append(self.transform(gray_rgb))

        cap.release()
        return torch.stack(frames)  # [T, C, H, W]

    # --- Noise functions (train only) ---
    def _add_adversarial_noise(self, frames):
        if np.random.random() > self.noise_prob:
            return frames

        noise_type = np.random.choice(['gaussian', 'uniform', 'speckle'])
        if noise_type == 'gaussian':
            frames = frames + torch.randn_like(frames) * self.noise_std
        elif noise_type == 'uniform':
            frames = frames + (torch.rand_like(frames) - 0.5) * 2 * self.noise_std
        elif noise_type == 'speckle':
            noise = torch.randn_like(frames) * self.noise_std
            frames = frames + frames * noise

        return torch.clamp(frames, -3, 3)

    def _add_temporal_adversarial_noise(self, frames):
        if np.random.random() > 0.2:
            return frames
        temporal_noise_std = self.noise_std * 0.5
        for i in range(1, frames.shape[0]):
            frames[i] += torch.randn_like(frames[i]) * temporal_noise_std
        return torch.clamp(frames, -3, 3)

    def _add_spatial_adversarial_noise(self, frames):
        if np.random.random() > 0.15:
            return frames
        seq_len, channels, height, width = frames.shape
        num_frames_to_noise = max(1, seq_len // 4)
        frame_indices = np.random.choice(seq_len, num_frames_to_noise, replace=False)

        for frame_idx in frame_indices:
            region_size = min(height, width) // 8
            start_h = np.random.randint(0, height - region_size)
            start_w = np.random.randint(0, width - region_size)
            noise = torch.randn(channels, region_size, region_size) * (self.noise_std * 2)
            frames[frame_idx, :, start_h:start_h + region_size, start_w:start_w + region_size] += noise

        return torch.clamp(frames, -3, 3)


#---------------------------------------------------------------------------------------------------------------------------------------
# train/val split + test Loader
#---------------------------------------------------------------------------------------------------------------------------------------

def make_loaders(trainval_dir, test_dir,
                 batch_size=16, num_workers=4,
                 val_ratio=0.3, seed=42,
                 seq_len=32, stride=28, resize=(224, 224),
                 noise_std=0.01, noise_prob=0.3):

    # train/val: Data Preparation & Splitting
    trainval_pairs = build_pairs_from_dirs(trainval_dir)
    train_pairs, val_pairs = train_test_split(
        trainval_pairs, test_size=val_ratio, random_state=seed, shuffle=True
    )

    # test: no splitting
    test_pairs = build_pairs_from_dirs(test_dir)

    train_ds = CacaWindowDataset(train_pairs, seq_len=seq_len, stride=stride, resize=resize,
                                 is_train=True, adversarial_noise=True,
                                 noise_std=noise_std, noise_prob=noise_prob)

    val_ds = CacaWindowDataset(val_pairs, seq_len=seq_len, stride=stride, resize=resize,
                               is_train=False, adversarial_noise=False)

    test_ds = CacaWindowDataset(test_pairs, seq_len=seq_len, stride=stride, resize=resize,
                                is_train=False, adversarial_noise=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader
