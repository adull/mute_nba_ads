import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# config
@dataclass
class CFG:
    data_dir: str = "labeled_audio"
    sample_rate: int = 16000
    clip_seconds: float = 2.0
    n_mels: int = 64
    # 25ms @ 16k
    n_fft: int = 400
    # 10ms @ 16k
    hop_length: int = 160
    f_min: int = 50
    f_max: int = 8000
    batch_size: int = 64
    epochs: int = 12
    lr: float = 2e-3
    seed: int = 1337
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_path: str = "ad_game_cnn.pt"

LABEL_MAP = {"ad": 0, "game": 1}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# dataset
class AudioFolderDataset(Dataset):
    def __init__(self, items, cfg: CFG, train: bool):
        """
        items: list of (path, label_int)
        """
        self.items = items
        self.cfg = cfg
        self.train = train

        self.resampler_cache = {}
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=2.0,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power")

        self.target_len = int(cfg.sample_rate * cfg.clip_seconds)

    def _resample_if_needed(self, wav, sr):
        if sr == self.cfg.sample_rate:
            return wav
        key = (sr, self.cfg.sample_rate)
        if key not in self.resampler_cache:
            self.resampler_cache[key] = torchaudio.transforms.Resample(sr, self.cfg.sample_rate)
        return self.resampler_cache[key](wav)

    def _fix_length(self, wav):
        n = wav.shape[-1]
        if n == self.target_len:
            return wav
        if n > self.target_len:
            if self.train:
                start = random.randint(0, n - self.target_len)
            else:
                start = (n - self.target_len) // 2
            return wav[..., start:start + self.target_len]
        pad = self.target_len - n
        return F.pad(wav, (0, pad))

    def _augment(self, x):
        if not self.train:
            return x

        if random.random() < 0.5:
            x = torchaudio.transforms.FrequencyMasking(freq_mask_param=8)(x)
        if random.random() < 0.5:
            x = torchaudio.transforms.TimeMasking(time_mask_param=12)(x)

        if random.random() < 0.3:
            x = x + 0.01 * torch.randn_like(x)

        return x

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        wav = torch.from_numpy(audio).unsqueeze(0)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav = self._resample_if_needed(wav, sr)
        wav = self._fix_length(wav)

        m = self.mel(wav)
        x = self.db(m)

        x = (x - x.mean()) / (x.std() + 1e-5)

        x = self._augment(x)

        return x, torch.tensor(label, dtype=torch.long)

# model
class SmallAudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x).squeeze(-1)  # (B,)

# train
def gather_items(cfg: CFG):
    base = Path(cfg.data_dir)
    items = []
    for name, y in LABEL_MAP.items():
        for p in (base / name).glob("*.wav"):
            items.append((str(p), y))
    if not items:
        raise RuntimeError(f"No .wav found under {cfg.data_dir}/(ad|game)")
    return items

def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0
    bce = nn.BCEWithLogitsLoss()

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device).float()
        opt.zero_grad()
        logits = model(x)
        loss = bce(logits, y)
        loss.backward()
        opt.step()

        total_loss += loss.item() * x.size(0)
        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == y.long()).sum().item()
        n += x.size(0)

    return total_loss / n, correct / n

@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    n = 0
    bce = nn.BCEWithLogitsLoss()
    all_y = []
    all_p = []

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device)
        y_f = y.to(device).float()
        logits = model(x)
        loss = bce(logits, y_f)

        total_loss += loss.item() * x.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs > 0.5).astype(np.int64)

        correct += (preds == y.numpy()).sum()
        n += x.size(0)

        all_y.append(y.numpy())
        all_p.append(preds)

    all_y = np.concatenate(all_y)
    all_p = np.concatenate(all_p)
    return total_loss / n, correct / n, all_y, all_p

def main():
    cfg = CFG()
    set_seed(cfg.seed)

    items = gather_items(cfg)
    paths = [p for p, _ in items]
    labels = [y for _, y in items]

    train_idx, val_idx = train_test_split(
        np.arange(len(items)),
        test_size=0.2,
        random_state=cfg.seed,
        stratify=labels
    )
    train_items = [items[i] for i in train_idx]
    val_items = [items[i] for i in val_idx]

    train_ds = AudioFolderDataset(train_items, cfg, train=True)
    val_ds = AudioFolderDataset(val_items, cfg, train=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = SmallAudioCNN().to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best_val = 0.0
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, cfg.device)
        va_loss, va_acc, y_true, y_pred = eval_one_epoch(model, val_loader, cfg.device)

        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")

        if va_acc > best_val:
            best_val = va_acc
            torch.save({
                "model_state": model.state_dict(),
                "cfg": cfg.__dict__,
                "label_map": LABEL_MAP,
            }, cfg.out_path)
            print(f"  -> saved best to {cfg.out_path}")

    print("\nValidation report (best checkpoint may be earlier; this is final epoch):")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=["ad", "game"]))

if __name__ == "__main__":
    main()
