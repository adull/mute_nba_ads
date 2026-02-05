import os
import sys
import time
import queue
import threading
import subprocess
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn
import torch.nn.functional as F

from set_audio import mute_system_audio, unmute_system_audio
from choose_input import choose_input_device, pick_channels

# config
@dataclass
class CFG:
    sample_rate: int = 16000
    chunk_seconds: float = 2.0

    n_mels: int = 64
    n_fft: int = 400          # 25ms @ 16k
    hop_length: int = 160     # 10ms @ 16k
    f_min: int = 50
    f_max: int = 8000

    block_seconds: float = 0.05
    predict_every: float = 2.0
    threshold: float = 0.5

    ema_alpha: float = 0.25

CFG = CFG()

CKPT_PATH = "ad_game_cnn.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model 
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
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)

def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)

def build_mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freqs)

    m_min = hz_to_mel(np.array([f_min]))[0]
    m_max = hz_to_mel(np.array([f_max]))[0]
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = mel_to_hz(m_pts)

    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = min(left + 1, n_freqs - 1)
        if right == center:
            right = min(center + 1, n_freqs - 1)

        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)

    return torch.from_numpy(fb)

MEL_FB = build_mel_filterbank(
    sr=CFG.sample_rate,
    n_fft=CFG.n_fft,
    n_mels=CFG.n_mels,
    f_min=CFG.f_min,
    f_max=CFG.f_max,
).to(DEVICE)

WINDOW = torch.hann_window(CFG.n_fft, device=DEVICE)

def wav_to_logmel(wav: np.ndarray) -> torch.Tensor:
    """
    wav: float32 numpy array shape (N,), at CFG.sample_rate
    returns: torch tensor shape (1, 1, n_mels, time)
    """
    x = torch.from_numpy(wav.astype(np.float32)).to(DEVICE)

    stft = torch.stft(
        x,
        n_fft=CFG.n_fft,
        hop_length=CFG.hop_length,
        win_length=CFG.n_fft,
        window=WINDOW,
        center=False,
        return_complex=True,
    )
    power = (stft.abs() ** 2)

    mel = MEL_FB @ power
    logmel = torch.log(mel + 1e-10)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-5)

    return logmel.unsqueeze(0).unsqueeze(0)

# capture
audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    audio_q.put(indata[:, 0].astype(np.float32).copy())

class RingBuffer:
    def __init__(self, max_samples: int):
        self.max_samples = max_samples
        self.buf = np.zeros((max_samples,), dtype=np.float32)
        self.write_pos = 0
        self.filled = 0
        self.lock = threading.Lock()

    def push(self, x: np.ndarray):
        x = x.reshape(-1)
        n = len(x)
        with self.lock:
            if n >= self.max_samples:
                self.buf[:] = x[-self.max_samples:]
                self.write_pos = 0
                self.filled = self.max_samples
                return
            end = self.write_pos + n
            if end <= self.max_samples:
                self.buf[self.write_pos:end] = x
            else:
                first = self.max_samples - self.write_pos
                self.buf[self.write_pos:] = x[:first]
                self.buf[: end - self.max_samples] = x[first:]
            self.write_pos = (self.write_pos + n) % self.max_samples
            self.filled = min(self.max_samples, self.filled + n)

    def get_last(self, n_samples: int) -> np.ndarray:
        with self.lock:
            n = min(n_samples, self.filled)
            start = (self.write_pos - n) % self.max_samples
            if start < self.write_pos:
                return self.buf[start:self.write_pos].copy()
            return np.concatenate([self.buf[start:], self.buf[:self.write_pos]]).copy()

def load_model():
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model = SmallAudioCNN().to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

def list_input_devices():
    devices = sd.query_devices()
    print("\nAvailable input devices:")
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            print(
                f"[{i}] {d['name']} "
                f"(inputs={d['max_input_channels']}, "
                f"default_samplerate={d['default_samplerate']})"
            )
    print()



def main():
    _last_label = None
    input_device, dev_info = choose_input_device()
    channels = pick_channels(dev_info, preferred=2)

    print(f"Selected device index: {input_device}")
    print(f"Selected device name:  {dev_info['name']}")
    print(f"Using channels:        {channels}")    
    if not os.path.exists(CKPT_PATH):
        print(f"Missing checkpoint: {CKPT_PATH}")
        sys.exit(1)

    model = load_model()
    needed = int(CFG.chunk_seconds * CFG.sample_rate)
    ring = RingBuffer(max_samples=int(10 * CFG.sample_rate))

    print(f"Device: {DEVICE}")
    print(f"Listening @ {CFG.sample_rate}Hz, chunk={CFG.chunk_seconds}s, predict_every={CFG.predict_every}s")
    print("Ctrl+C to stop.\n")

    ema = None
    last_pred_time = 0.0

    # input_device = 1

    with sd.InputStream(
        device=input_device,
        samplerate=CFG.sample_rate,
        channels=channels,
        dtype="float32",
        callback=audio_callback,
        blocksize=int(CFG.block_seconds * CFG.sample_rate),
    ):
        try:
            while True:
                # drain 
                try:
                    block = audio_q.get(timeout=0.1)
                    ring.push(block)
                except queue.Empty:
                    pass

                now = time.time()
                if now - last_pred_time < CFG.predict_every:
                    continue
                last_pred_time = now

                clip = ring.get_last(needed)
                if len(clip) < needed:
                    continue

                feats = wav_to_logmel(clip)

                with torch.no_grad():
                    logit = model(feats)
                    p_game = torch.sigmoid(logit).item()

                if ema is None:
                    ema = p_game
                else:
                    ema = CFG.ema_alpha * p_game + (1 - CFG.ema_alpha) * ema

                label = "GAME" if ema >= CFG.threshold else "AD"

                if label != _last_label:
                    print("CHANGED!")
                    _last_label = label

                    if label == "AD":
                        mute_system_audio(remember_previous=True)
                    else:
                        unmute_system_audio(restore_previous=True, fallback_volume=50)
                print(f"{label:4}  p_game={p_game:.3f}  ema={ema:.3f}")

        except KeyboardInterrupt:
            print("\nStopping...")

if __name__ == "__main__":
    main()

