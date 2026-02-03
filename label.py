import os
import sys
import queue
import threading
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

# config
SAMPLE_RATE = 16000
INPUT_DEVICE = 1
CHANNELS = 2

CHUNK_SECONDS = 2.0                 
BLOCK_SECONDS = 0.05                
OUT_DIR = "labeled_audio"

LABELS = {
    "g": "game",
    "a": "ad",
    "u": "unknown",                 
}

WRITE_UNKNOWN = True

os.makedirs(OUT_DIR, exist_ok=True)


# shared state
current_label_lock = threading.Lock()
current_label = "unknown"

def set_label(new_label: str):
    global current_label
    with current_label_lock:
        current_label = new_label

def get_label() -> str:
    with current_label_lock:
        return current_label

audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    x = indata.mean(axis=1).astype(np.float32)
    audio_q.put(x)

def save_chunk(label: str, chunk: np.ndarray):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    label_dir = os.path.join(OUT_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    path = os.path.join(label_dir, f"{ts}_{label}.wav")
    sf.write(path, chunk, SAMPLE_RATE, subtype="PCM_16")
    return path

def writer_loop(stop_event: threading.Event):
    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE)
    buf = np.zeros((0,), dtype=np.float32)

    while not stop_event.is_set():
        try:
            block = audio_q.get(timeout=0.1)
        except queue.Empty:
            continue

        buf = np.concatenate([buf, block])

        while len(buf) >= chunk_samples:
            chunk = buf[:chunk_samples]
            buf = buf[chunk_samples:]

            label = get_label()
            if label == "unknown" and not WRITE_UNKNOWN:
                continue

            path = save_chunk(label, chunk)
            print(f"[wrote] {label}: {path}")

def print_instructions():
    print("\nToggle labeling tool")
    print("--------------------")
    print(f"Audio: {SAMPLE_RATE} Hz | chunk={CHUNK_SECONDS}s")
    print("Press a key then Enter to set the CURRENT label:")
    print("  g  -> game")
    print("  a  -> ad")
    print("  u  -> unknown (won't write chunks unless WRITE_UNKNOWN=True)")
    print("  q  -> quit")
    print("\nIt will keep writing 2-second files automatically under the active label.\n")

def input_loop(stop_event: threading.Event):
    print_instructions()
    while not stop_event.is_set():
        try:
            key = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            key = "q"

        if key == "q":
            stop_event.set()
            break
        if key in LABELS:
            set_label(LABELS[key])
            print(f"[label] now labeling as: {LABELS[key]}")
        else:
            print("Valid keys: g, a, u, q")

def main():
    for i, d in enumerate(sd.query_devices()):
        print(i, d["name"], "| inputs:", d["max_input_channels"], "| outputs:", d["max_output_channels"])
    stop_event = threading.Event()

    writer = threading.Thread(target=writer_loop, args=(stop_event,), daemon=True)
    writer.start()

    with sd.InputStream(
        device=INPUT_DEVICE,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        callback=audio_callback,
        blocksize=int(BLOCK_SECONDS * SAMPLE_RATE),
    ):
        input_loop(stop_event)

    print("Stopping...")

if __name__ == "__main__":
    main()
