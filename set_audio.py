
# system_audio_mute.py
import subprocess
from typing import Optional, Tuple

# Cache prior state so we can restore on unmute
_prev: Optional[Tuple[bool, int]] = None  # (was_muted, volume_0_100)

def _osascript(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["osascript", "-e", script],
        text=True,
        capture_output=True,
    )

def get_output_state() -> Tuple[bool, int]:
    """
    Returns (muted, volume_0_100).
    """
    script = '''
    set outVol to output volume of (get volume settings)
    set outMuted to output muted of (get volume settings)
    return (outMuted as text) & "," & (outVol as text)
    '''
    p = _osascript(script)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout or "").strip())

    s = (p.stdout or "").strip()
    muted_s, vol_s = [x.strip() for x in s.split(",", 1)]
    muted = muted_s.lower() == "true"
    vol = int(float(vol_s))  # sometimes comes back as "50.0"
    return muted, vol

def mute_system_audio(remember_previous: bool = True) -> None:
    global _prev
    if remember_previous and _prev is None:
        try:
            _prev = get_output_state()
        except Exception:
            # If we can't read state, just mute without remembering
            _prev = None

    p = _osascript('set volume output muted true')
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout or "").strip())

def unmute_system_audio(restore_previous: bool = True, fallback_volume: int = 50) -> None:
    """
    Unmutes system output. If restore_previous=True and we previously remembered
    (muted, volume), we restore volume and mute state as best as possible.
    """
    global _prev

    if restore_previous and _prev is not None:
        was_muted, vol = _prev
        vol = max(0, min(100, int(vol)))

        # If it was muted already before we started, keep it muted.
        if was_muted:
            _osascript('set volume output muted true')
        else:
            _osascript(f'set volume output volume {vol}')
            _osascript('set volume output muted false')

        _prev = None
        return

    # Fallback: just unmute (and optionally set a safe volume)
    fallback_volume = max(0, min(100, int(fallback_volume)))
    _osascript(f'set volume output volume {fallback_volume}')
    p = _osascript('set volume output muted false')
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout or "").strip())
