"""Original generative score — ambient, cinematic, minimal.

Composed fresh for every video (deterministic per product), so it carries no
third-party copyright: it is safe for commercial social media use and will not
trigger Content ID / music claims. The score follows the edit: a swell under
the reveal, a soft note on every cut, and a resolving chord for the hero shot.
Pure numpy; no samples, no downloads.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 48000
KEYS = {"C": 48, "Db": 49, "D": 50, "Eb": 51, "E": 52, "F": 53, "Gb": 54, "G": 55,
        "Ab": 56, "A": 57, "Bb": 58, "B": 59}

# (bass offset, pad voicing) relative to the key's root, chosen for an open,
# unresolved-then-resolved "premium" feel: I add9 -> vi11 -> IV maj9 -> V sus -> I maj9
PROGRESSION = [
    (-12, [0, 7, 14, 16]),      # I add9
    (-15, [-3, 4, 7, 14]),      # vi(11)
    (-19, [-5, 2, 7, 11]),      # IV maj9 (lydian colour)
    (-17, [-3, 2, 9, 14]),      # V sus2/4
    (-12, [0, 4, 11, 14, 19]),  # I maj9 (resolution, wider)
]


def mtof(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _soft_saw(freq: float, n: int, rng, detune_cents=(-7, 0, 6), harmonics=9) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n, np.float64)
    for dc in detune_cents:
        f = freq * 2 ** (dc / 1200)
        ph = rng.random() * 2 * np.pi
        for h in range(1, harmonics + 1):
            if f * h > 9000:
                break
            out += np.sin(2 * np.pi * f * h * t + ph * h) / (h ** 1.35)
    return out / len(detune_cents)


def _fft_lowpass(x: np.ndarray, cutoff: float, slope: float = 2.0) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / np.sqrt(1 + (f / cutoff) ** (2 * slope))
    return np.fft.irfft(X, len(x))


def _fft_highpass(x: np.ndarray, cutoff: float, slope: float = 2.0) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    r = (f / cutoff) ** (2 * slope)
    X *= np.sqrt(r / (1 + r))
    return np.fft.irfft(X, len(x))


def _env(n: int, attack: float, release: float) -> np.ndarray:
    e = np.ones(n)
    a, r = int(attack * SR), int(release * SR)
    if a:
        e[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    if r:
        e[-r:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, r))
    return e


def _pluck(freq: float, dur: float, rng) -> np.ndarray:
    """Soft felt-piano / bell tone."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    tone = np.zeros(n)
    for h, amp, dec in ((1, 1.0, 2.6), (2, 0.32, 1.4), (3, 0.10, 0.8), (4.02, 0.05, 0.5)):
        tone += amp * np.sin(2 * np.pi * freq * h * t + rng.random()) * np.exp(-t / dec)
    att = int(0.006 * SR)
    tone[:att] *= np.linspace(0, 1, att)
    return tone


def _reverb_ir(seconds: float, rng) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        noise = rng.standard_normal(n) * np.exp(-t / (seconds / 6.5))
        ir[:, c] = _fft_lowpass(noise, 5200, 1.0)
    ir[:int(0.012 * SR)] = 0  # pre-delay
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def _convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    n = len(x) + len(ir) - 1
    N = 1 << (n - 1).bit_length()
    out = np.zeros((len(x), 2))
    for c in range(2):
        y = np.fft.irfft(np.fft.rfft(x[:, c], N) * np.fft.rfft(ir[:, c], N), N)
        out[:, c] = y[:len(x)]
    return out


def compose(duration: float, cuts: list[float], opening_end: float, closing_start: float,
            seed: int, keys: list[str] | None = None) -> np.ndarray:
    """Return a stereo float array (n, 2) in [-1, 1]."""
    rng = np.random.default_rng(seed)
    keys = keys or ["D", "Eb", "F", "A", "C"]
    root = KEYS.get(keys[seed % len(keys)], 50)
    n = int((duration + 0.05) * SR)
    mix = np.zeros((n, 2))

    # --- chord timeline aligned to the edit
    main_cuts = [c for c in cuts if opening_end - 0.01 < c < closing_start - 0.5]
    m_len = closing_start - opening_end
    chord_times = [0.0, opening_end, opening_end + m_len / 3, opening_end + 2 * m_len / 3, closing_start]
    # snap the middle chord changes to the nearest picture cut
    for i in (2, 3):
        if main_cuts:
            chord_times[i] = min(main_cuts, key=lambda c: abs(c - chord_times[i]))
    chord_times = sorted(set(round(c, 3) for c in chord_times))
    while len(chord_times) < len(PROGRESSION):
        chord_times.insert(-1, (chord_times[-2] + chord_times[-1]) / 2)
    chord_times.append(duration)

    # --- pad + bass
    for ci, (bass, voicing) in enumerate(PROGRESSION):
        t0, t1 = chord_times[ci], chord_times[ci + 1]
        start = max(0.0, t0 - 0.6)
        end = min(duration, t1 + 1.8) if ci < len(PROGRESSION) - 1 else duration
        seg_n = int((end - start) * SR)
        if seg_n <= 0:
            continue
        seg = np.zeros((seg_n, 2))
        for vi, m in enumerate(voicing):
            v = _soft_saw(mtof(root + m), seg_n, rng)
            pan = 0.5 + (vi - (len(voicing) - 1) / 2) * 0.18
            seg[:, 0] += v * (1 - pan) * 0.9
            seg[:, 1] += v * pan * 0.9
        # filter "opens" slightly over each chord
        dark = np.stack([_fft_lowpass(seg[:, c], 900) for c in range(2)], 1)
        bright = np.stack([_fft_lowpass(seg[:, c], 2400) for c in range(2)], 1)
        open_env = np.linspace(0, 1, seg_n)[:, None] ** 1.5
        seg = dark * (1 - open_env) + bright * open_env
        bass_n = _soft_saw(mtof(root + bass), seg_n, rng, (0,), 4)
        seg += _fft_lowpass(bass_n, 180)[:, None] * 0.38
        attack = 2.4 if ci == 0 else 1.2
        release = 3.0 if ci == len(PROGRESSION) - 1 else 1.8
        seg *= _env(seg_n, attack, release)[:, None]
        # very slow breathing
        tt = np.arange(seg_n) / SR
        seg *= (1 + 0.06 * np.sin(2 * np.pi * 0.11 * tt + rng.random() * 6))[:, None]
        a = int(start * SR)
        mix[a:a + seg_n] += seg[: n - a] * 0.16

    # --- sub swell under the reveal
    sub_n = int(min(duration, opening_end + 2) * SR)
    t = np.arange(sub_n) / SR
    sub = np.sin(2 * np.pi * mtof(root - 24) * t) * np.exp(-((t - opening_end * 0.55) / (opening_end * 0.45)) ** 2)
    mix[:sub_n] += sub[:, None] * 0.10

    # --- soft notes on picture cuts (pentatonic, chord-friendly)
    penta = [0, 2, 4, 7, 9, 12, 14, 16]
    prev = None
    for k, c in enumerate(cuts):
        if c < opening_end - 0.01 or c > duration - 1.0:
            continue
        choices = [p for p in penta if p != prev]
        p = choices[int(rng.integers(len(choices)))]
        prev = p
        note = _pluck(mtof(root + 12 + p), 4.0, rng)
        a = int(c * SR)
        seg = note[: n - a]
        pan = 0.35 + 0.3 * rng.random()
        mix[a:a + len(seg), 0] += seg * (1 - pan) * 0.20
        mix[a:a + len(seg), 1] += seg * pan * 0.20
        # quiet echo an octave up, half a beat later
        a2 = int((c + 0.75) * SR)
        if a2 < n:
            echo = _pluck(mtof(root + 24 + p), 3.0, rng)[: n - a2]
            mix[a2:a2 + len(echo)] += echo[:, None] * 0.05
    # final resolving note on the hero
    a = int((closing_start + 0.4) * SR)
    if a < n:
        note = _pluck(mtof(root + 12), min(6.0, duration - closing_start), rng)[: n - a]
        mix[a:a + len(note)] += note[:, None] * 0.18

    # --- air risers into the reveal and the closing
    for target in (opening_end, closing_start):
        rn = int(2.2 * SR)
        a = int(target * SR) - rn
        if a < 0:
            continue
        noise = rng.standard_normal((rn, 2))
        noise = np.stack([_fft_lowpass(noise[:, c], 3500) for c in range(2)], 1)
        env = np.linspace(0, 1, rn) ** 2.2
        mix[a:a + rn] += noise * env[:, None] * 0.018

    # --- space
    wet = _convolve(mix, _reverb_ir(3.8, rng))
    out = mix * 0.72 + wet * 0.42
    # tame the extreme lows (inaudible on phones, they only eat headroom)
    out = np.stack([_fft_highpass(out[:, c], 45) for c in range(2)], 1)
    # gentle glue: soft saturation, then fades
    out = np.tanh(out * 1.4) / 1.4
    out *= _env(len(out), 0.05, 2.5)[:, None]
    peak = np.abs(out).max() or 1.0
    return (out / peak * 0.89).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
