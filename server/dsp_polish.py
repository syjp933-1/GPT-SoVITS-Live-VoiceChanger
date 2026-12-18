"""
dsp_polish.py — Optional lightweight 1945 broadcast warmth filter & loudness safety limiter.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def apply_vintage_broadcast_polish(
    audio: np.ndarray,
    sr: int = 32000,
    mix: float = 0.0,
) -> np.ndarray:
    """
    Optionally blend subtle 1945 broadcast character (120Hz HPF + 5.2kHz warm roll-off +
    gentle even-harmonic tube saturation) while preserving crisp intelligibility.
    mix=0.0 returns clean peak-safe neural voice.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) == 0:
        return x

    mix = float(np.clip(mix, 0.0, 1.0))
    if mix <= 0.01:
        peak = float(np.max(np.abs(x)))
        if peak > 0.96:
            x = x * (0.94 / peak)
        return np.clip(x, -0.98, 0.98).astype(np.float32)

    nyq = 0.5 * sr
    sos_hp = signal.butter(2, min(125.0 / nyq, 0.9), btype="highpass", output="sos")
    sos_lp = signal.butter(2, min(5200.0 / nyq, 0.92), btype="lowpass", output="sos")
    # Mild midrange presence around 1.4 kHz
    b_pk, a_pk = signal.iirpeak(min(1400.0 / nyq, 0.85), Q=1.4)

    y = signal.sosfilt(sos_hp, x)
    y = signal.sosfilt(sos_lp, y)
    y_mid = signal.lfilter(b_pk, a_pk, y)
    y = 0.72 * y + 0.28 * y_mid
    # Gentle tube warmth
    y = np.tanh(y * 1.35) / np.tanh(1.35)

    out = (1.0 - mix) * x + mix * y.astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out * (0.93 / peak)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


class StatefulBroadcastFilter:
    """Chunk-continuous 1945 broadcast filter for click-free audio streaming."""

    def __init__(self, sr: int = 32000, mix: float = 0.15):
        self.sr = int(sr)
        self.mix = float(np.clip(mix, 0.0, 1.0))
        nyq = 0.5 * self.sr
        self.sos_hp = signal.butter(2, min(125.0 / nyq, 0.9), btype="highpass", output="sos")
        self.sos_lp = signal.butter(2, min(5200.0 / nyq, 0.92), btype="lowpass", output="sos")
        self.b_pk, self.a_pk = signal.iirpeak(min(1400.0 / nyq, 0.85), Q=1.4)
        self.zi_hp = np.zeros((self.sos_hp.shape[0], 2), dtype=np.float64)
        self.zi_lp = np.zeros((self.sos_lp.shape[0], 2), dtype=np.float64)
        self.zi_pk = np.zeros(max(len(self.a_pk), len(self.b_pk)) - 1, dtype=np.float64)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(x) == 0 or self.mix <= 0.01:
            return np.clip(x, -0.98, 0.98).astype(np.float32)
        y, self.zi_hp = signal.sosfilt(self.sos_hp, x, zi=self.zi_hp)
        y, self.zi_lp = signal.sosfilt(self.sos_lp, y, zi=self.zi_lp)
        y_mid, self.zi_pk = signal.lfilter(self.b_pk, self.a_pk, y, zi=self.zi_pk)
        y = 0.72 * y + 0.28 * y_mid
        y = np.tanh(y * 1.35) / np.tanh(1.35)
        out = (1.0 - self.mix) * x + self.mix * y.astype(np.float32)
        return np.clip(out, -0.98, 0.98).astype(np.float32)


def wav_bytes_to_float32(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes into mono float32 [-1, 1] and sample rate."""
    import io
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    return data, int(sr)


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] audio to little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -0.999, 0.999)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_audio(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality rational polyphase resampling."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr_in == sr_out or len(x) == 0:
        return x
    g = int(np.gcd(int(sr_in), int(sr_out)))
    up = int(sr_out) // g
    down = int(sr_in) // g
    return signal.resample_poly(x, up, down).astype(np.float32)
