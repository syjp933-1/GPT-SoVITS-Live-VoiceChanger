"""
vad_engine.py — Low-latency adaptive RMS + hysteresis Voice Activity Detector (VAD)
with circular pre-roll buffer, configurable pause trigger (0.5s~2.5s), and PTT support.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np


@dataclass
class VADConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    pre_roll_ms: int = 300
    min_speech_sec: float = 0.35
    end_silence_sec: float = 1.0
    max_utterance_sec: float = 12.0
    manual_threshold_db: float = -38.0
    adaptive_margin_db: float = 11.5


@dataclass
class VADStatus:
    in_speech: bool
    rms_db: float
    noise_floor_db: float
    active_threshold_db: float
    speech_duration_sec: float
    silence_duration_sec: float


class StreamingVAD:
    """
    Frame-by-frame VAD state machine.
    Call `feed(frame_f32)` on each 16kHz chunk; returns complete utterance float32 array
    when speech ends after `end_silence_sec`, else None.
    """

    def __init__(self, cfg: Optional[VADConfig] = None):
        self.cfg = cfg or VADConfig()
        self.frame_samples = max(1, int(round(self.cfg.sample_rate * self.cfg.frame_ms / 1000.0)))
        pre_frames = max(1, int(round(self.cfg.pre_roll_ms / self.cfg.frame_ms)))
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=pre_frames)
        self._speech_frames: List[np.ndarray] = []
        self._in_speech: bool = False
        self._speech_samples: int = 0
        self._silence_samples: int = 0
        self._noise_floor_db: float = -58.0
        self._last_rms_db: float = -65.0
        self._muted: bool = False

    def reset(self) -> None:
        self._pre_roll.clear()
        self._speech_frames.clear()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def set_muted(self, muted: bool) -> None:
        if muted and not self._muted:
            self.reset()
        self._muted = bool(muted)

    def update_end_silence(self, seconds: float) -> None:
        self.cfg.end_silence_sec = float(np.clip(seconds, 0.3, 3.0))

    def update_threshold_db(self, thresh_db: float) -> None:
        self.cfg.manual_threshold_db = float(np.clip(thresh_db, -60.0, -10.0))

    def _active_threshold(self) -> float:
        return max(self.cfg.manual_threshold_db, self._noise_floor_db + self.cfg.adaptive_margin_db)

    def get_status(self) -> VADStatus:
        sr = float(self.cfg.sample_rate)
        return VADStatus(
            in_speech=self._in_speech,
            rms_db=self._last_rms_db,
            noise_floor_db=self._noise_floor_db,
            active_threshold_db=self._active_threshold(),
            speech_duration_sec=self._speech_samples / sr,
            silence_duration_sec=self._silence_samples / sr,
        )

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return None

        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
        self._last_rms_db = rms_db

        if self._muted:
            return None

        thresh_on = self._active_threshold()
        thresh_off = thresh_on - 4.0
        sr = float(self.cfg.sample_rate)

        if not self._in_speech:
            # Update noise floor smoothly only during quiet background
            if rms_db < thresh_on:
                alpha = 0.05 if rms_db > self._noise_floor_db else 0.12
                self._noise_floor_db = float(np.clip((1.0 - alpha) * self._noise_floor_db + alpha * rms_db, -75.0, -25.0))
            self._pre_roll.append(x.copy())

            if rms_db >= thresh_on:
                self._in_speech = True
                self._speech_frames = list(self._pre_roll)
                self._speech_samples = sum(len(f) for f in self._speech_frames)
                self._silence_samples = 0
            return None

        # Currently inside active utterance
        self._speech_frames.append(x.copy())
        self._speech_samples += len(x)

        if rms_db >= thresh_off:
            self._silence_samples = 0
        else:
            self._silence_samples += len(x)

        speech_dur = self._speech_samples / sr
        sil_dur = self._silence_samples / sr

        if sil_dur >= self.cfg.end_silence_sec or speech_dur >= self.cfg.max_utterance_sec:
            utterance = np.concatenate(self._speech_frames)
            # Trim excess trailing silence beyond 0.18s
            if sil_dur > 0.25:
                keep = max(1, len(utterance) - int((sil_dur - 0.18) * sr))
                utterance = utterance[:keep]
            self.reset()
            if len(utterance) / sr >= self.cfg.min_speech_sec:
                return utterance.astype(np.float32)
            return None

        return None

    def flush(self) -> Optional[np.ndarray]:
        """Force-emit any buffered speech immediately (useful for Push-to-Talk release)."""
        if not self._speech_frames:
            self.reset()
            return None
        utterance = np.concatenate(self._speech_frames)
        dur = len(utterance) / float(self.cfg.sample_rate)
        self.reset()
        if dur >= self.cfg.min_speech_sec:
            return utterance.astype(np.float32)
        return None
