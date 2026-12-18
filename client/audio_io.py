"""
audio_io.py — Windows audio device discovery (avoiding Bluetooth HFP degradation)
and dual-route playback (Monitor Headphones + VB-Cable Virtual Microphone).
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


@dataclass
class AudioDeviceEntry:
    index: int
    name: str
    raw_name: str
    hostapi: str
    default_sr: int
    max_in: int
    max_out: int


def refresh_portaudio() -> None:
    """Force PortAudio to re-enumerate live Windows audio devices after system default changes."""
    import sounddevice as sd

    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def list_audio_devices(force_refresh: bool = False) -> Tuple[List[AudioDeviceEntry], List[AudioDeviceEntry]]:
    """Return (input_devices, output_devices), preferring WASAPI/MME clean endpoints."""
    import sounddevice as sd

    if force_refresh:
        refresh_portaudio()

    devs = sd.query_devices()
    hostapis = sd.query_hostapis()
    inputs: List[AudioDeviceEntry] = []
    outputs: List[AudioDeviceEntry] = []

    for idx, d in enumerate(devs):
        api_name = hostapis[d["hostapi"]]["name"] if d["hostapi"] < len(hostapis) else ""
        # Skip WDM-KS raw kernel endpoints in primary list when MME/WASAPI exist (avoid cryptic duplicates)
        clean_raw = str(d["name"]).replace("\r", " ").replace("\n", " ").strip()
        entry = AudioDeviceEntry(
            index=idx,
            name=f"[{idx}] {clean_raw} ({api_name})",
            raw_name=clean_raw,
            hostapi=api_name,
            default_sr=int(round(float(d.get("default_samplerate", 48000)))),
            max_in=int(d.get("max_input_channels", 0)),
            max_out=int(d.get("max_output_channels", 0)),
        )
        if entry.max_in > 0:
            inputs.append(entry)
        if entry.max_out > 0:
            outputs.append(entry)
    return inputs, outputs


def pick_default_devices(
    inputs: List[AudioDeviceEntry], outputs: List[AudioDeviceEntry]
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Pick:
      - input_idx: Built-in / USB Microphone (never Bluetooth Hands-Free / CABLE Output!)
      - monitor_idx: Stereo headphones (wired or Bluetooth A2DP) or default speaker (never CABLE Input / Hands-Free!)
      - vmic_idx: CABLE Input (VB-Audio Virtual Cable), or None if not installed
    """
    def api_rank(api: str) -> int:
        # Prefer Windows WASAPI (stable device identity & 48kHz stereo, does not reorder on default-device swap!)
        if "WASAPI" in api:
            return 0
        if "MME" in api:
            return 1
        if "DirectSound" in api:
            return 2
        return 3

    def is_bad_bt_input(raw: str) -> bool:
        low = raw.lower()
        return any(
            k in low
            for k in (
                "hands-free",
                "bthhfenum",
                "bluetooth",
                "airpods",
                "buds",
                "headset",
                "glasses_",
            )
        )

    def is_bad_bt_output(raw: str, max_out: int) -> bool:
        low = raw.lower()
        # Hands-Free Bluetooth outputs are 1-ch 8kHz/16kHz HFP; keep 2-ch stereo A2DP headphones!
        return ("hands-free" in low) or ("bthhfenum" in low) or (max_out < 2 and ("耳机" in low or "headset" in low))

    # 1) Input device
    in_cands = [
        d for d in inputs
        if "cable output" not in d.raw_name.lower()
        and "立体声混音" not in d.raw_name.lower()
        and "stereo mix" not in d.raw_name.lower()
        and not is_bad_bt_input(d.raw_name)
    ]
    in_cands.sort(
        key=lambda d: (
            0 if ("麦克风阵列" in d.raw_name or "mic array" in d.raw_name.lower()) else 1,
            0 if "realtek" in d.raw_name.lower() else 1,
            api_rank(d.hostapi),
        )
    )
    in_idx = in_cands[0].index if in_cands else (inputs[0].index if inputs else None)

    # 2) Monitor output device
    out_cands = [
        d for d in outputs
        if "cable input" not in d.raw_name.lower()
        and not is_bad_bt_output(d.raw_name, d.max_out)
        and d.max_out >= 1
        and "microsoft 声音映射器" not in d.raw_name.lower()
        and "主声音驱动程序" not in d.raw_name.lower()
    ]
    out_cands.sort(
        key=lambda d: (
            0 if any(k in d.raw_name.lower() for k in ("耳机", "headphone", "buds", "airpods")) else 1,
            0 if "realtek" in d.raw_name.lower() else 1,
            api_rank(d.hostapi),
        )
    )
    mon_idx = out_cands[0].index if out_cands else (outputs[0].index if outputs else None)

    # 3) Virtual mic (VB-Cable Input)
    vmic_cands = [d for d in outputs if "cable input" in d.raw_name.lower()]
    vmic_cands.sort(key=lambda d: api_rank(d.hostapi))
    vmic_idx = vmic_cands[0].index if vmic_cands else None

    return in_idx, mon_idx, vmic_idx


def resample_float32(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if sr_in == sr_out or len(x) == 0:
        return x
    g = int(np.gcd(int(sr_in), int(sr_out)))
    return signal.resample_poly(x, int(sr_out) // g, int(sr_in) // g).astype(np.float32)


class _SingleOutputRunner:
    """Dedicated queued sounddevice OutputStream for glitch-free chunk streaming."""

    def __init__(self, device_index: int, sr: int, gain: float = 1.0):
        import sounddevice as sd

        self.device_index = device_index
        self.sr = int(sr)
        self.gain = float(gain)
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._done_event = threading.Event()
        self._done_event.set()

        info = sd.query_devices(device_index)
        self._channels = min(2, max(1, int(info.get("max_output_channels", 1))))

        def callback(outdata, frames, time_info, status):
            need = frames
            chunks = []
            if len(self._buf) > 0:
                take = min(need, len(self._buf))
                chunks.append(self._buf[:take])
                self._buf = self._buf[take:]
                need -= take

            while need > 0:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if len(nxt) <= need:
                    chunks.append(nxt)
                    need -= len(nxt)
                else:
                    chunks.append(nxt[:need])
                    self._buf = nxt[need:]
                    need = 0

            if chunks:
                mono = np.concatenate(chunks)
                if len(mono) < frames:
                    mono = np.pad(mono, (0, frames - len(mono)))
                self._done_event.clear()
            else:
                mono = np.zeros(frames, dtype=np.float32)
                self._done_event.set()

            mono = np.clip(mono * self.gain, -0.98, 0.98)
            for c in range(outdata.shape[1]):
                outdata[:, c] = mono

        self._stream = sd.OutputStream(
            samplerate=self.sr,
            device=device_index,
            channels=self._channels,
            dtype="float32",
            blocksize=1024,
            callback=callback,
        )
        self._stream.start()

    def push(self, audio_f32: np.ndarray) -> None:
        if len(audio_f32) > 0:
            self._done_event.clear()
            self._q.put(np.asarray(audio_f32, dtype=np.float32).reshape(-1))

    def clear(self) -> None:
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._buf = np.zeros(0, dtype=np.float32)
        self._done_event.set()

    def is_playing(self) -> bool:
        return not self._done_event.is_set() or not self._q.empty() or len(self._buf) > 0

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class DualAudioOutput:
    """Simultaneously plays 32kHz streamed audio to Monitor Headphones and Virtual Mic."""

    def __init__(self):
        self._lock = threading.Lock()
        self._monitor: Optional[_SingleOutputRunner] = None
        self._vmic: Optional[_SingleOutputRunner] = None
        self.monitor_enabled: bool = True
        self.vmic_enabled: bool = True
        self.monitor_gain: float = 1.0
        self.vmic_gain: float = 1.0

    def configure(
        self,
        monitor_idx: Optional[int],
        monitor_sr: int,
        vmic_idx: Optional[int],
        vmic_sr: int,
    ) -> None:
        with self._lock:
            self.close()
            if monitor_idx is not None and self.monitor_enabled:
                self._monitor = _SingleOutputRunner(monitor_idx, monitor_sr, self.monitor_gain)
            if vmic_idx is not None and vmic_idx != monitor_idx and self.vmic_enabled:
                self._vmic = _SingleOutputRunner(vmic_idx, vmic_sr, self.vmic_gain)

    def push_audio(self, audio_f32: np.ndarray, src_sr: int = 32000) -> None:
        with self._lock:
            if self._monitor is not None and self.monitor_enabled:
                self._monitor.gain = self.monitor_gain
                self._monitor.push(resample_float32(audio_f32, src_sr, self._monitor.sr))
            if self._vmic is not None and self.vmic_enabled:
                self._vmic.gain = self.vmic_gain
                self._vmic.push(resample_float32(audio_f32, src_sr, self._vmic.sr))

    def stop_playback(self) -> None:
        with self._lock:
            if self._monitor is not None:
                self._monitor.clear()
            if self._vmic is not None:
                self._vmic.clear()

    def is_playing(self) -> bool:
        with self._lock:
            m = self._monitor.is_playing() if self._monitor is not None else False
            v = self._vmic.is_playing() if self._vmic is not None else False
            return m or v

    def close(self) -> None:
        for r in (self._monitor, self._vmic):
            if r is not None:
                r.close()
        self._monitor = None
        self._vmic = None
