"""
cks_voice_client.py — Lightweight Windows Real-Time AI Voice & Accent Changer Client
(SenseVoice ASR + Fine-Tuned GPT-SoVITS v2ProPlus).

Features:
  - Connects to Google Colab Public Tunnel URL OR Local NVIDIA GPU Server
  - Auto-VAD (1s pause trigger) + Global F8 Push-to-Talk (works inside games!)
  - Real-time HTTP chunked streaming to BOTH Monitor Headphones & VB-Cable Virtual Mic
  - Zero Bluetooth HFP degradation (locks mic to built-in/USB mic, output to A2DP stereo)
  - Quick voice soundboard & instant text-to-cloned-voice播报
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.parse
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from client.audio_io import (
    AudioDeviceEntry,
    DualAudioOutput,
    list_audio_devices,
    pick_default_devices,
    resample_float32,
)
from client.vad_engine import StreamingVAD, VADConfig


SETTINGS_FILE = Path(__file__).resolve().parent / "client_settings.json"
VK_F8 = 0x77


def clean_server_url(value: str) -> str:
    """Keep only the HTTP(S) origin and path, including for old settings."""
    try:
        parts = urllib.parse.urlsplit(value.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
            return ""
        return parts._replace(query="", fragment="").geturl()
    except ValueError:
        return ""


def is_key_pressed_win32(vk_code: int) -> bool:
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)
    except Exception:
        return False


def encode_wav16k_bytes(audio_f32: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(np.asarray(audio_f32, dtype=np.float32), -0.99, 0.99)
    sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class ClientEngine:
    """Background capture, VAD, HTTP streaming client, and dual-route playback controller."""

    def __init__(self, ui_queue: "queue.Queue[tuple]"):
        self.ui_queue = ui_queue
        self.vad = StreamingVAD(VADConfig(sample_rate=16000, frame_ms=20, end_silence_sec=1.0))
        self.player = DualAudioOutput()
        self.session = requests.Session()

        self.server_url: str = "http://127.0.0.1:8765"
        self.auth_token: str = ""
        self.speed_factor: float = 1.0
        self.vintage_mix: float = 0.0
        self.f8_hotkey_enabled: bool = True

        self.in_device: Optional[AudioDeviceEntry] = None
        self.mon_device: Optional[AudioDeviceEntry] = None
        self.vmic_device: Optional[AudioDeviceEntry] = None

        self._in_stream: Optional[sd.InputStream] = None
        self._running: bool = False
        self._auto_vad_active: bool = False
        self._ptt_active: bool = False
        self._ptt_frames: List[np.ndarray] = []
        self._busy_request: bool = False
        self._echo_cooldown_until: float = 0.0
        self._last_wav_bytes: Optional[bytes] = None
        self._lock = threading.Lock()
        self._hotkey_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def _emit(self, kind: str, payload) -> None:
        self.ui_queue.put((kind, payload))

    def start_audio(
        self,
        in_dev: Optional[AudioDeviceEntry],
        mon_dev: Optional[AudioDeviceEntry],
        vmic_dev: Optional[AudioDeviceEntry],
        mon_enabled: bool,
        vmic_enabled: bool,
        mon_gain: float,
        vmic_gain: float,
    ) -> None:
        self.stop_audio()
        self.in_device = in_dev
        self.mon_device = mon_dev
        self.vmic_device = vmic_dev

        self.player.monitor_enabled = mon_enabled
        self.player.vmic_enabled = vmic_enabled
        self.player.monitor_gain = mon_gain
        self.player.vmic_gain = vmic_gain
        self.player.configure(
            monitor_idx=mon_dev.index if mon_dev else None,
            monitor_sr=mon_dev.default_sr if mon_dev else 48000,
            vmic_idx=vmic_dev.index if vmic_dev else None,
            vmic_sr=vmic_dev.default_sr if vmic_dev else 48000,
        )

        if in_dev is None:
            raise RuntimeError("未选择有效麦克风输入设备")

        in_sr = in_dev.default_sr
        blocksize = max(256, int(round(in_sr * 0.02)))

        def input_callback(indata, frames, time_info, status):
            mono = indata[:, 0] if indata.ndim > 1 else indata
            f16k = resample_float32(mono, in_sr, 16000)

            now = time.monotonic()
            playing = self.player.is_playing()
            if playing:
                self._echo_cooldown_until = now + 0.28

            # Echo suppression for Auto-VAD while Chiang voice is speaking
            echo_guard = playing or (now < self._echo_cooldown_until) or self._busy_request

            with self._lock:
                ptt_on = self._ptt_active
                vad_on = self._auto_vad_active

            if ptt_on:
                self._ptt_frames.append(f16k.copy())
                rms = float(np.sqrt(np.mean(f16k * f16k) + 1e-12))
                rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
                self._emit("meter", (rms_db, True, "🔘 F8/按住录音中..."))
                return

            self.vad.set_muted((not vad_on) or echo_guard)
            utterance = self.vad.feed(f16k)
            st = self.vad.get_status()
            if not vad_on:
                state_txt = "已就绪 (开启自动说话或按住 F8)"
            elif self._busy_request:
                state_txt = "⏳ 识别与合成中..."
            elif playing or now < self._echo_cooldown_until:
                state_txt = "🔊 播报中 (防回声保护)"
            elif st.in_speech:
                state_txt = f"🎤 说话中 ({st.speech_duration_sec:.1f}s)"
            else:
                state_txt = "👂 监听中..."
            self._emit("meter", (st.rms_db, st.in_speech, state_txt))

            if utterance is not None and not self._busy_request:
                self._dispatch_utterance(utterance)

        self._in_stream = sd.InputStream(
            samplerate=in_sr,
            device=in_dev.index,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=input_callback,
        )
        self._in_stream.start()
        self._running = True
        self._stop_event.clear()
        self._hotkey_thread = threading.Thread(target=self._hotkey_loop, daemon=True)
        self._hotkey_thread.start()

    def stop_audio(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None
        self.player.close()
        self.vad.reset()

    def set_auto_vad(self, enabled: bool) -> None:
        with self._lock:
            self._auto_vad_active = bool(enabled)
            if not enabled:
                self.vad.reset()

    def begin_ptt(self) -> None:
        with self._lock:
            if self._ptt_active:
                return
            self.player.stop_playback()
            self._ptt_frames = []
            self._ptt_active = True

    def end_ptt(self) -> None:
        captured: Optional[np.ndarray] = None
        with self._lock:
            if not self._ptt_active:
                return
            self._ptt_active = False
            if self._ptt_frames:
                captured = np.concatenate(self._ptt_frames)
            self._ptt_frames = []
        if captured is not None and len(captured) / 16000.0 >= 0.25 and not self._busy_request:
            self._dispatch_utterance(captured)

    def _hotkey_loop(self) -> None:
        prev = False
        while not self._stop_event.is_set() and self._running:
            if self.f8_hotkey_enabled:
                cur = is_key_pressed_win32(VK_F8)
                if cur and not prev:
                    self.begin_ptt()
                elif (not cur) and prev:
                    self.end_ptt()
                prev = cur
            time.sleep(0.04)

    def _auth_headers(self) -> Dict[str, str]:
        t = self.auth_token.strip()
        return {"X-Auth-Token": t} if t else {}

    def _base_url(self) -> str:
        url = clean_server_url(self.server_url)
        if not url:
            raise ValueError("请输入有效的 HTTP 或 HTTPS 服务地址，口令请单独填写。")
        return url.rstrip("/")

    def check_health(self) -> dict:
        r = self.session.get(f"{self._base_url()}/health", headers=self._auth_headers(), timeout=6.0)
        r.raise_for_status()
        return r.json()

    def _dispatch_utterance(self, audio_16k: np.ndarray) -> None:
        self._busy_request = True
        threading.Thread(target=self._run_asr_tts_request, args=(audio_16k,), daemon=True).start()

    def _consume_streaming_wav(self, resp: requests.Response, label_prefix: str, t0: float, asr_ms: str = "") -> None:
        header_buf = b""
        pcm_carry = b""
        full_pcm_chunks: List[bytes] = []
        sample_rate = int(resp.headers.get("X-TTS-SampleRate", "32000") or "32000")
        first_chunk_ms: Optional[float] = None

        try:
            for net_chunk in resp.iter_content(chunk_size=4096):
                if not net_chunk:
                    continue
                if len(header_buf) < 44:
                    need = 44 - len(header_buf)
                    header_buf += net_chunk[:need]
                    net_chunk = net_chunk[need:]
                    if len(header_buf) == 44 and header_buf[:4] == b"RIFF":
                        try:
                            sr_hdr = int.from_bytes(header_buf[24:28], "little")
                            if 8000 <= sr_hdr <= 96000:
                                sample_rate = sr_hdr
                        except Exception:
                            pass
                    if not net_chunk:
                        continue

                buf = pcm_carry + net_chunk
                even = (len(buf) // 2) * 2
                pcm_carry = buf[even:]
                if even > 0:
                    pcm_bytes = buf[:even]
                    full_pcm_chunks.append(pcm_bytes)
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                    f32 = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                    self.player.push_audio(f32, src_sr=sample_rate)
        finally:
            resp.close()

        total_ms = (time.perf_counter() - t0) * 1000.0
        if full_pcm_chunks:
            all_pcm = b"".join(full_pcm_chunks)
            all_f32 = np.frombuffer(all_pcm, dtype="<i2").astype(np.float32) / 32768.0
            buf = io.BytesIO()
            sf.write(buf, all_f32, sample_rate, format="WAV", subtype="PCM_16")
            self._last_wav_bytes = buf.getvalue()
        ttfa = f"{first_chunk_ms:.0f}ms" if first_chunk_ms is not None else "n/a"
        asr_info = f" | ASR={asr_ms}ms" if asr_ms else ""
        self._emit("log", f"{label_prefix} [首包={ttfa}{asr_info} | 总计={total_ms:.0f}ms]")

    def _run_asr_tts_request(self, audio_16k: np.ndarray) -> None:
        t0 = time.perf_counter()
        try:
            wav_bytes = encode_wav16k_bytes(audio_16k, 16000)
            resp = self.session.post(
                f"{self._base_url()}/api/asr_tts",
                headers=self._auth_headers(),
                files={"audio": ("mic.wav", wav_bytes, "audio/wav")},
                data={
                    "speed_factor": str(self.speed_factor),
                    "vintage_mix": str(self.vintage_mix),
                    "streaming": "1",
                },
                stream=True,
                timeout=(8.0, 60.0),
            )
            if resp.status_code == 204:
                resp.close()
                self._emit("log", "(未识别到有效中文内容，已忽略)")
                return
            if resp.status_code != 200:
                msg = resp.text[:250]
                resp.close()
                self._emit("log", f"❌ 服务端返回 {resp.status_code}: {msg}")
                return

            asr_text = urllib.parse.unquote(resp.headers.get("X-ASR-Text", ""))
            asr_ms = resp.headers.get("X-ASR-Ms", "")
            self._emit("asr", asr_text)
            self._consume_streaming_wav(resp, f"🎙️ 「{asr_text}」", t0, asr_ms=asr_ms)
        except Exception as exc:
            self._emit("log", f"❌ 语音请求异常: {exc}")
        finally:
            self._busy_request = False

    def send_text_tts(self, text: str) -> None:
        txt = (text or "").strip()
        if not txt:
            return
        threading.Thread(target=self._run_text_tts_request, args=(txt,), daemon=True).start()

    def _run_text_tts_request(self, text: str) -> None:
        t0 = time.perf_counter()
        try:
            resp = self.session.post(
                f"{self._base_url()}/api/tts_text",
                headers=self._auth_headers(),
                json={
                    "text": text,
                    "speed_factor": self.speed_factor,
                    "vintage_mix": self.vintage_mix,
                    "streaming": True,
                },
                stream=True,
                timeout=(8.0, 60.0),
            )
            if resp.status_code != 200:
                msg = resp.text[:250]
                resp.close()
                self._emit("log", f"❌ 文本合成失败 {resp.status_code}: {msg}")
                return
            self._emit("asr", text)
            self._consume_streaming_wav(resp, f"⚡ 文本播报「{text}」", t0)
        except Exception as exc:
            self._emit("log", f"❌ 文本合成异常: {exc}")

    def replay_last(self) -> None:
        if not self._last_wav_bytes:
            return
        data, sr = sf.read(io.BytesIO(self._last_wav_bytes), dtype="float32")
        self.player.push_audio(data, src_sr=sr)


class CKSVoiceStudioApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🎙️ 实时 AI 变声与口音克隆客户端 · SenseVoice + GPT-SoVITS")
        self.root.geometry("920x740")
        self.root.configure(bg="#0e1117")

        self.ui_queue: queue.Queue[tuple] = queue.Queue()
        self.engine = ClientEngine(self.ui_queue)
        self.in_devs: List[AudioDeviceEntry] = []
        self.out_devs: List[AudioDeviceEntry] = []
        self.stream_running = False
        self.auto_vad_on = False

        self._build_styles()
        self._build_ui()
        self._load_settings()
        self._refresh_devices()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._poll_ui_queue)

    def _build_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#0e1117")
        style.configure("Card.TFrame", background="#161b22", relief="flat")
        style.configure("TLabel", background="#161b22", foreground="#e6edf3", font=("Microsoft YaHei UI", 10))
        style.configure("Title.TLabel", background="#0e1117", foreground="#79c0ff", font=("Microsoft YaHei UI", 13, "bold"))
        style.configure("Muted.TLabel", background="#161b22", foreground="#8b949e", font=("Microsoft YaHei UI", 9))
        style.configure("TCheckbutton", background="#161b22", foreground="#e6edf3", font=("Microsoft YaHei UI", 10))
        style.configure("TCombobox", fieldbackground="#ffffff", background="#d0d7de", foreground="#111111", font=("Microsoft YaHei UI", 10))
        style.map("TCombobox", fieldbackground=[("readonly", "#ffffff")], foreground=[("readonly", "#111111")])

    def _card(self, parent, title: str) -> ttk.Frame:
        outer = tk.LabelFrame(
            parent,
            text=f" {title} ",
            bg="#161b22",
            fg="#79c0ff",
            font=("Microsoft YaHei UI", 10, "bold"),
            bd=1,
            relief="solid",
            highlightbackground="#30363d",
            padx=10,
            pady=8,
        )
        outer.pack(fill="x", padx=12, pady=6)
        return outer

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg="#0e1117", padx=12, pady=8)
        top.pack(fill="x")
        ttk.Label(top, text="🎙️ 实时 AI 变声器 · 音色与口音全克隆（SenseVoice + GPT-SoVITS）", style="Title.TLabel").pack(side="left")
        self.status_lbl = tk.Label(top, text="● 未启动音频", bg="#0e1117", fg="#8b949e", font=("Microsoft YaHei UI", 10, "bold"))
        self.status_lbl.pack(side="right")

        # Card 1: Server connection (Colab OR Local NVIDIA GPU)
        c1 = self._card(self.root, "1. 后端推理节点（云端 Colab 公网隧道 或 本机 GPU）")
        r1 = tk.Frame(c1, bg="#161b22")
        r1.pack(fill="x", pady=2)
        tk.Label(r1, text="服务地址:", bg="#161b22", fg="#e6edf3").pack(side="left")
        self.url_var = tk.StringVar(value="http://127.0.0.1:8765")
        tk.Entry(r1, textvariable=self.url_var, bg="#0d1117", fg="#e6edf3", insertbackground="#fff", relief="solid", bd=1, width=44).pack(side="left", padx=6)
        tk.Label(r1, text="口令:", bg="#161b22", fg="#e6edf3").pack(side="left")
        self.tok_var = tk.StringVar(value="")
        tk.Entry(r1, textvariable=self.tok_var, show="*", bg="#0d1117", fg="#e6edf3", insertbackground="#fff", relief="solid", bd=1, width=10).pack(side="left", padx=6)
        tk.Button(r1, text="本机GPU", bg="#21262d", fg="#e6edf3", command=lambda: self.url_var.set("http://127.0.0.1:8765")).pack(side="left", padx=2)
        tk.Button(r1, text="🔍 测速/验活", bg="#1f6feb", fg="#fff", command=self._test_server).pack(side="left", padx=4)
        tk.Button(r1, text="🌐 打开网页版", bg="#21262d", fg="#e6edf3", command=self._open_web).pack(side="left", padx=2)

        # Card 2: Audio devices (Mic -> Headphones + Virtual Mic)
        c2 = self._card(self.root, "2. 音频路由（自动避开蓝牙 HFP 降质，支持耳机监听 + 微信/游戏虚拟麦）")
        g2 = tk.Frame(c2, bg="#161b22")
        g2.pack(fill="x")
        g2.columnconfigure(1, weight=1)

        tk.Label(g2, text="🎤 收音麦克风:", bg="#161b22", fg="#e6edf3").grid(row=0, column=0, sticky="w", pady=3)
        self.in_combo = ttk.Combobox(g2, state="readonly")
        self.in_combo.grid(row=0, column=1, sticky="ew", padx=6, pady=3)
        tk.Button(g2, text="🔄 刷新设备", bg="#21262d", fg="#e6edf3", command=lambda: self._refresh_devices(force_reinit=True)).grid(row=0, column=2, padx=4)

        self.mon_en_var = tk.BooleanVar(value=True)
        tk.Checkbutton(g2, text="🎧 耳机监听:", variable=self.mon_en_var, bg="#161b22", fg="#e6edf3", selectcolor="#0d1117", activebackground="#161b22").grid(row=1, column=0, sticky="w", pady=3)
        self.mon_combo = ttk.Combobox(g2, state="readonly")
        self.mon_combo.grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        self.mon_gain_var = tk.DoubleVar(value=1.0)
        tk.Scale(g2, from_=0.2, to=1.5, resolution=0.05, orient="horizontal", variable=self.mon_gain_var, bg="#161b22", fg="#8b949e", highlightthickness=0, length=100, showvalue=False).grid(row=1, column=2)

        self.vmic_en_var = tk.BooleanVar(value=True)
        tk.Checkbutton(g2, text="🎮 虚拟麦输出:", variable=self.vmic_en_var, bg="#161b22", fg="#e6edf3", selectcolor="#0d1117", activebackground="#161b22").grid(row=2, column=0, sticky="w", pady=3)
        self.vmic_combo = ttk.Combobox(g2, state="readonly")
        self.vmic_combo.grid(row=2, column=1, sticky="ew", padx=6, pady=3)
        tk.Button(g2, text="🔧 安装VB-Cable", bg="#30363d", fg="#e6edf3", command=self._install_vbcable).grid(row=2, column=2, padx=4)

        # Card 3: Real-time control & sliders
        c3 = self._card(self.root, "3. 准实时说话控制（标准普通话 -> 停顿触发 / F8 按住秒发）")
        r3a = tk.Frame(c3, bg="#161b22")
        r3a.pack(fill="x", pady=4)
        self.start_btn = tk.Button(r3a, text="▶ 启动音频引擎", bg="#238636", fg="#fff", font=("Microsoft YaHei UI", 10, "bold"), padx=12, command=self._toggle_stream)
        self.start_btn.pack(side="left", padx=4)

        self.vad_btn = tk.Button(r3a, text="🎙️ 开启自动停顿触发", bg="#21262d", fg="#e6edf3", font=("Microsoft YaHei UI", 10, "bold"), padx=10, command=self._toggle_auto_vad, state="disabled")
        self.vad_btn.pack(side="left", padx=4)

        self.ptt_btn = tk.Button(r3a, text="🔘 按住说话 (或全局按 F8)", bg="#1f6feb", fg="#fff", font=("Microsoft YaHei UI", 10, "bold"), padx=10, state="disabled")
        self.ptt_btn.pack(side="left", padx=4)
        self.ptt_btn.bind("<ButtonPress-1>", lambda e: self.engine.begin_ptt())
        self.ptt_btn.bind("<ButtonRelease-1>", lambda e: self.engine.end_ptt())

        tk.Button(r3a, text="⏹ 静音打断", bg="#da3633", fg="#fff", command=self.engine.player.stop_playback).pack(side="left", padx=4)
        tk.Button(r3a, text="🔁 重播", bg="#21262d", fg="#e6edf3", command=self.engine.replay_last).pack(side="left", padx=2)
        tk.Button(r3a, text="💾 存WAV", bg="#21262d", fg="#e6edf3", command=self._save_last_wav).pack(side="left", padx=2)

        r3b = tk.Frame(c3, bg="#161b22")
        r3b.pack(fill="x", pady=5)
        self.f8_var = tk.BooleanVar(value=True)
        tk.Checkbutton(r3b, text="全局 F8 热键", variable=self.f8_var, command=lambda: setattr(self.engine, "f8_hotkey_enabled", self.f8_var.get()), bg="#161b22", fg="#e6edf3", selectcolor="#0d1117", activebackground="#161b22").pack(side="left")

        tk.Label(r3b, text="停顿触发(秒):", bg="#161b22", fg="#8b949e").pack(side="left", padx=(12, 2))
        self.pause_var = tk.DoubleVar(value=1.0)
        tk.Scale(r3b, from_=0.5, to=2.2, resolution=0.1, orient="horizontal", variable=self.pause_var, command=lambda v: self.engine.vad.update_end_silence(float(v)), bg="#161b22", fg="#e6edf3", highlightthickness=0, length=110).pack(side="left")

        tk.Label(r3b, text="语速:", bg="#161b22", fg="#8b949e").pack(side="left", padx=(10, 2))
        self.speed_var = tk.DoubleVar(value=1.0)
        tk.Scale(r3b, from_=0.75, to=1.30, resolution=0.05, orient="horizontal", variable=self.speed_var, command=lambda v: setattr(self.engine, "speed_factor", float(v)), bg="#161b22", fg="#e6edf3", highlightthickness=0, length=100).pack(side="left")

        tk.Label(r3b, text="复古电台滤镜:", bg="#161b22", fg="#8b949e").pack(side="left", padx=(10, 2))
        self.mix_var = tk.DoubleVar(value=0.0)
        tk.Scale(r3b, from_=0.0, to=0.8, resolution=0.05, orient="horizontal", variable=self.mix_var, command=lambda v: setattr(self.engine, "vintage_mix", float(v)), bg="#161b22", fg="#e6edf3", highlightthickness=0, length=100).pack(side="left")

        r3c = tk.Frame(c3, bg="#161b22")
        r3c.pack(fill="x", pady=3)
        tk.Label(r3c, text="电平:", bg="#161b22", fg="#8b949e").pack(side="left")
        self.meter_canvas = tk.Canvas(r3c, height=14, bg="#0d1117", highlightthickness=1, highlightbackground="#30363d")
        self.meter_canvas.pack(side="left", fill="x", expand=True, padx=8)
        self.meter_rect = self.meter_canvas.create_rectangle(0, 0, 0, 14, fill="#2ea043", width=0)
        self.vad_state_lbl = tk.Label(r3c, text="待机", bg="#161b22", fg="#79c0ff", width=26, anchor="w")
        self.vad_state_lbl.pack(side="right")

        # Card 4: Quotes & text trigger
        c4 = self._card(self.root, "4. 游戏整活快捷语音 & 文字直出")
        q_row = tk.Frame(c4, bg="#161b22")
        q_row.pack(fill="x", pady=2)
        quotes = [
            ("优势在我", "兄弟们别慌，优势在我，这波稳住阵线一定能赢！"),
            ("集合推高地", "全体集合推高地，不胜不归，冲就完事了！"),
            ("配合太秀", "哈哈哈笑死我了，你们这波配合也太秀了吧！"),
            ("AI 变声演示", "听听看，我现在是用十分钟训练出来的 AI 实时变声在跟你说话！"),
            ("收到马上到", "收到收到，马上到位，等我三秒钟！"),
        ]
        for label, sentence in quotes:
            tk.Button(q_row, text=label, bg="#21262d", fg="#e6edf3", command=lambda s=sentence: self._trigger_text(s)).pack(side="left", padx=3)

        t_row = tk.Frame(c4, bg="#161b22")
        t_row.pack(fill="x", pady=(6, 2))
        self.text_var = tk.StringVar()
        ent = tk.Entry(t_row, textvariable=self.text_var, bg="#0d1117", fg="#e6edf3", insertbackground="#fff", relief="solid", bd=1)
        ent.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ent.bind("<Return>", lambda e: self._trigger_text(self.text_var.get()))
        tk.Button(t_row, text="🔊 文字合成播报", bg="#238636", fg="#fff", command=lambda: self._trigger_text(self.text_var.get())).pack(side="right")

        # Card 5: Transcript & Latency log
        c5 = self._card(self.root, "5. 识别字幕与延迟日志")
        self.asr_lbl = tk.Label(c5, text="最近识别字幕: (等待说话...)", bg="#161b22", fg="#3fb950", font=("Microsoft YaHei UI", 11, "bold"), anchor="w")
        self.asr_lbl.pack(fill="x", pady=(0, 4))
        self.log_box = tk.Text(c5, height=8, bg="#0d1117", fg="#c9d1d9", font=("Consolas", 9), relief="solid", bd=1)
        self.log_box.pack(fill="both", expand=True)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_box.insert("1.0", f"[{ts}] {msg}\n")

    def _sync_engine_params(self) -> None:
        self.engine.server_url = clean_server_url(self.url_var.get())
        self.engine.auth_token = self.tok_var.get().strip()
        self.engine.speed_factor = float(self.speed_var.get())
        self.engine.vintage_mix = float(self.mix_var.get())
        self.engine.f8_hotkey_enabled = bool(self.f8_var.get())
        self.engine.vad.update_end_silence(float(self.pause_var.get()))

    def _refresh_devices(self, force_reinit: bool = False) -> None:
        if force_reinit and not self.stream_running:
            self.in_devs, self.out_devs = list_audio_devices(force_refresh=True)
        else:
            self.in_devs, self.out_devs = list_audio_devices(force_refresh=False)
        in_idx, mon_idx, vmic_idx = pick_default_devices(self.in_devs, self.out_devs)

        self.in_combo["values"] = [d.name for d in self.in_devs]
        if in_idx is not None:
            for pos, d in enumerate(self.in_devs):
                if d.index == in_idx:
                    self.in_combo.current(pos)
                    break

        self.mon_combo["values"] = [d.name for d in self.out_devs]
        if mon_idx is not None:
            for pos, d in enumerate(self.out_devs):
                if d.index == mon_idx:
                    self.mon_combo.current(pos)
                    break

        vmic_list = ["(不使用虚拟麦)"] + [d.name for d in self.out_devs]
        self.vmic_combo["values"] = vmic_list
        if vmic_idx is not None:
            for pos, d in enumerate(self.out_devs):
                if d.index == vmic_idx:
                    self.vmic_combo.current(pos + 1)
                    break
            self._log(f"已检测到 VB-Cable 虚拟麦: {self.vmic_combo.get()}")
        else:
            self.vmic_combo.current(0)
            self._log("⚠️ 未检测到 CABLE Input 虚拟麦，仅耳机监听；点击「安装VB-Cable」即可在微信/游戏中开麦。")

    def _selected_devices(self):
        in_dev = self.in_devs[self.in_combo.current()] if self.in_devs and self.in_combo.current() >= 0 else None
        mon_dev = self.out_devs[self.mon_combo.current()] if self.out_devs and self.mon_combo.current() >= 0 else None
        vmic_pos = self.vmic_combo.current()
        vmic_dev = self.out_devs[vmic_pos - 1] if vmic_pos > 0 else None
        return in_dev, mon_dev, vmic_dev

    def _toggle_stream(self) -> None:
        self._sync_engine_params()
        if not self.stream_running:
            # Resolve live PortAudio indices right before opening streams so Windows default-device
            # changes can NEVER cause silent index mismatch!
            prev_in = self.in_devs[self.in_combo.current()] if self.in_devs and self.in_combo.current() >= 0 else None
            prev_mon = self.out_devs[self.mon_combo.current()] if self.out_devs and self.mon_combo.current() >= 0 else None
            vmic_pos = self.vmic_combo.current()
            prev_vmic = self.out_devs[vmic_pos - 1] if vmic_pos > 0 else None

            self.in_devs, self.out_devs = list_audio_devices(force_refresh=True)
            def _rebind(devs, old):
                if old is None:
                    return None
                for d in devs:
                    if d.raw_name == old.raw_name and d.hostapi == old.hostapi:
                        return d
                for d in devs:
                    if d.raw_name == old.raw_name:
                        return d
                return None

            in_dev = _rebind(self.in_devs, prev_in)
            mon_dev = _rebind(self.out_devs, prev_mon)
            vmic_dev = _rebind(self.out_devs, prev_vmic)

            self.in_combo["values"] = [d.name for d in self.in_devs]
            if in_dev:
                self.in_combo.current(self.in_devs.index(in_dev))
            self.mon_combo["values"] = [d.name for d in self.out_devs]
            if mon_dev:
                self.mon_combo.current(self.out_devs.index(mon_dev))
            self.vmic_combo["values"] = ["(不使用虚拟麦)"] + [d.name for d in self.out_devs]
            if vmic_dev:
                self.vmic_combo.current(self.out_devs.index(vmic_dev) + 1)

            if in_dev is not None and "cable output" in in_dev.raw_name.lower():
                messagebox.showwarning("麦克风选错啦", "收音麦克风不能选 CABLE Output（那是虚拟回环，录不到你说话）！\n请把第一行改成你的物理麦克风（如笔记本自带麦克风阵列或 USB 麦克风）。")
                return
            try:
                self.engine.start_audio(
                    in_dev=in_dev,
                    mon_dev=mon_dev,
                    vmic_dev=vmic_dev,
                    mon_enabled=self.mon_en_var.get(),
                    vmic_enabled=self.vmic_en_var.get(),
                    mon_gain=float(self.mon_gain_var.get()),
                    vmic_gain=1.0,
                )
            except Exception as exc:
                messagebox.showerror("音频启动失败", str(exc))
                return
            self.stream_running = True
            self.start_btn.configure(text="⏹ 停止音频引擎", bg="#da3633")
            self.vad_btn.configure(state="normal")
            self.ptt_btn.configure(state="normal")
            self.status_lbl.configure(text="● 音频引擎运行中", fg="#3fb950")
            self._log(f"音频引擎已启动 | Mic={in_dev.raw_name if in_dev else None} | Monitor={mon_dev.raw_name if mon_dev else None} | VirtualMic={vmic_dev.raw_name if vmic_dev else None}")
        else:
            self.auto_vad_on = False
            self.engine.set_auto_vad(False)
            self.engine.stop_audio()
            self.stream_running = False
            self.start_btn.configure(text="▶ 启动音频引擎", bg="#238636")
            self.vad_btn.configure(text="🎙️ 开启自动停顿触发", bg="#21262d", state="disabled")
            self.ptt_btn.configure(state="disabled")
            self.status_lbl.configure(text="● 未启动音频", fg="#8b949e")
            self._log("音频引擎已停止")

    def _toggle_auto_vad(self) -> None:
        self._sync_engine_params()
        self.auto_vad_on = not self.auto_vad_on
        self.engine.set_auto_vad(self.auto_vad_on)
        if self.auto_vad_on:
            self.vad_btn.configure(text="⏸ 暂停自动说话 (当前开启)", bg="#d29922", fg="#000")
            self._log("已开启自动停顿说话模式：说普通话后停顿约 1 秒即自动播报")
        else:
            self.vad_btn.configure(text="🎙️ 开启自动停顿触发", bg="#21262d", fg="#e6edf3")
            self._log("已暂停自动停顿说话（仍可用 F8 按住说话或点击台词）")

    def _trigger_text(self, txt: str) -> None:
        self._sync_engine_params()
        if not self.stream_running:
            self._toggle_stream()
        self.engine.send_text_tts(txt)

    def _test_server(self) -> None:
        self._sync_engine_params()
        def worker():
            try:
                t0 = time.perf_counter()
                info = self.engine.check_health()
                ms = (time.perf_counter() - t0) * 1000.0
                self.ui_queue.put(("log", f"✅ 后端在线 ({ms:.0f}ms): GPU={info.get('gpu')} | {info.get('model_version')} | ASR={info.get('asr_backend')} | ready={info.get('gptsovits_ready')}"))
            except Exception as exc:
                self.ui_queue.put(("log", f"❌ 无法连接后端 {self.engine.server_url}: {exc}"))
        threading.Thread(target=worker, daemon=True).start()

    def _open_web(self) -> None:
        url = clean_server_url(self.url_var.get())
        if not url:
            messagebox.showwarning("服务地址无效", "请输入有效的 HTTP 或 HTTPS 服务地址，口令请单独填写。")
            return
        webbrowser.open(url)

    def _install_vbcable(self) -> None:
        bat = Path(__file__).resolve().parent / "install_vbcable_admin.bat"
        if bat.exists():
            subprocess.Popen(["cmd", "/c", str(bat)], shell=False)
        else:
            messagebox.showinfo("提示", "请以管理员身份运行 VBCABLE_Setup_x64.exe 安装虚拟声卡，安装后点「刷新设备」。")

    def _save_last_wav(self) -> None:
        if not self.engine._last_wav_bytes:
            messagebox.showinfo("提示", "暂无已生成的语音可保存。")
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV Audio", "*.wav")], initialfile="ai_voice.wav")
        if path:
            Path(path).write_bytes(self.engine._last_wav_bytes)
            self._log(f"已导出 WAV: {path}")

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "meter":
                    rms_db, in_sp, st_txt = payload
                    w = max(1, self.meter_canvas.winfo_width())
                    ratio = max(0.0, min(1.0, (rms_db + 58.0) / 48.0))
                    self.meter_canvas.coords(self.meter_rect, 0, 0, int(w * ratio), 14)
                    self.meter_canvas.itemconfig(self.meter_rect, fill="#f85149" if in_sp else "#2ea043")
                    self.vad_state_lbl.configure(text=st_txt)
                elif kind == "asr":
                    self.asr_lbl.configure(text=f"最近识别字幕: 「{payload}」")
                elif kind == "log":
                    self._log(str(payload))
        except queue.Empty:
            pass
        self.root.after(40, self._poll_ui_queue)

    def _load_settings(self) -> None:
        if SETTINGS_FILE.exists():
            try:
                d = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                self.url_var.set(clean_server_url(d.get("server_url", "")) or self.url_var.get())
                self.pause_var.set(float(d.get("pause_sec", 1.0)))
                self.speed_var.set(float(d.get("speed_factor", 1.0)))
                self.mix_var.set(float(d.get("vintage_mix", 0.0)))
            except Exception:
                pass

    def _save_settings(self) -> None:
        try:
            SETTINGS_FILE.write_text(
                json.dumps(
                    {
                        "server_url": clean_server_url(self.url_var.get()),
                        "pause_sec": float(self.pause_var.get()),
                        "speed_factor": float(self.speed_var.get()),
                        "vintage_mix": float(self.mix_var.get()),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _on_close(self) -> None:
        self._save_settings()
        self.engine.stop_audio()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CKSVoiceStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
