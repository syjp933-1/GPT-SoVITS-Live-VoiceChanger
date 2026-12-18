"""
gateway_core.py — Unified Real-Time ASR + Fine-Tuned GPT-SoVITS Voice & Accent Gateway.
Runs identically on Google Colab GPU (exposed via Cloudflare Tunnel for Mobile/Netbar/PC)
and on local NVIDIA GPU (RTX 30/40/50 for ultra-low latency offline use + optional tunnel).
"""

from __future__ import annotations

import html
import io
import json
import os
import re
import secrets
import struct
import tempfile
import time
import urllib.parse
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .dsp_polish import (
    StatefulBroadcastFilter,
    apply_vintage_broadcast_polish,
    float32_to_pcm16_bytes,
    resample_audio,
    wav_bytes_to_float32,
)


_SV_TAG_RE = re.compile(r"<\|[^|]+\|>")


def clean_asr_text(raw_text: str) -> str:
    """Remove SenseVoice meta tags and clean whitespace/filler artifacts."""
    txt = _SV_TAG_RE.sub("", raw_text or "")
    txt = txt.strip()
    # Ignore isolated single punctuation
    if all(ch in "，。！？、,.!?;:~… " for ch in txt):
        return ""
    return txt


def build_wav_header(sample_rate: int = 32000, channels: int = 1, sample_width: int = 2, data_bytes: int = 0x7FFFF000) -> bytes:
    """Build standard 44-byte PCM WAV header (supports streaming with large placeholder size)."""
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    riff_size = min(0xFFFFFFFF, 36 + data_bytes)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        sample_width * 8,
        b"data",
        min(0xFFFFFFFF, data_bytes),
    )


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = 32000) -> bytes:
    pcm = float32_to_pcm16_bytes(audio)
    return build_wav_header(sample_rate=sample_rate, data_bytes=len(pcm)) + pcm


def resolve_access_token(value: str = "") -> str:
    """Use a fresh secret unless an explicit token was supplied."""
    token = value.strip()
    if not token:
        return secrets.token_urlsafe(24)
    if not re.fullmatch(r"[A-Za-z0-9._~-]{16,}", token):
        raise ValueError("请使用至少 16 位的随机口令（英文字母、数字、点、下划线、波浪号或连字符），或省略 --token 自动生成。")
    return token


@dataclass
class GatewayConfig:
    gptsovits_api_url: str = "http://127.0.0.1:9880"
    ref_audio_path: str = ""
    prompt_text: str = ""
    prompt_lang: str = "zh"
    text_lang: str = "zh"
    model_version: str = "v2ProPlus"
    voice_name: str = "AI 定制声线"
    asr_backend: str = "sensevoice"  # "sensevoice" | "whisper" | "mock"
    tts_backend: str = "gptsovits"   # "gptsovits" | "mock"
    asr_device: str = "cuda:0"
    whisper_model_size: str = "small"
    auth_token: str = field(default_factory=resolve_access_token)
    default_speed: float = 1.0
    default_top_k: int = 12
    default_top_p: float = 0.9
    default_temperature: float = 0.85
    default_vintage_mix: float = 0.0
    tts_sample_rate: int = 32000


class ASREngine:
    """Thread-safe Chinese ASR wrapper supporting SenseVoiceSmall, faster-whisper, and mock."""

    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self.backend = cfg.asr_backend
        self._model: Any = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if self.backend == "mock":
            self._loaded = True
            return
        if self.backend == "sensevoice":
            try:
                from funasr import AutoModel

                dev = self.cfg.asr_device
                try:
                    import torch

                    if not torch.cuda.is_available():
                        dev = "cpu"
                except Exception:
                    dev = "cpu"

                on_colab = os.path.exists("/content")
                self._model = AutoModel(
                    model="FunAudioLLM/SenseVoiceSmall" if on_colab else "iic/SenseVoiceSmall",
                    hub="hf" if on_colab else "ms",
                    trust_remote_code=False,
                    device=dev,
                    disable_update=True,
                )
                self._loaded = True
                return
            except Exception as exc:
                print(f"[Gateway ASR] SenseVoice load failed ({exc}), trying faster-whisper fallback...")
                self.backend = "whisper"

        if self.backend == "whisper":
            from faster_whisper import WhisperModel

            use_cuda = False
            try:
                import torch

                use_cuda = torch.cuda.is_available()
            except Exception:
                pass
            device = "cuda" if use_cuda else "cpu"
            ctype = "float16" if use_cuda else "int8"
            self._model = WhisperModel(self.cfg.whisper_model_size, device=device, compute_type=ctype)
            self._loaded = True

    def transcribe(self, audio: np.ndarray, sr: int) -> Tuple[str, float]:
        self.load()
        t0 = time.perf_counter()
        audio_16k = resample_audio(audio, sr, 16000)

        if self.backend == "mock":
            # Deterministic output for offline CI tests
            dur = len(audio_16k) / 16000.0
            txt = "全国军民同胞们，大家晚上好。" if dur >= 0.25 else ""
            return txt, (time.perf_counter() - t0) * 1000.0

        if len(audio_16k) < int(0.18 * 16000):
            return "", (time.perf_counter() - t0) * 1000.0

        if self.backend == "sensevoice":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            try:
                sf.write(tmp_path, audio_16k, 16000, subtype="PCM_16")
                res = self._model.generate(
                    input=tmp_path,
                    cache={},
                    language="zh",
                    use_itn=True,
                    batch_size_s=60,
                )
                raw = res[0].get("text", "") if res else ""
                text = clean_asr_text(raw)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            return text, (time.perf_counter() - t0) * 1000.0

        # faster-whisper
        segments, _ = self._model.transcribe(
            audio_16k,
            language="zh",
            beam_size=3,
            vad_filter=True,
            initial_prompt="以下是标准普通话对话：",
        )
        text = clean_asr_text("".join(s.text for s in segments))
        return text, (time.perf_counter() - t0) * 1000.0


class TTSTextPayload(BaseModel):
    text: str
    speed_factor: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    temperature: Optional[float] = None
    vintage_mix: Optional[float] = None
    streaming: bool = False


class GPTSoVITSProxy:
    """Streams or renders Chiang Kai-shek speech from local api_v2.py (or mock engine)."""

    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self._session = requests.Session()
        self._gpt_streaming_supported: Optional[bool] = (
            cfg.model_version in {"v2ProPlus", "v5turbo", "v5dev"}
        )

    def check_backend(self) -> bool:
        if self.cfg.tts_backend == "mock":
            return True
        try:
            # api_v2 does not have a dedicated /health endpoint on all revisions; hitting /docs or / returns 200/404 fast
            r = self._session.get(f"{self.cfg.gptsovits_api_url}/docs", timeout=2.5)
            return r.status_code < 500
        except Exception:
            return False

    def _build_payload(
        self,
        text: str,
        speed_factor: float,
        top_k: int,
        top_p: float,
        temperature: float,
        streaming: bool,
        use_gpt_streaming: bool,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "text": text,
            "text_lang": self.cfg.text_lang,
            "ref_audio_path": self.cfg.ref_audio_path,
            "prompt_text": self.cfg.prompt_text,
            "prompt_lang": self.cfg.prompt_lang,
            "top_k": int(top_k),
            "top_p": float(top_p),
            "temperature": float(temperature),
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": float(speed_factor),
            "fragment_interval": 0.18,
            "repetition_penalty": 1.35,
            "parallel_infer": True,
            "use_cuda_graph": True,
            "media_type": "raw" if streaming else "wav",
        }
        if streaming:
            if use_gpt_streaming:
                payload["streaming_mode"] = 2
                payload["gpt_streaming"] = True
                payload["streaming_chunk_seconds"] = 1.2
                payload["min_chunk_length"] = 12
                payload["overlap_length"] = 2
            else:
                payload["streaming_mode"] = 1
                payload["gpt_streaming"] = False
        else:
            payload["streaming_mode"] = 0
            payload["gpt_streaming"] = False
        return payload

    def stream_pcm16_chunks(
        self,
        text: str,
        speed_factor: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: Optional[float] = None,
        streaming: bool = True,
    ) -> Iterator[bytes]:
        """Yield raw 32kHz mono int16 PCM byte chunks."""
        spd = speed_factor if speed_factor is not None else self.cfg.default_speed
        tk = top_k if top_k is not None else self.cfg.default_top_k
        tp = top_p if top_p is not None else self.cfg.default_top_p
        temp = temperature if temperature is not None else self.cfg.default_temperature

        if self.cfg.tts_backend == "mock":
            # Synthesize ~0.8s voice-like harmonic test tone at 32kHz for offline pipeline verification
            sr = self.cfg.tts_sample_rate
            dur = min(2.0, max(0.45, 0.08 * max(len(text), 4)))
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            f0 = 152.0 + 18.0 * np.sin(2.0 * np.pi * 2.1 * t)
            phase = 2.0 * np.pi * np.cumsum(f0) / sr
            wav = (0.35 * np.sin(phase) + 0.18 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase)).astype(np.float32)
            env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.06)
            pcm = float32_to_pcm16_bytes(wav * env)
            step = 8192
            for i in range(0, len(pcm), step):
                yield pcm[i : i + step]
            return

        url = f"{self.cfg.gptsovits_api_url}/tts"
        use_gpt_stream = bool(streaming and self._gpt_streaming_supported)
        payload = self._build_payload(text, spd, tk, tp, temp, streaming, use_gpt_stream)

        resp = self._session.post(url, json=payload, stream=streaming, timeout=(10, 120))
        if resp.status_code == 400 and use_gpt_stream:
            # Fallback smoothly to standard chunk streaming if gpt_streaming isn't supported
            self._gpt_streaming_supported = False
            resp.close()
            payload = self._build_payload(text, spd, tk, tp, temp, streaming, False)
            resp = self._session.post(url, json=payload, stream=streaming, timeout=(10, 120))

        if resp.status_code != 200:
            err_body = resp.text[:400]
            resp.close()
            raise RuntimeError(f"GPT-SoVITS /tts HTTP {resp.status_code}: {err_body}")

        if not streaming:
            wav_bytes = resp.content
            resp.close()
            audio, sr = wav_bytes_to_float32(wav_bytes)
            if sr != self.cfg.tts_sample_rate:
                audio = resample_audio(audio, sr, self.cfg.tts_sample_rate)
            yield float32_to_pcm16_bytes(audio)
            return

        # Keep int16 sample alignment (2 bytes/sample) across network chunks
        carry = b""
        try:
            for chunk in resp.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                buf = carry + chunk
                even = (len(buf) // 2) * 2
                if even > 0:
                    yield buf[:even]
                carry = buf[even:]
        finally:
            resp.close()

    def synthesize_full_wav(
        self,
        text: str,
        speed_factor: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: Optional[float] = None,
        vintage_mix: Optional[float] = None,
    ) -> bytes:
        """Synthesize complete WAV file with optional 1945 broadcast polish."""
        pcm_parts = list(
            self.stream_pcm16_chunks(
                text=text,
                speed_factor=speed_factor,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                streaming=False,
            )
        )
        pcm = b"".join(pcm_parts)
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        mix = self.cfg.default_vintage_mix if vintage_mix is None else float(vintage_mix)
        audio = apply_vintage_broadcast_polish(audio, sr=self.cfg.tts_sample_rate, mix=mix)
        return encode_wav_bytes(audio, sample_rate=self.cfg.tts_sample_rate)


WEB_CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__VOICE_NAME__ · 实时 AI 变声与口音克隆控制台 · GPT-SoVITS</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#2a313c; --text:#e6edf3; --muted:#8b949e; --accent:#2ea043; --blue:#388bfd; --warn:#d29922; --danger:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--text); font-family:"Microsoft YaHei UI",system-ui,sans-serif; }
  .wrap { max-width:920px; margin:0 auto; display:grid; gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  h1 { margin:0 0 6px; font-size:20px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; }
  .badge { font-size:12px; padding:3px 10px; border-radius:999px; background:#1f6feb33; color:#79c0ff; border:1px solid #388bfd55; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { border:1px solid var(--border); background:#21262d; color:var(--text); padding:9px 14px; border-radius:8px; cursor:pointer; font-weight:600; font-size:14px; transition:.15s; }
  button:hover { border-color:var(--blue); background:#2b323b; }
  button.primary { background:var(--accent); border-color:#3fb950; color:#fff; }
  button.active { background:var(--danger); border-color:#ff7b72; color:#fff; }
  button.ptt { background:#1f6feb; border-color:#58a6ff; color:#fff; user-select:none; }
  input[type="text"], input[type="password"], textarea { background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px 11px; font-size:14px; width:100%; }
  .meter { height:10px; background:#0d1117; border:1px solid var(--border); border-radius:999px; overflow:hidden; flex:1; min-width:140px; }
  .meter > div { height:100%; width:0%; background:linear-gradient(90deg,#2ea043,#d29922,#f85149); transition:width .06s; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }
  .small { font-size:12px; color:var(--muted); }
  .quotes { display:flex; flex-wrap:wrap; gap:8px; }
  .quotes button { font-size:12px; padding:6px 10px; }
  .log { background:#0d1117; border:1px solid var(--border); border-radius:8px; padding:10px; max-height:190px; overflow:auto; font-family:Consolas,monospace; font-size:12px; line-height:1.5; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>
      <span>🎙️ __VOICE_NAME__ · 实时 AI 变声工作台（SenseVoice + GPT-SoVITS）</span>
      <span class="badge" id="statusBadge">请填写口令并刷新连接</span>
    </h1>
    <div class="small">手机 / 电脑 / 网吧浏览器免安装直连：说标准普通话，停顿约 1 秒后自动克隆目标「音色 + 口音 + 语调」实时播报。</div>
    <div class="row" style="margin-top:10px;">
      <label class="small">访问令牌</label>
      <input id="tokenInput" type="password" placeholder="填入启动时显示的口令" style="width:170px;" />
      <button onclick="checkHealth()">刷新连接</button>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <button id="vadBtn" class="primary" onclick="toggleAutoVad()">🎙️ 开启自动说话模式 (停顿自动变声)</button>
      <button id="pttBtn" class="ptt" onmousedown="startPtt()" onmouseup="stopPtt()" ontouchstart="startPtt()" ontouchend="stopPtt()">🔘 按住说话 (松开秒发)</button>
      <div class="meter"><div id="levelBar"></div></div>
      <span class="small" id="vadState">待机</span>
    </div>
    <div class="grid2" style="margin-top:12px;">
      <div>
        <label class="small">停顿触发延迟: <b id="pauseVal">1.0</b> 秒</label>
        <input id="pauseSlider" type="range" min="0.6" max="2.2" step="0.1" value="1.0" style="width:100%;" oninput="document.getElementById('pauseVal').textContent=this.value">
      </div>
      <div>
        <label class="small">语速倍率: <b id="speedVal">1.00</b>x</label>
        <input id="speedSlider" type="range" min="0.75" max="1.30" step="0.05" value="1.00" style="width:100%;" oninput="document.getElementById('speedVal').textContent=Number(this.value).toFixed(2)">
      </div>
      <div>
        <label class="small">复古电台滤镜 (0%=纯净原声): <b id="mixVal">0</b>%</label>
        <input id="mixSlider" type="range" min="0" max="80" step="5" value="0" style="width:100%;" oninput="document.getElementById('mixVal').textContent=this.value">
      </div>
    </div>
    <div class="row" style="margin-top:12px;">
      <audio id="player" controls style="flex:1; height:36px;"></audio>
      <a id="dlLink" href="#" download="ai_voice.wav" style="display:none;"><button>📥 下载 WAV (可发微信)</button></a>
    </div>
  </div>

  <div class="card">
    <div class="small" style="margin-bottom:8px;">⚡ 快捷语音播报（点击即刻用当前克隆声线播报）：</div>
    <div class="quotes">
      <button onclick="sendText('兄弟们别慌，优势在我，这波稳住阵线一定能赢！')">优势在我</button>
      <button onclick="sendText('全体集合推高地，不胜不归，冲就完事了！')">集合推高地</button>
      <button onclick="sendText('哈哈哈笑死我了，你们这波配合也太秀了吧！')">配合太秀</button>
      <button onclick="sendText('听听看，我现在是用十分钟训练出来的 AI 实时变声在跟你说话！')">AI 变声展示</button>
      <button onclick="sendText('收到收到，马上到位，等我三秒钟！')">收到马上到</button>
    </div>
    <div class="row" style="margin-top:10px;">
      <input id="customText" type="text" placeholder="输入任意标准普通话文字，回车直接用当前克隆音色与口音播报..." style="flex:1;" onkeydown="if(event.key==='Enter')sendText(this.value)" />
      <button class="primary" onclick="sendText(document.getElementById('customText').value)">🔊 合成播报</button>
    </div>
  </div>

  <div class="card">
    <div class="small" style="margin-bottom:6px;">识别与延迟日志：</div>
    <div class="log" id="logBox"></div>
  </div>
</div>

<script>
function authHeaders() {
  const t = document.getElementById('tokenInput').value.trim();
  return t ? {'X-Auth-Token': t} : {};
}
function addLog(msg) {
  const box = document.getElementById('logBox');
  const t = new Date().toLocaleTimeString();
  box.prepend(document.createTextNode('[' + t + '] ' + msg), document.createElement('br'));
}
async function checkHealth() {
  try {
    const r = await fetch('/health', {headers: authHeaders()});
    const d = await r.json();
    const b = document.getElementById('statusBadge');
    if (r.ok && d.ok) {
      b.textContent = `在线 · ${d.model_version} · ${d.asr_backend}`;
      b.style.color = '#3fb950';
      addLog(`连接成功: TTS=${d.tts_backend}(ready=${d.gptsovits_ready}), ASR=${d.asr_backend}`);
    } else {
      b.textContent = '鉴权失败或异常';
      b.style.color = '#f85149';
    }
  } catch (e) {
    document.getElementById('statusBadge').textContent = '离线';
    addLog('健康检查失败: ' + e);
  }
}
document.getElementById('tokenInput').addEventListener('change', checkHealth);

function playWavBlob(blob, label) {
  const url = URL.createObjectURL(blob);
  const p = document.getElementById('player');
  p.src = url;
  p.play().catch(()=>{});
  const dl = document.getElementById('dlLink');
  dl.href = url;
  dl.download = `ai_voice_${Date.now()}.wav`;
  dl.style.display = 'inline-block';
  addLog(label);
}

async function sendText(txt) {
  txt = (txt || '').trim();
  if (!txt) return;
  document.getElementById('vadState').textContent = '合成中...';
  const t0 = performance.now();
  const r = await fetch('/api/tts_text', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', ...authHeaders()},
    body: JSON.stringify({
      text: txt,
      speed_factor: parseFloat(document.getElementById('speedSlider').value),
      vintage_mix: parseFloat(document.getElementById('mixSlider').value) / 100.0,
      streaming: false
    })
  });
  if (!r.ok) { addLog('合成报错: ' + await r.text()); document.getElementById('vadState').textContent='待机'; return; }
  const blob = await r.blob();
  const dt = Math.round(performance.now() - t0);
  document.getElementById('vadState').textContent = '待机';
  playWavBlob(blob, `文字播报 [${dt}ms] -> "${txt}"`);
}

// 16kHz Mono PCM16 WAV encoder in pure JS
function encodeWav16k(floatSamples, srcRate) {
  const ratio = srcRate / 16000;
  const outLen = Math.floor(floatSamples.length / ratio);
  const buf = new ArrayBuffer(44 + outLen * 2);
  const view = new DataView(buf);
  const writeStr = (o, s) => { for(let i=0;i<s.length;i++) view.setUint8(o+i, s.charCodeAt(i)); };
  writeStr(0,'RIFF'); view.setUint32(4, 36 + outLen * 2, true);
  writeStr(8,'WAVE'); writeStr(12,'fmt ');
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,16000,true); view.setUint32(28,32000,true);
  view.setUint16(32,2,true); view.setUint16(34,16,true);
  writeStr(36,'data'); view.setUint32(40, outLen * 2, true);
  let off = 44;
  for (let i = 0; i < outLen; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[Math.floor(i * ratio)]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    off += 2;
  }
  return new Blob([buf], {type: 'audio/wav'});
}

let audioCtx = null, mediaStream = null, procNode = null;
let autoVadOn = false, pttOn = false, inSpeech = false;
let speechChunks = [], preRoll = [], lastLoudTs = 0, speechStartTs = 0, busy = false;

async function ensureMic() {
  if (audioCtx) return;
  mediaStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation:true, noiseSuppression:true, autoGainControl:true}});
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = audioCtx.createMediaStreamSource(mediaStream);
  procNode = audioCtx.createScriptProcessor(2048, 1, 1);
  src.connect(procNode);
  procNode.connect(audioCtx.destination);
  procNode.onaudioprocess = (e) => {
    const ch = e.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i=0;i<ch.length;i++) sum += ch[i]*ch[i];
    const rms = Math.sqrt(sum / ch.length);
    const db = 20 * Math.log10(Math.max(rms, 1e-6));
    document.getElementById('levelBar').style.width = Math.min(100, Math.max(0, (db + 55) * 2.2)) + '%';

    const copy = new Float32Array(ch);
    if (pttOn) {
      speechChunks.push(copy);
      return;
    }
    if (!autoVadOn || busy) return;
    const now = performance.now();
    preRoll.push(copy);
    if (preRoll.length > 4) preRoll.shift();

    if (db > -36) {
      lastLoudTs = now;
      if (!inSpeech) {
        inSpeech = true;
        speechStartTs = now;
        speechChunks = [...preRoll];
        document.getElementById('vadState').textContent = '🎤 正在说话...';
      } else {
        speechChunks.push(copy);
      }
    } else if (inSpeech) {
      speechChunks.push(copy);
      const pauseMs = parseFloat(document.getElementById('pauseSlider').value) * 1000;
      if (now - lastLoudTs >= pauseMs || now - speechStartTs > 12000) {
        inSpeech = false;
        const captured = speechChunks; speechChunks = [];
        if (now - speechStartTs > 350) uploadUtterance(captured);
        else document.getElementById('vadState').textContent = '监听中...';
      }
    }
  };
}

async function uploadUtterance(chunks) {
  let total = 0; chunks.forEach(c => total += c.length);
  const merged = new Float32Array(total);
  let pos = 0; chunks.forEach(c => { merged.set(c, pos); pos += c.length; });
  const wavBlob = encodeWav16k(merged, audioCtx.sampleRate);
  busy = true;
  document.getElementById('vadState').textContent = '⏳ 识别+合成中...';
  try {
    const fd = new FormData();
    fd.append('audio', wavBlob, 'mic.wav');
    fd.append('speed_factor', document.getElementById('speedSlider').value);
    fd.append('vintage_mix', String(parseFloat(document.getElementById('mixSlider').value)/100.0));
    fd.append('streaming', '0');
    const t0 = performance.now();
    const r = await fetch('/api/asr_tts', {method:'POST', headers:authHeaders(), body:fd});
    if (r.status === 204) { addLog('(静音/无效片段跳过)'); return; }
    if (!r.ok) { addLog('请求失败: ' + await r.text()); return; }
    const asrText = decodeURIComponent(r.headers.get('X-ASR-Text') || '');
    const asrMs = r.headers.get('X-ASR-Ms') || '?';
    const blob = await r.blob();
    const totalMs = Math.round(performance.now() - t0);
    playWavBlob(blob, `ASR(${asrMs}ms): "${asrText}" | 总延迟 ${totalMs}ms`);
  } finally {
    busy = false;
    document.getElementById('vadState').textContent = autoVadOn ? '监听中...' : '待机';
  }
}

async function toggleAutoVad() {
  await ensureMic();
  if (audioCtx.state === 'suspended') await audioCtx.resume();
  autoVadOn = !autoVadOn;
  const b = document.getElementById('vadBtn');
  b.classList.toggle('active', autoVadOn);
  b.textContent = autoVadOn ? '⏹️ 停止自动说话' : '🎙️ 开启自动说话模式 (停顿自动变声)';
  document.getElementById('vadState').textContent = autoVadOn ? '监听中...' : '待机';
}

async function startPtt() {
  await ensureMic();
  if (audioCtx.state === 'suspended') await audioCtx.resume();
  speechChunks = [];
  pttOn = true;
  document.getElementById('vadState').textContent = '🔘 按住录音中...';
}
function stopPtt() {
  if (!pttOn) return;
  pttOn = false;
  const cap = speechChunks; speechChunks = [];
  if (cap.length > 2) uploadUtterance(cap);
  else document.getElementById('vadState').textContent = autoVadOn ? '监听中...' : '待机';
}
</script>
</body>
</html>
"""


def create_gateway_app(cfg: GatewayConfig) -> FastAPI:
    app = FastAPI(title="GPT-SoVITS Live Voice Changer Gateway", version="2.0.0")
    if not cfg.auth_token.strip():
        raise ValueError("An access token is required")

    asr = ASREngine(cfg)
    tts = GPTSoVITSProxy(cfg)
    rendered_html = WEB_CONSOLE_HTML.replace("__VOICE_NAME__", html.escape(cfg.voice_name or "AI 定制声线"))

    def verify_auth(request: Request, x_auth_token: Optional[str] = None) -> None:
        auth_header = request.headers.get("authorization", "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        supplied = x_auth_token or bearer
        if not secrets.compare_digest(supplied.encode(), cfg.auth_token.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing auth token")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(rendered_html)

    @app.get("/health")
    async def health(
        request: Request,
        x_auth_token: Optional[str] = Header(default=None),
    ):
        verify_auth(request, x_auth_token)
        gpu_name = "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass
        return {
            "ok": True,
            "voice_name": cfg.voice_name,
            "gpu": gpu_name,
            "asr_backend": asr.backend,
            "tts_backend": cfg.tts_backend,
            "model_version": cfg.model_version,
            "gptsovits_ready": tts.check_backend(),
            "ref_audio": Path(cfg.ref_audio_path).name if cfg.ref_audio_path else "",
            "sample_rate": cfg.tts_sample_rate,
        }

    @app.post("/api/tts_text")
    async def api_tts_text(
        payload: TTSTextPayload,
        request: Request,
        x_auth_token: Optional[str] = Header(default=None),
    ):
        verify_auth(request, x_auth_token)
        txt = (payload.text or "").strip()
        if not txt:
            raise HTTPException(status_code=400, detail="text must not be empty")

        if payload.streaming:
            def gen():
                yield build_wav_header(sample_rate=cfg.tts_sample_rate)
                mix = cfg.default_vintage_mix if payload.vintage_mix is None else payload.vintage_mix
                flt = StatefulBroadcastFilter(sr=cfg.tts_sample_rate, mix=mix) if mix > 0.01 else None
                for pcm_chunk in tts.stream_pcm16_chunks(
                    text=txt,
                    speed_factor=payload.speed_factor,
                    top_k=payload.top_k,
                    top_p=payload.top_p,
                    temperature=payload.temperature,
                    streaming=True,
                ):
                    if flt is not None:
                        f32 = np.frombuffer(pcm_chunk, dtype="<i2").astype(np.float32) / 32768.0
                        yield float32_to_pcm16_bytes(flt.process(f32))
                    else:
                        yield pcm_chunk

            return StreamingResponse(
                gen(),
                media_type="audio/wav",
                headers={"X-TTS-SampleRate": str(cfg.tts_sample_rate)},
            )

        wav_bytes = tts.synthesize_full_wav(
            text=txt,
            speed_factor=payload.speed_factor,
            top_k=payload.top_k,
            top_p=payload.top_p,
            temperature=payload.temperature,
            vintage_mix=payload.vintage_mix,
        )
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-TTS-SampleRate": str(cfg.tts_sample_rate)},
        )

    @app.post("/api/asr_tts")
    async def api_asr_tts(
        request: Request,
        audio: UploadFile = File(...),
        speed_factor: float = Form(default=1.0),
        top_k: int = Form(default=12),
        temperature: float = Form(default=0.85),
        vintage_mix: float = Form(default=0.15),
        streaming: int = Form(default=1),
        x_auth_token: Optional[str] = Header(default=None),
    ):
        verify_auth(request, x_auth_token)
        raw_bytes = await audio.read()
        if len(raw_bytes) < 100:
            return Response(status_code=204)

        try:
            audio_np, sr = wav_bytes_to_float32(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}") from exc

        text, asr_ms = await run_in_threadpool(asr.transcribe, audio_np, sr)
        if not text:
            return Response(
                status_code=204,
                headers={"X-ASR-Text": "", "X-ASR-Ms": f"{asr_ms:.1f}"},
            )

        headers = {
            "X-ASR-Text": urllib.parse.quote(text),
            "X-ASR-Ms": f"{asr_ms:.1f}",
            "X-TTS-SampleRate": str(cfg.tts_sample_rate),
        }

        if int(streaming) == 1:
            def stream_gen():
                yield build_wav_header(sample_rate=cfg.tts_sample_rate)
                flt = StatefulBroadcastFilter(sr=cfg.tts_sample_rate, mix=vintage_mix) if vintage_mix > 0.01 else None
                for pcm_chunk in tts.stream_pcm16_chunks(
                    text=text,
                    speed_factor=speed_factor,
                    top_k=top_k,
                    temperature=temperature,
                    streaming=True,
                ):
                    if flt is not None:
                        f32 = np.frombuffer(pcm_chunk, dtype="<i2").astype(np.float32) / 32768.0
                        yield float32_to_pcm16_bytes(flt.process(f32))
                    else:
                        yield pcm_chunk

            return StreamingResponse(stream_gen(), media_type="audio/wav", headers=headers)

        wav_bytes = tts.synthesize_full_wav(
            text=text,
            speed_factor=speed_factor,
            top_k=top_k,
            temperature=temperature,
            vintage_mix=vintage_mix,
        )
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    return app
