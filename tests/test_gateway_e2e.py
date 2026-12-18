import io
import queue
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import uvicorn
from fastapi.testclient import TestClient

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from client.cks_voice_client import ClientEngine, encode_wav16k_bytes
from server.dsp_polish import StatefulBroadcastFilter, apply_vintage_broadcast_polish
from server.gateway_core import GatewayConfig, clean_asr_text, create_gateway_app


def test_clean_asr_text():
    assert clean_asr_text("<|zh|><|NEUTRAL|><|Speech|><|withitn|>全国军民同胞们！") == "全国军民同胞们！"
    assert clean_asr_text("<|zh|><|nospeech|>  。。。 ") == ""


def test_random_tokens_and_client_privacy():
    import pytest
    from client.cks_voice_client import clean_server_url
    from server.gateway_core import resolve_access_token

    first = GatewayConfig().auth_token
    assert len(first) >= 24
    assert first != GatewayConfig().auth_token
    assert resolve_access_token(" ") != first
    assert resolve_access_token(first) == first
    with pytest.raises(ValueError):
        resolve_access_token("1234")
    with pytest.raises(ValueError):
        create_gateway_app(GatewayConfig(auth_token=""))
    assert clean_server_url("https://example.org/app?token=secret#test") == "https://example.org/app"
    assert clean_server_url("file:///test") == ""


def test_gateway_endpoints_and_auth():
    cfg = GatewayConfig(
        asr_backend="mock",
        tts_backend="mock",
        auth_token="mock-test-only-token",
        voice_name="DemoVoice<Test>",
    )
    app = create_gateway_app(cfg)
    client = TestClient(app)

    # Web console loads with escaped custom voice name
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "实时 AI 变声工作台" in r_home.text
    assert "DemoVoice&lt;Test&gt;" in r_home.text
    assert "DemoVoice<Test>" not in r_home.text

    # Auth required when token configured
    assert client.get("/health").status_code == 401
    assert client.get("/health", params={"token": cfg.auth_token}).status_code == 401
    assert client.get("/health", headers={"X-Auth-Token": "wrong"}).status_code == 401
    assert client.get("/health", headers={"Authorization": f"Bearer {cfg.auth_token}"}).status_code == 200
    r_ok = client.get("/health", headers={"X-Auth-Token": "mock-test-only-token"})
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert r_ok.json()["voice_name"] == "DemoVoice<Test>"

    # Full WAV text-to-speech
    r_tts = client.post(
        "/api/tts_text",
        headers={"X-Auth-Token": "mock-test-only-token"},
        json={"text": "优势在我，稳住阵线！", "streaming": False, "vintage_mix": 0.2},
    )
    assert r_tts.status_code == 200
    wav, sr = sf.read(io.BytesIO(r_tts.content), dtype="float32")
    assert sr == 32000
    assert len(wav) > 8000

    # ASR + TTS streaming
    mic_wav = encode_wav16k_bytes(0.2 * np.ones(8000, dtype=np.float32), 16000)
    r_asr = client.post(
        "/api/asr_tts",
        headers={"X-Auth-Token": "mock-test-only-token"},
        files={"audio": ("mic.wav", mic_wav, "audio/wav")},
        data={"streaming": "1", "vintage_mix": "0.15"},
    )
    assert r_asr.status_code == 200
    assert r_asr.content[:4] == b"RIFF"
    asr_txt = urllib.parse.unquote(r_asr.headers.get("X-ASR-Text", ""))
    assert "全国军民同胞们" in asr_txt
    pcm = r_asr.content[44:]
    assert len(pcm) > 4000 and len(pcm) % 2 == 0


def test_stateful_filter_continuous():
    sr = 32000
    t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)
    x = 0.4 * np.sin(2 * np.pi * 300 * t)
    flt = StatefulBroadcastFilter(sr=sr, mix=0.3)
    y1 = flt.process(x[:4096])
    y2 = flt.process(x[4096:8192])
    assert np.isfinite(y1).all() and np.isfinite(y2).all()
    assert abs(float(y2[0]) - float(y1[-1])) < 0.08
    y_full = apply_vintage_broadcast_polish(x, sr=sr, mix=0.3)
    assert np.max(np.abs(y_full)) <= 0.98


def test_live_http_streaming_with_client_engine():
    cfg = GatewayConfig(asr_backend="mock", tts_backend="mock", auth_token="mock-test-only-token")
    app = create_gateway_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=18765, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        # Wait for startup
        for _ in range(30):
            try:
                if requests.get("http://127.0.0.1:18765/health", headers={"X-Auth-Token": "mock-test-only-token"}, timeout=0.5).ok:
                    break
            except Exception:
                time.sleep(0.1)

        ui_q: queue.Queue = queue.Queue()
        eng = ClientEngine(ui_q)
        eng.server_url = "http://127.0.0.1:18765"
        eng.auth_token = "mock-test-only-token"
        h = eng.check_health()
        assert h["ok"] is True

        # Capture audio pushed to player without opening hardware audio streams
        pushed = []
        eng.player.push_audio = lambda arr, src_sr=32000: pushed.append((len(arr), src_sr))
        eng._run_asr_tts_request(0.2 * np.ones(8000, dtype=np.float32))
        assert len(pushed) >= 1
        assert all(sr == 32000 for _, sr in pushed)
        assert eng._last_wav_bytes is not None and eng._last_wav_bytes[:4] == b"RIFF"
    finally:
        server.should_exit = True
        th.join(timeout=3.0)
