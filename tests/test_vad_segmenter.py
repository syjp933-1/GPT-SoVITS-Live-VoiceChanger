import sys
from pathlib import Path

import numpy as np

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from client.vad_engine import StreamingVAD, VADConfig


def test_vad_pause_trigger_and_preroll():
    sr = 16000
    frame = 320  # 20ms
    vad = StreamingVAD(VADConfig(sample_rate=sr, frame_ms=20, end_silence_sec=0.8, min_speech_sec=0.3))

    quiet = (0.0005 * np.random.default_rng(0).standard_normal(frame)).astype(np.float32)
    t_speech = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    loud = (0.25 * np.sin(2 * np.pi * 200 * t_speech)).astype(np.float32)

    # 0.5s background
    for _ in range(25):
        assert vad.feed(quiet) is None

    # 0.6s speech
    emitted = None
    for i in range(0, len(loud), frame):
        out = vad.feed(loud[i : i + frame])
        if out is not None:
            emitted = out
    assert emitted is None
    assert vad.get_status().in_speech is True

    # 0.9s pause -> should emit once around 0.8s
    for _ in range(45):
        out = vad.feed(quiet)
        if out is not None:
            emitted = out
            break
    assert emitted is not None
    # Includes pre-roll + 0.6s speech
    assert len(emitted) / sr >= 0.75


def test_vad_muted_and_ptt_flush():
    sr = 16000
    frame = 320
    vad = StreamingVAD(VADConfig(sample_rate=sr, frame_ms=20, end_silence_sec=1.0, min_speech_sec=0.25))
    loud = (0.25 * np.ones(frame, dtype=np.float32))

    # Muted ignores loud speech
    vad.set_muted(True)
    for _ in range(20):
        assert vad.feed(loud) is None
    assert vad.get_status().in_speech is False

    # Unmuted captures speech and flush() emits immediately without waiting for silence
    vad.set_muted(False)
    for _ in range(20):  # 0.4s
        assert vad.feed(loud) is None
    flushed = vad.flush()
    assert flushed is not None
    assert len(flushed) / sr >= 0.4
