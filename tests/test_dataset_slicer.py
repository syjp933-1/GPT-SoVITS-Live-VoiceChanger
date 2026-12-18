import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from dataset_prep.prepare_cks_dataset import (
    detect_speech_islands,
    merge_clauses_into_clips,
    prepare_dataset,
    render_clip,
)


def test_synthetic_slicing_and_normalization(tmp_path):
    sr = 44100
    t1 = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False, dtype=np.float32)
    sil_short = np.zeros(int(0.4 * sr), dtype=np.float32)
    sil_long = np.zeros(int(3.0 * sr), dtype=np.float32)
    speech1 = 0.25 * np.sin(2 * np.pi * 220 * t1)
    speech2 = 0.25 * np.sin(2 * np.pi * 240 * t2)
    full = np.concatenate([sil_long[:sr], speech1, sil_short, speech2, sil_long, speech1, sil_long[:sr]])

    wav_in = tmp_path / "private_source_dir" / "private_recording.wav"
    wav_in.parent.mkdir()
    sf.write(str(wav_in), full, sr)

    res = prepare_dataset(str(wav_in), str(tmp_path / "out"), sr_out=32000, make_zip=True)
    assert res["num_slices"] >= 2
    assert res["output_sr"] == 32000
    assert Path(res["zip_path"]).exists()

    manifest = (tmp_path / "out" / "manifest.json").read_bytes()
    assert "source_audio" not in json.loads(manifest)
    with zipfile.ZipFile(res["zip_path"]) as bundle:
        assert bundle.read("manifest.json") == manifest
        for marker in (wav_in.parent.name, wav_in.stem, tmp_path.name):
            assert marker.encode("utf-8") not in manifest
            assert all(marker not in name for name in bundle.namelist())

    for s in res["slices"]:
        p = tmp_path / "out" / "slices" / s["filename"]
        data, out_sr = sf.read(str(p), dtype="float32")
        assert out_sr == 32000
        assert np.isfinite(data).all()
        assert np.max(np.abs(data)) <= 0.99


@pytest.mark.skipif(
    not (PROJ_ROOT / "dataset_prep" / "out" / "manifest.json").exists(),
    reason="Local dataset bundle not generated; run dataset_prep/prepare_cks_dataset.py first",
)
def test_real_cks_bundle_integrity():
    out_dir = PROJ_ROOT / "dataset_prep" / "out"
    manifest_p = out_dir / "manifest.json"
    zip_p = out_dir / "cks_slices_for_colab.zip"
    assert manifest_p.exists(), "Run prepare_cks_dataset.py first"
    assert zip_p.exists()

    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert m["num_slices"] >= 60
    assert m["output_sr"] == 32000
    assert 2.0 <= m["min_dur_sec"] <= m["max_dur_sec"] <= 9.8
    assert len(m["recommended_refs"]) == 3

    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "official_speech_1945.txt" in names
        assert "kit/server/gateway_core.py" in names
        assert "kit/colab/align_cks_transcript.py" in names
        assert "kit/colab/colab_realtime_gateway.py" in names
        assert f"slices/{m['recommended_refs'][0]['filename']}" in names
