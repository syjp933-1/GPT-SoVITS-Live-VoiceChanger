import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from colab.align_cks_transcript import align_asr_list_with_official, write_gptsovits_list


def test_fenghua_accent_asr_alignment(tmp_path):
    official = PROJ_ROOT / "dataset_prep" / "official_speech_1945.txt"
    # Simulated ASR errors typical of Ningbo/Fenghua Mandarin:
    # - 前国居民同袍们 -> 全国军民同胞们，
    # - 今天我们生利了 -> 今天我们胜利了。
    # - 毫无关联的一句话 -> should remain asr_kept
    pairs = [
        ("/slices/cks_001.wav", "前国居民同袍们，前世界爱好和平的人士们。"),
        ("/slices/cks_002.wav", "今天我们生利了。"),
        ("/slices/cks_003.wav", "兄弟们集合推高地不要送人头。"),
    ]
    aligned = align_asr_list_with_official(pairs, official, min_similarity=0.56)
    assert len(aligned) == 3
    assert aligned[0].source == "official_aligned"
    assert "全国军民同胞们" in aligned[0].final_text
    assert aligned[1].source == "official_aligned"
    assert "今天我们胜利了" in aligned[1].final_text
    assert aligned[2].source == "asr_kept"
    assert aligned[2].final_text == "兄弟们集合推高地不要送人头。"

    out_list = tmp_path / "cks.list"
    stats = write_gptsovits_list(aligned, out_list)
    assert stats == {"total": 3, "official_aligned": 2, "asr_kept": 1}
    lines = out_list.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("/slices/cks_001.wav|蒋介石|zh|")
