"""
prepare_cks_dataset.py — Prepare high-quality 32 kHz mono slices from Chiang Kai-shek's
9m24s clean master recording for GPT-SoVITS v2ProPlus fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
from scipy import signal


DEFAULT_MASTER_WAV = os.environ.get("CKS_MASTER_AUDIO", "dataset_prep/raw/master_clean.wav")
DEFAULT_MASTER_FLAC = "dataset_prep/raw/master_clean.flac"


@dataclass
class SliceInfo:
    filename: str
    start_sec: float
    end_sec: float
    duration_sec: float
    rms_db: float
    peak_db: float
    snr_est_db: float
    score: float


def compute_frame_rms_db(audio: np.ndarray, sr: int, hop_sec: float = 0.02) -> Tuple[np.ndarray, int]:
    hop = max(1, int(round(sr * hop_sec)))
    n_frames = len(audio) // hop
    if n_frames == 0:
        return np.array([-100.0], dtype=np.float32), hop
    trimmed = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    return (20.0 * np.log10(np.maximum(rms, 1e-7))).astype(np.float32), hop


def detect_speech_islands(
    audio: np.ndarray,
    sr: int,
    active_db: float = -39.0,
    release_db: float = -43.5,
    bridge_gap_sec: float = 0.42,
    pad_sec: float = 0.12,
    min_island_sec: float = 0.35,
) -> List[Tuple[float, float]]:
    """Detect speech intervals with hysteresis and short-gap bridging."""
    hop_sec = 0.02
    rms_db, _ = compute_frame_rms_db(audio, sr, hop_sec=hop_sec)
    n = len(rms_db)

    # Adaptive floor safeguard in case input gain varies
    floor_db = float(np.percentile(rms_db, 10))
    speech_p80 = float(np.percentile(rms_db, 80))
    if speech_p80 - floor_db > 15.0:
        active_db = max(active_db, floor_db + 16.0)
        release_db = max(release_db, floor_db + 12.0)

    # Hysteresis state machine
    active = np.zeros(n, dtype=bool)
    in_speech = False
    for i in range(n):
        if not in_speech and rms_db[i] >= active_db:
            in_speech = True
        elif in_speech and rms_db[i] < release_db:
            in_speech = False
        active[i] = in_speech

    # Bridge short silences inside phrases
    max_gap_frames = int(round(bridge_gap_sec / hop_sec))
    raw_segs: List[Tuple[int, int]] = []
    start_idx = -1
    last_on = -1
    for i, flag in enumerate(active):
        if flag:
            if start_idx < 0:
                start_idx = i
            last_on = i
        else:
            if start_idx >= 0 and (i - last_on) > max_gap_frames:
                raw_segs.append((start_idx, last_on + 1))
                start_idx = -1
    if start_idx >= 0:
        raw_segs.append((start_idx, last_on + 1))

    dur_total = len(audio) / float(sr)
    islands: List[Tuple[float, float]] = []
    for s_idx, e_idx in raw_segs:
        t0 = max(0.0, s_idx * hop_sec - pad_sec)
        t1 = min(dur_total, e_idx * hop_sec + pad_sec)
        if (t1 - t0) >= min_island_sec:
            islands.append((t0, t1))
    return islands


def split_long_island(
    audio: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    max_dur: float = 8.8,
    target_dur: float = 6.0,
) -> List[Tuple[float, float]]:
    """Split an overly long continuous segment at its quietest internal dip."""
    if (t1 - t0) <= max_dur:
        return [(t0, t1)]

    hop_sec = 0.02
    seg = audio[int(t0 * sr) : int(t1 * sr)]
    rms_db, _ = compute_frame_rms_db(seg, sr, hop_sec=hop_sec)
    # Smooth envelope slightly so we don't split inside a single plosive stop
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smooth_db = np.convolve(rms_db, kernel, mode="same")

    lo_idx = max(1, int(3.0 / hop_sec))
    hi_idx = min(len(smooth_db) - 2, int(max_dur / hop_sec))
    if hi_idx <= lo_idx:
        mid = t0 + (t1 - t0) * 0.5
        return split_long_island(audio, sr, t0, mid, max_dur, target_dur) + split_long_island(
            audio, sr, mid, t1, max_dur, target_dur
        )

    # Prefer split near target_dur weighted by lowest energy
    rel_times = np.arange(lo_idx, hi_idx) * hop_sec
    penalty = 1.5 * np.abs(rel_times - target_dur)
    best_rel = lo_idx + int(np.argmin(smooth_db[lo_idx:hi_idx] + penalty))
    split_t = t0 + best_rel * hop_sec
    return [(t0, min(t1, split_t + 0.08))] + split_long_island(
        audio, sr, max(t0, split_t - 0.05), t1, max_dur, target_dur
    )


def merge_clauses_into_clips(
    audio: np.ndarray,
    sr: int,
    islands: List[Tuple[float, float]],
    min_dur: float = 2.6,
    max_dur: float = 8.4,
    max_merge_gap: float = 1.35,
) -> List[List[Tuple[float, float]]]:
    """
    Group adjacent speech islands into multi-clause clips of 2.6s~8.4s.
    Each returned item is a list of (t0, t1) intervals to concatenate with short natural pauses.
    """
    expanded: List[Tuple[float, float]] = []
    for t0, t1 in islands:
        expanded.extend(split_long_island(audio, sr, t0, t1, max_dur=max_dur))

    groups: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    cur_dur = 0.0

    for seg in expanded:
        seg_dur = seg[1] - seg[0]
        if not cur:
            cur = [seg]
            cur_dur = seg_dur
            continue

        gap = seg[0] - cur[-1][1]
        # Keep natural pause up to 0.35s when joining across longer breaths
        effective_gap = min(max(0.0, gap), 0.35)
        projected = cur_dur + effective_gap + seg_dur
        if (cur_dur < min_dur and projected <= max_dur + 0.8) or (
            gap <= max_merge_gap and projected <= max_dur
        ):
            cur.append(seg)
            cur_dur = projected
        else:
            groups.append(cur)
            cur = [seg]
            cur_dur = seg_dur

    if cur:
        if groups and cur_dur < 1.8:
            # Merge tiny trailing island if total stays reasonable
            last_dur = sum(b - a for a, b in groups[-1]) + 0.25 * (len(groups[-1]) - 1)
            if last_dur + 0.3 + cur_dur <= max_dur + 1.0:
                groups[-1].extend(cur)
            else:
                groups.append(cur)
        else:
            groups.append(cur)

    return groups


def render_clip(
    audio: np.ndarray,
    sr_in: int,
    sr_out: int,
    intervals: List[Tuple[float, float]],
    target_peak: float = 0.84,
) -> np.ndarray:
    """Extract intervals, join long pauses smoothly at 0.30s, resample to 32kHz, normalize."""
    pieces: List[np.ndarray] = []
    pause_samples = int(round(0.28 * sr_in))
    fade_len = int(round(0.015 * sr_in))

    for idx, (t0, t1) in enumerate(intervals):
        s0 = max(0, int(round(t0 * sr_in)))
        s1 = min(len(audio), int(round(t1 * sr_in)))
        chunk = audio[s0:s1].astype(np.float32, copy=True)
        if len(chunk) == 0:
            continue
        chunk -= float(np.mean(chunk))
        fl = min(fade_len, len(chunk) // 4)
        if fl > 1:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fl))).astype(np.float32)
            chunk[:fl] *= ramp
            chunk[-fl:] *= ramp[::-1]
        if idx > 0:
            gap_sec = t0 - intervals[idx - 1][1]
            n_gap = int(round(min(max(0.12, gap_sec), 0.32) * sr_in))
            pieces.append(np.zeros(max(pause_samples // 2, n_gap), dtype=np.float32))
        pieces.append(chunk)

    if not pieces:
        return np.zeros(0, dtype=np.float32)

    joined = np.concatenate(pieces)
    if sr_in != sr_out:
        g = int(np.gcd(sr_in, sr_out))
        joined = signal.resample_poly(joined, sr_out // g, sr_in // g).astype(np.float32)

    # Gentle 70Hz high-pass to guarantee zero subsonic DC rumble
    sos = signal.butter(4, 70.0 / (0.5 * sr_out), btype="highpass", output="sos")
    joined = signal.sosfiltfilt(sos, joined).astype(np.float32)

    # Add 0.12s clean lead/tail silence padding for GPT-SoVITS acoustic boundaries
    pad = np.zeros(int(round(0.12 * sr_out)), dtype=np.float32)
    joined = np.concatenate([pad, joined, pad])

    peak = float(np.max(np.abs(joined)))
    if peak > 1e-5:
        joined = joined * (target_peak / peak)
    return np.clip(joined, -0.99, 0.99).astype(np.float32)


def prepare_dataset(
    input_audio_path: str,
    out_dir: str,
    sr_out: int = 32000,
    make_zip: bool = True,
) -> dict:
    in_path = Path(input_audio_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Master audio not found: {in_path}")

    out_root = Path(out_dir)
    slices_dir = out_root / "slices"
    refs_dir = out_root / "refs"
    slices_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    # Clean old outputs
    for d in (slices_dir, refs_dir):
        for old in d.glob("*.wav"):
            old.unlink()

    audio, sr_in = sf.read(str(in_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    audio = audio - float(np.mean(audio))

    islands = detect_speech_islands(audio, sr_in)
    groups = merge_clauses_into_clips(audio, sr_in, islands)

    # Estimate global floor for SNR scoring
    rms_all, _ = compute_frame_rms_db(audio, sr_in)
    global_floor = float(np.percentile(rms_all, 8))

    infos: List[SliceInfo] = []
    for idx, grp in enumerate(groups, start=1):
        wav_32k = render_clip(audio, sr_in, sr_out, grp)
        dur = len(wav_32k) / float(sr_out)
        if dur < 1.5:
            continue
        fname = f"cks_{idx:03d}.wav"
        fpath = slices_dir / fname
        sf.write(str(fpath), wav_32k, sr_out, subtype="PCM_16")

        clip_rms = float(20.0 * np.log10(max(float(np.sqrt(np.mean(wav_32k * wav_32k))), 1e-6)))
        clip_peak = float(20.0 * np.log10(max(float(np.max(np.abs(wav_32k))), 1e-6)))

        # Original segment voice SNR estimate
        s0 = int(round(grp[0][0] * sr_in))
        s1 = int(round(grp[-1][1] * sr_in))
        orig_seg = audio[s0:s1]
        seg_frames, _ = compute_frame_rms_db(orig_seg, sr_in)
        snr_est = float(np.percentile(seg_frames, 85) - global_floor)

        # Ideal reference clip: 4.2s ~ 6.2s, high SNR, strong average energy
        dur_penalty = abs(dur - 5.2) * 1.8
        score = snr_est + (clip_rms + 25.0) * 0.5 - dur_penalty

        infos.append(
            SliceInfo(
                filename=fname,
                start_sec=round(grp[0][0], 3),
                end_sec=round(grp[-1][1], 3),
                duration_sec=round(dur, 3),
                rms_db=round(clip_rms, 2),
                peak_db=round(clip_peak, 2),
                snr_est_db=round(snr_est, 2),
                score=round(score, 2),
            )
        )

    # Pick top 3 diverse reference audio candidates (between 3.8s and 7.2s)
    ref_candidates = [x for x in infos if 3.8 <= x.duration_sec <= 7.2]
    if len(ref_candidates) < 3:
        ref_candidates = list(infos)
    ref_candidates.sort(key=lambda x: x.score, reverse=True)
    selected_refs = ref_candidates[:3]
    for rank, ref_item in enumerate(selected_refs, start=1):
        src = slices_dir / ref_item.filename
        dst = refs_dir / f"ref_{rank:02d}_{ref_item.filename}"
        dst.write_bytes(src.read_bytes())

    durs = [x.duration_sec for x in infos]
    summary = {
        "source_sr": int(sr_in),
        "source_duration_sec": round(len(audio) / float(sr_in), 2),
        "output_sr": sr_out,
        "num_slices": len(infos),
        "total_slice_duration_sec": round(sum(durs), 2),
        "min_dur_sec": round(min(durs), 2) if durs else 0.0,
        "median_dur_sec": round(float(np.median(durs)), 2) if durs else 0.0,
        "max_dur_sec": round(max(durs), 2) if durs else 0.0,
        "recommended_refs": [asdict(x) for x in selected_refs],
        "slices": [asdict(x) for x in infos],
    }

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Copy official 1945 transcript & kit files into Colab zip
    proj_root = Path(__file__).resolve().parent.parent
    official_txt = Path(__file__).resolve().parent / "official_speech_1945.txt"
    kit_files = [
        ("kit/server/__init__.py", proj_root / "server" / "__init__.py"),
        ("kit/server/dsp_polish.py", proj_root / "server" / "dsp_polish.py"),
        ("kit/server/gateway_core.py", proj_root / "server" / "gateway_core.py"),
        ("kit/colab/align_cks_transcript.py", proj_root / "colab" / "align_cks_transcript.py"),
        ("kit/colab/colab_realtime_gateway.py", proj_root / "colab" / "colab_realtime_gateway.py"),
    ]
    zip_path = out_root / "cks_slices_for_colab.zip"
    if make_zip:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for wav in sorted(slices_dir.glob("*.wav")):
                zf.write(wav, arcname=f"slices/{wav.name}")
            for ref in sorted(refs_dir.glob("*.wav")):
                zf.write(ref, arcname=f"refs/{ref.name}")
            zf.write(manifest_path, arcname="manifest.json")
            if official_txt.exists():
                zf.write(official_txt, arcname="official_speech_1945.txt")
            for arc, src_path in kit_files:
                if src_path.exists():
                    zf.write(src_path, arcname=arc)
        summary["zip_path"] = str(zip_path)
        summary["zip_size_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice and normalize clean single-speaker audio for GPT-SoVITS.")
    default_in = DEFAULT_MASTER_WAV if os.path.exists(DEFAULT_MASTER_WAV) else DEFAULT_MASTER_FLAC
    parser.add_argument("--input", default=default_in, help="Path to clean master WAV/FLAC audio.")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "out"),
        help="Output directory for slices and zip.",
    )
    parser.add_argument("--sr", type=int, default=32000, help="Target sample rate (32000 for GPT-SoVITS).")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating Colab zip.")
    args = parser.parse_args()

    res = prepare_dataset(args.input, args.out, sr_out=args.sr, make_zip=not args.no_zip)
    print(
        f"Prepared {res['num_slices']} slices | total={res['total_slice_duration_sec']}s | "
        f"dur=[{res['min_dur_sec']}s, med={res['median_dur_sec']}s, max={res['max_dur_sec']}s]"
    )
    print("Top recommended refs:", [r["filename"] for r in res["recommended_refs"]])
    if "zip_path" in res:
        print(f"Colab bundle: {res['zip_path']} ({res['zip_size_mb']} MB)")


if __name__ == "__main__":
    main()
