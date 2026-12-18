"""
align_cks_transcript.py — Phonetic-aware alignment between ASR transcripts of
Chiang Kai-shek's 1945 Victory Speech (Ningbo/Fenghua Mandarin) and the official
historical text, producing a high-accuracy GPT-SoVITS training `.list` file.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_PUNCT_RE = re.compile(r"[，。！？、；：“”‘’（）《》【】—…,.!?;:\"'()\s]+")


def normalize_zh_chars(text: str) -> str:
    return _PUNCT_RE.sub("", text.strip())


def _normalize_fenghua_pinyin(py: str) -> str:
    """
    Collapse common Wu/Ningbo/Fenghua Mandarin phonetic mergers so ASR confusion
    (e.g. zh/z, ch/c, sh/s, ing/in, eng/en, n/l, h/f) still aligns strongly.
    """
    p = py.lower()
    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if p.startswith(a):
            p = b + p[len(a) :]
            break
    if p.startswith("l"):
        p = "n" + p[1:]
    if p.startswith("hu") or p.startswith("f"):
        p = "f" + p[1:] if p.startswith("f") else p
    if p.endswith("ing"):
        p = p[:-1]
    elif p.endswith("eng"):
        p = p[:-1]
    elif p.endswith("ang"):
        p = p[:-1]
    return p


def text_to_phonetic_tokens(text: str) -> List[str]:
    chars = list(normalize_zh_chars(text))
    if not chars:
        return []
    try:
        from pypinyin import Style, lazy_pinyin

        pinyins = lazy_pinyin("".join(chars), style=Style.NORMAL, errors=lambda x: list(x))
        if len(pinyins) == len(chars):
            return [_normalize_fenghua_pinyin(p) for p in pinyins]
    except Exception:
        pass
    return chars


@dataclass
class OfficialSentence:
    raw: str
    clean: str
    phonetic: List[str]


@dataclass
class AlignedItem:
    wav_path: str
    speaker: str
    lang: str
    asr_text: str
    final_text: str
    source: str  # "official_aligned" | "asr_kept"
    similarity: float


def load_official_clauses(official_txt_path: str | Path) -> List[OfficialSentence]:
    """Split official speech into clause-level units so partial clips align cleanly."""
    raw_lines = Path(official_txt_path).read_text(encoding="utf-8").splitlines()
    clauses: List[OfficialSentence] = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        # Split on major punctuation while keeping punctuation on each clause
        parts = re.split(r"(?<=[，。！？；：])", line)
        for p in parts:
            p = p.strip()
            clean = normalize_zh_chars(p)
            if len(clean) >= 2:
                clauses.append(
                    OfficialSentence(raw=p, clean=clean, phonetic=text_to_phonetic_tokens(clean))
                )
    return clauses


def _phonetic_similarity(a: List[str], b: List[str]) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def align_asr_list_with_official(
    slice_asr_pairs: List[Tuple[str, str]],
    official_txt_path: str | Path,
    speaker: str = "蒋介石",
    lang: str = "zh",
    min_similarity: float = 0.58,
) -> List[AlignedItem]:
    """
    Sequentially align ordered slice ASR outputs against official speech clauses.
    A slice may span 1 to 4 adjacent official clauses; cursor moves monotonically forward
    with a small lookahead window so skipped/unmatched slices never poison later ones.
    """
    clauses = load_official_clauses(official_txt_path)
    results: List[AlignedItem] = []
    cursor = 0
    n_clauses = len(clauses)

    for wav_path, asr_raw in slice_asr_pairs:
        asr_raw = (asr_raw or "").strip()
        asr_clean = normalize_zh_chars(asr_raw)
        if not asr_clean or not clauses:
            results.append(
                AlignedItem(wav_path, speaker, lang, asr_raw, asr_raw, "asr_kept", 0.0)
            )
            continue

        asr_phon = text_to_phonetic_tokens(asr_clean)
        best_score = -1.0
        best_span: Optional[Tuple[int, int]] = None

        # Search forward from cursor (allow skipping up to 6 clauses or slight backtrack 1)
        start_lo = max(0, cursor - 1)
        start_hi = min(n_clauses, cursor + 8)
        for i in range(start_lo, start_hi):
            comb_phon: List[str] = []
            comb_len = 0
            for j in range(i, min(n_clauses, i + 6)):
                comb_phon.extend(clauses[j].phonetic)
                comb_len += len(clauses[j].clean)
                len_ratio = comb_len / max(len(asr_clean), 1)
                if len_ratio < 0.55:
                    continue
                if len_ratio > 1.75:
                    break
                sim = _phonetic_similarity(asr_phon, comb_phon)
                # Slight preference for staying close to sequential cursor
                dist_penalty = 0.015 * max(0, i - cursor)
                score = sim - dist_penalty
                if score > best_score:
                    best_score = score
                    best_span = (i, j + 1)

        if best_span is not None:
            i0, i1 = best_span
            matched_phon = []
            matched_raw = []
            for k in range(i0, i1):
                matched_phon.extend(clauses[k].phonetic)
                matched_raw.append(clauses[k].raw)
            true_sim = _phonetic_similarity(asr_phon, matched_phon)
            candidate = "".join(matched_raw)
            cand_clean = normalize_zh_chars(candidate)
            len_ratio = len(cand_clean) / max(len(asr_clean), 1)
            if true_sim >= min_similarity and 0.60 <= len_ratio <= 1.60:
                cursor = i1
                results.append(
                    AlignedItem(
                        wav_path,
                        speaker,
                        lang,
                        asr_raw,
                        candidate,
                        "official_aligned",
                        round(true_sim, 3),
                    )
                )
                continue

        results.append(
            AlignedItem(
                wav_path,
                speaker,
                lang,
                asr_raw,
                asr_raw,
                "asr_kept",
                round(max(0.0, best_score), 3),
            )
        )

    return results


def write_gptsovits_list(items: List[AlignedItem], out_list_path: str | Path) -> Dict[str, int]:
    lines: List[str] = []
    aligned_cnt = 0
    kept_cnt = 0
    for it in items:
        txt = (it.final_text or it.asr_text).replace("|", " ").strip()
        if not txt:
            continue
        lines.append(f"{it.wav_path}|{it.speaker}|{it.lang}|{txt}")
        if it.source == "official_aligned":
            aligned_cnt += 1
        else:
            kept_cnt += 1
    Path(out_list_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"total": len(lines), "official_aligned": aligned_cnt, "asr_kept": kept_cnt}
