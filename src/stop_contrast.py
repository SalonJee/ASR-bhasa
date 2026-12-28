"""Devanagari stop-contrast categorization for Nepali & Newari ASR error analysis."""

from __future__ import annotations

import jiwer

# Devanagari aspirated and breathy-voiced stops / affricates:
# Velar: ख (kh), घ (gh)
# Palatal/affricate: छ (chh), झ (jh)
# Retroflex: ठ (ṭh), ढ (ḍh)
# Dental: थ (th), ध (dh)
# Bilabial: फ (ph), भ (bh)
ASPIRATED_STOPS = set("खछठथफ")
BREATHY_STOPS = set("घझढधभ")
ASPIRATED_OR_BREATHY = ASPIRATED_STOPS | BREATHY_STOPS

# Unaspirated stops for reference if needed
PLAIN_STOPS = set("कगचजटडतदपब")


def has_aspirated_or_breathy(word: str) -> bool:
    return any(ch in ASPIRATED_OR_BREATHY for ch in word)


def has_breathy(word: str) -> bool:
    return any(ch in BREATHY_STOPS for ch in word)


def has_aspirated(word: str) -> bool:
    return any(ch in ASPIRATED_STOPS for ch in word)


def word_level_cer_breakdown(refs: list[str], preds: list[str]) -> dict:
    """Computes CER/accuracy broken down by stop-contrast word categories.

    Uses utterance-level alignment via jiwer.process_words to pair reference
    words with hypothesis words (when aligned; deletions count as empty pred).
    """
    categories = {
        "asp_or_breathy": {"refs": [], "preds": []},
        "breathy": {"refs": [], "preds": []},
        "aspirated": {"refs": [], "preds": []},
        "other": {"refs": [], "preds": []},
    }

    for ref, pred in zip(refs, preds):
        ref_words = ref.split()
        pred_words = pred.split()
        if not ref_words:
            continue
        out = jiwer.process_words(ref, pred)
        for chunk in out.alignments[0]:
            if chunk.type in ("equal", "substitute"):
                r_slice = ref_words[chunk.ref_start_idx : chunk.ref_end_idx]
                p_slice = pred_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
                for idx, rw in enumerate(r_slice):
                    pw = p_slice[idx] if idx < len(p_slice) else ""
                    _add_word(categories, rw, pw)
            elif chunk.type == "delete":
                for rw in ref_words[chunk.ref_start_idx : chunk.ref_end_idx]:
                    _add_word(categories, rw, "")

    results = {}
    for name, data in categories.items():
        if data["refs"]:
            cer = jiwer.cer(data["refs"], data["preds"])
            n_words = len(data["refs"])
        else:
            cer = None
            n_words = 0
        results[name] = {"n_words": n_words, "cer": cer}
    return results


def _add_word(categories: dict, ref_w: str, pred_w: str) -> None:
    if has_aspirated_or_breathy(ref_w):
        categories["asp_or_breathy"]["refs"].append(ref_w)
        categories["asp_or_breathy"]["preds"].append(pred_w)
        if has_breathy(ref_w):
            categories["breathy"]["refs"].append(ref_w)
            categories["breathy"]["preds"].append(pred_w)
        if has_aspirated(ref_w):
            categories["aspirated"]["refs"].append(ref_w)
            categories["aspirated"]["preds"].append(pred_w)
    else:
        categories["other"]["refs"].append(ref_w)
        categories["other"]["preds"].append(pred_w)


# Place-of-articulation 4-way laryngeal series:
# (voiceless plain, voiceless aspirated, voiced plain, breathy-voiced)
STOP_SERIES: dict[str, tuple[str, str, str, str]] = {
    "velar": ("क", "ख", "ग", "घ"),
    "palatal": ("च", "छ", "ज", "झ"),
    "retroflex": ("ट", "ठ", "ड", "ढ"),
    "dental": ("त", "थ", "द", "ध"),
    "bilabial": ("प", "फ", "ब", "भ"),
}
ALL_FOUR_WAY_STOPS: dict[str, tuple[str, int]] = {
    ch: (place, idx) for place, tup in STOP_SERIES.items() for idx, ch in enumerate(tup)
}
LARYNGEAL_LABELS = ("plain_vl", "asp_vl", "plain_vd", "breathy_vd")


def four_way_stop_confusion(refs: list[str], preds: list[str]) -> dict:
    """Computes character-level 4-way stop accuracy and key confusion counts.

    Tracks:
    - Exact match rate for each of the 4 laryngeal categories
    - Specific confusion pairs highlighted in prior Nepali ASR literature
      (Regmi & Bal, 2021): छ->च, भ->ब, घ->ग, plus overall asp<->plain & breathy<->voiced.
    - Full 4x4 laryngeal confusion matrix (rows=ref, cols=hyp).
    """
    matrix = {r: {c: 0 for c in LARYNGEAL_LABELS} for r in LARYNGEAL_LABELS}
    totals = {r: 0 for r in LARYNGEAL_LABELS}
    correct = {r: 0 for r in LARYNGEAL_LABELS}
    deleted = {r: 0 for r in LARYNGEAL_LABELS}
    other_sub = {r: 0 for r in LARYNGEAL_LABELS}
    key_pairs = {
        "छ->च": 0, "च->छ": 0,
        "भ->ब": 0, "ब->भ": 0,
        "घ->ग": 0, "ग->घ": 0,
        "ख->क": 0, "क->ख": 0,
        "थ->त": 0, "त->थ": 0,
        "ध->द": 0, "द->ध": 0,
        "फ->प": 0, "प->फ": 0,
        "झ->ज": 0, "ज->झ": 0,
    }

    for ref, pred in zip(refs, preds):
        if not ref:
            continue
        out = jiwer.process_characters(ref, pred)
        for chunk in out.alignments[0]:
            r_seg = ref[chunk.ref_start_idx : chunk.ref_end_idx]
            p_seg = pred[chunk.hyp_start_idx : chunk.hyp_end_idx]
            if chunk.type == "equal":
                for rc in r_seg:
                    if rc in ALL_FOUR_WAY_STOPS:
                        _, r_idx = ALL_FOUR_WAY_STOPS[rc]
                        rl = LARYNGEAL_LABELS[r_idx]
                        totals[rl] += 1
                        correct[rl] += 1
                        matrix[rl][rl] += 1
            elif chunk.type == "delete":
                for rc in r_seg:
                    if rc in ALL_FOUR_WAY_STOPS:
                        _, r_idx = ALL_FOUR_WAY_STOPS[rc]
                        rl = LARYNGEAL_LABELS[r_idx]
                        totals[rl] += 1
                        deleted[rl] += 1
            elif chunk.type == "substitute":
                for i, rc in enumerate(r_seg):
                    if rc not in ALL_FOUR_WAY_STOPS:
                        continue
                    r_place, r_idx = ALL_FOUR_WAY_STOPS[rc]
                    rl = LARYNGEAL_LABELS[r_idx]
                    totals[rl] += 1
                    pc = p_seg[i] if i < len(p_seg) else ""
                    if pc == rc:
                        correct[rl] += 1
                        matrix[rl][rl] += 1
                    elif pc == "":
                        deleted[rl] += 1
                    elif pc in ALL_FOUR_WAY_STOPS:
                        p_place, p_idx = ALL_FOUR_WAY_STOPS[pc]
                        pl = LARYNGEAL_LABELS[p_idx]
                        if p_place == r_place:
                            matrix[rl][pl] += 1
                        else:
                            other_sub[rl] += 1
                        pair_key = f"{rc}->{pc}"
                        if pair_key in key_pairs:
                            key_pairs[pair_key] += 1
                    else:
                        other_sub[rl] += 1

    per_category_acc = {
        rl: (correct[rl] / totals[rl] if totals[rl] > 0 else None)
        for rl in LARYNGEAL_LABELS
    }
    return {
        "totals": totals,
        "correct": correct,
        "deleted": deleted,
        "other_sub": other_sub,
        "accuracy": per_category_acc,
        "laryngeal_matrix": matrix,
        "key_pairs": key_pairs,
    }
