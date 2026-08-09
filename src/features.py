"""
Pairwise comparison features.

Given (payer_name, candidate_name) plus a little account context, produce the
feature vector both scorers consume. Every feature is deterministic and
explainable - there are no learned embeddings anywhere in this file.

FEATURE_NAMES is the canonical ordered list. The Streamlit UI reads it to show
exactly what goes into the model, so keep it in sync with build_features().
"""
from __future__ import annotations

import jellyfish
from rapidfuzz import fuzz

from .normalization import (
    basic_clean,
    is_initial,
    looks_corporate,
    normalize,
    normalize_sorted,
    split_name,
    tokens,
)

FEATURE_NAMES = [
    "jw_full",
    "jw_sorted",
    "jw_forename",
    "jw_surname",
    "lev_ratio_full",
    "token_sort_ratio",
    "token_set_ratio",
    "partial_ratio",
    "exact_raw",
    "exact_normalized",
    "exact_sorted",
    "surname_exact",
    "forename_exact",
    "forename_initial_match",
    "surname_initial_match",
    "any_initial_used",
    "soundex_match_surname",
    "metaphone_match_surname",
    "soundex_match_full",
    "token_overlap_ratio",
    "token_containment",
    "n_tokens_payer",
    "n_tokens_candidate",
    "token_count_delta",
    "len_delta_norm",
    "surname_tf_weight",
    "payer_is_corporate",
    "candidate_is_corporate",
    "remit_name_agreement",
    "account_fragment_match",
    "payer_account_seen_before",
    "payer_name_seen_before_count",
]


def _safe_jw(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(jellyfish.jaro_winkler_similarity(a, b))


def _safe_soundex(s: str) -> str:
    try:
        return jellyfish.soundex(s) if s else ""
    except Exception:
        return ""


def _safe_metaphone(s: str) -> str:
    try:
        return jellyfish.metaphone(s) if s else ""
    except Exception:
        return ""


def build_features(
    payer_name: str,
    candidate_name: str,
    surname_tf: dict[str, float] | None = None,
    remit_name: str | None = None,
    account_fragment_match: bool = False,
    payer_account_seen_before: bool = False,
    payer_name_seen_before_count: int = 0,
) -> dict[str, float]:
    """
    Build the full comparison vector for one (payer, candidate) pair.

    `surname_tf` maps a normalized surname -> its frequency in the identity
    population. Rare surnames earn more evidence weight than common ones, which
    is the term-frequency adjustment. Passing None disables it (weight 1.0).

    The last three arguments are as-of context features. They MUST be computed
    from history strictly before the query transaction's timestamp, or the model
    leaks future information into its own decision.
    """
    p_raw, c_raw = str(payer_name or ""), str(candidate_name or "")
    p_norm, c_norm = normalize(p_raw), normalize(c_raw)
    p_sorted, c_sorted = normalize_sorted(p_raw), normalize_sorted(c_raw)
    p_fore, p_sur = split_name(p_raw)
    c_fore, c_sur = split_name(c_raw)
    p_toks, c_toks = tokens(p_raw), tokens(c_raw)

    p_tok_set, c_tok_set = set(p_toks), set(c_toks)
    overlap = p_tok_set & c_tok_set
    union = p_tok_set | c_tok_set

    # Initial-only handling: "S Gupta" vs "Shikhar Gupta".
    fore_initial = 0.0
    if p_fore and c_fore:
        if is_initial(p_fore) and c_fore.startswith(p_fore):
            fore_initial = 1.0
        elif is_initial(c_fore) and p_fore.startswith(c_fore):
            fore_initial = 1.0
    sur_initial = 0.0
    if p_sur and c_sur:
        if is_initial(p_sur) and c_sur.startswith(p_sur):
            sur_initial = 1.0
        elif is_initial(c_sur) and p_sur.startswith(c_sur):
            sur_initial = 1.0

    # Term-frequency weight on the candidate surname.
    tf_w = 1.0
    if surname_tf and c_sur:
        freq = surname_tf.get(c_sur, None)
        if freq is not None and freq > 0:
            # Rare surname -> high weight. Log-scaled and clipped for stability.
            import math
            tf_w = min(4.0, max(0.25, -math.log10(max(freq, 1e-4)) / 2.0))

    remit_agree = 0.0
    if remit_name:
        remit_agree = _safe_jw(normalize(remit_name), p_norm)

    feats = {
        "jw_full": _safe_jw(p_norm, c_norm),
        "jw_sorted": _safe_jw(p_sorted, c_sorted),
        "jw_forename": _safe_jw(p_fore, c_fore),
        "jw_surname": _safe_jw(p_sur, c_sur),
        "lev_ratio_full": fuzz.ratio(p_norm, c_norm) / 100.0,
        "token_sort_ratio": fuzz.token_sort_ratio(p_norm, c_norm) / 100.0,
        "token_set_ratio": fuzz.token_set_ratio(p_norm, c_norm) / 100.0,
        "partial_ratio": fuzz.partial_ratio(p_norm, c_norm) / 100.0,
        "exact_raw": 1.0 if (p_raw.strip() == c_raw.strip() and p_raw.strip()) else 0.0,
        "exact_normalized": 1.0 if (p_norm == c_norm and p_norm) else 0.0,
        "exact_sorted": 1.0 if (p_sorted == c_sorted and p_sorted) else 0.0,
        "surname_exact": 1.0 if (p_sur == c_sur and p_sur) else 0.0,
        "forename_exact": 1.0 if (p_fore == c_fore and p_fore) else 0.0,
        "forename_initial_match": fore_initial,
        "surname_initial_match": sur_initial,
        "any_initial_used": 1.0 if any(is_initial(t) for t in p_toks + c_toks) else 0.0,
        "soundex_match_surname": 1.0 if (_safe_soundex(p_sur) == _safe_soundex(c_sur) and p_sur) else 0.0,
        "metaphone_match_surname": 1.0 if (_safe_metaphone(p_sur) == _safe_metaphone(c_sur) and p_sur) else 0.0,
        "soundex_match_full": 1.0 if (_safe_soundex(p_norm.replace(" ", "")) == _safe_soundex(c_norm.replace(" ", "")) and p_norm) else 0.0,
        "token_overlap_ratio": len(overlap) / len(union) if union else 0.0,
        "token_containment": len(overlap) / min(len(p_tok_set), len(c_tok_set)) if p_tok_set and c_tok_set else 0.0,
        "n_tokens_payer": float(len(p_toks)),
        "n_tokens_candidate": float(len(c_toks)),
        "token_count_delta": float(abs(len(p_toks) - len(c_toks))),
        "len_delta_norm": abs(len(p_norm) - len(c_norm)) / max(len(p_norm), len(c_norm), 1),
        "surname_tf_weight": tf_w,
        "payer_is_corporate": 1.0 if looks_corporate(p_raw) else 0.0,
        "candidate_is_corporate": 1.0 if looks_corporate(c_raw) else 0.0,
        "remit_name_agreement": remit_agree,
        "account_fragment_match": 1.0 if account_fragment_match else 0.0,
        "payer_account_seen_before": 1.0 if payer_account_seen_before else 0.0,
        "payer_name_seen_before_count": float(payer_name_seen_before_count),
    }
    return {k: float(feats[k]) for k in FEATURE_NAMES}


def feature_vector(feats: dict[str, float]) -> list[float]:
    return [feats[k] for k in FEATURE_NAMES]


def build_surname_tf(names: list[str]) -> dict[str, float]:
    """Frequency of each normalized surname across the identity population."""
    from collections import Counter
    counts: Counter[str] = Counter()
    for n in names:
        _, sur = split_name(n)
        if sur:
            counts[sur] += 1
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def explain_features(feats: dict[str, float], top_n: int = 8) -> list[tuple[str, float]]:
    """The most informative non-zero features, for UI display."""
    interesting = [
        (k, v) for k, v in feats.items()
        if v != 0.0 and k not in {"n_tokens_payer", "n_tokens_candidate"}
    ]
    interesting.sort(key=lambda kv: -abs(kv[1]))
    return interesting[:top_n]
