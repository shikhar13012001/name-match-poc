"""
Fellegi-Sunter scorer.

Classical probabilistic record linkage. For each comparison level we estimate:

    m = P(comparison falls in this level | pair is a true match)
    u = P(comparison falls in this level | pair is NOT a match)

The match weight for a level is the log2 Bayes factor:

    w = log2(m / u)

Weights are additive across independent comparisons, starting from a prior:

    M_prior = log2(lambda / (1 - lambda))
    M_obs   = M_prior + sum(w_f)
    P(match) = 2^M_obs / (1 + 2^M_obs)

Because we have supervised labels from the generator, m and u are estimated by
direct counting rather than EM. EM would be unreliable here anyway: with a
single name field split into correlated sub-comparisons, the conditional
independence assumption EM relies on is badly violated and the model is close
to unidentifiable.

The entire trained model is a small lookup table. You can print it, audit it by
eye, and hand it to a reviewer - which is the main reason it earns its place
next to the gradient-boosted model.
"""
from __future__ import annotations

import json
import math

import pandas as pd

from . import config as C
from .features import build_features
from .normalization import is_initial, normalize, normalize_sorted, split_name, tokens
from .utils import jw


# ---------------------------------------------------------------------------
# Comparison levels
# ---------------------------------------------------------------------------

def comparison_level(payer: str, candidate: str) -> str:
    """
    Map a (payer, candidate) name pair to exactly one ordered comparison level.

    Levels mirror the EPC Verification of Payee close-match categories:
    exact match, exact after clean-up, small spelling deviation, initial-only
    forename, same-phonetics substitution.
    """
    p_raw, c_raw = str(payer or "").strip(), str(candidate or "").strip()
    if not p_raw or not c_raw:
        return "no_match"

    if p_raw == c_raw:
        return "exact"

    p_norm, c_norm = normalize(p_raw), normalize(c_raw)
    if p_norm and p_norm == c_norm:
        return "exact_normalized"

    p_sorted, c_sorted = normalize_sorted(p_raw), normalize_sorted(c_raw)
    if p_sorted and p_sorted == c_sorted:
        return "exact_normalized"

    sim = max(jw(p_norm, c_norm), jw(p_sorted, c_sorted))
    if sim >= C.FS_HIGH_SIM_THRESHOLD:
        return "high_similarity"

    # Initial-only forename with matching surname: "S Gupta" vs "Shikhar Gupta".
    p_fore, p_sur = split_name(p_raw)
    c_fore, c_sur = split_name(c_raw)
    surname_same = bool(p_sur) and p_sur == c_sur
    if surname_same and p_fore and c_fore:
        if (is_initial(p_fore) and c_fore.startswith(p_fore)) or \
           (is_initial(c_fore) and p_fore.startswith(c_fore)):
            return "initial_match"

    # Phonetic agreement on the whole name, spellings differ.
    import jellyfish
    try:
        if p_norm and jellyfish.metaphone(p_norm.replace(" ", "")) == \
                      jellyfish.metaphone(c_norm.replace(" ", "")):
            return "phonetic_match"
    except Exception:
        pass

    if sim >= C.FS_MODERATE_SIM_THRESHOLD:
        return "moderate_similarity"

    if surname_same:
        return "surname_only"

    return "no_match"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FellegiSunter:
    def __init__(self) -> None:
        self.m: dict[str, float] = {}
        self.u: dict[str, float] = {}
        self.weights: dict[str, float] = {}
        self.prior: float = 0.5
        self.prior_weight: float = 0.0
        self.surname_tf: dict[str, float] = {}
        self.level_counts: dict[str, dict[str, int]] = {}

    # -- training ----------------------------------------------------------
    def fit(self, df: pd.DataFrame, surname_tf: dict[str, float] | None = None) -> "FellegiSunter":
        """
        Estimate m and u by direct counting from labelled pairs.

        df needs columns: payer_name_observed, candidate_name, label.
        """
        self.surname_tf = surname_tf or {}
        levels = C.FS_LEVELS
        s = C.FS_SMOOTHING

        lv = df.apply(
            lambda r: comparison_level(r.payer_name_observed, r.candidate_name),
            axis=1,
        )
        work = df.assign(level=lv)

        matches = work[work.label == 1]
        nonmatches = work[work.label == 0]

        m_counts = matches.level.value_counts().to_dict()
        u_counts = nonmatches.level.value_counts().to_dict()
        m_total = len(matches) + s * len(levels)
        u_total = len(nonmatches) + s * len(levels)

        for lvl in levels:
            self.m[lvl] = (m_counts.get(lvl, 0) + s) / m_total
            self.u[lvl] = (u_counts.get(lvl, 0) + s) / u_total
            self.weights[lvl] = math.log2(self.m[lvl] / self.u[lvl])
            self.level_counts[lvl] = {
                "n_match": int(m_counts.get(lvl, 0)),
                "n_nonmatch": int(u_counts.get(lvl, 0)),
            }

        # Prior: probability that a random candidate pair is a match.
        self.prior = float(work.label.mean())
        self.prior = min(max(self.prior, 1e-6), 1 - 1e-6)
        self.prior_weight = math.log2(self.prior / (1 - self.prior))
        return self

    # -- scoring -----------------------------------------------------------
    def tf_weight(self, candidate_name: str) -> float:
        """Extra evidence for agreeing on a rare surname, less for a common one."""
        if not C.FS_TF_ADJUSTMENT or not self.surname_tf:
            return 0.0
        _, sur = split_name(candidate_name)
        if not sur:
            return 0.0
        freq = self.surname_tf.get(sur)
        if freq is None:
            freq = C.FS_TF_MIN_U
        freq = max(freq, C.FS_TF_MIN_U)
        # Baseline is the mean surname frequency; rarer than that -> positive.
        baseline = sum(self.surname_tf.values()) / max(len(self.surname_tf), 1)
        w = math.log2(max(baseline, C.FS_TF_MIN_U) / freq)
        return C.FS_TF_WEIGHT * max(-3.0, min(3.0, w))

    def score(self, payer: str, candidate: str) -> dict:
        """
        Score one pair and return the full waterfall breakdown.

        The returned dict is exactly what the UI renders: prior, each
        contribution, running total, and final probability.
        """
        level = comparison_level(payer, candidate)
        name_w = self.weights.get(level, 0.0)

        tf_w = 0.0
        if level in ("exact", "exact_normalized", "high_similarity", "initial_match"):
            # TF only sharpens evidence when the names actually agreed.
            tf_w = self.tf_weight(candidate)

        contributions = [
            {"component": "prior", "weight": self.prior_weight,
             "detail": f"P(random candidate matches) = {self.prior:.4f}"},
            {"component": f"name:{level}", "weight": name_w,
             "detail": f"m={self.m.get(level, 0):.4f}  u={self.u.get(level, 0):.6f}"},
        ]
        if abs(tf_w) > 1e-9:
            _, sur = split_name(candidate)
            freq = self.surname_tf.get(sur, C.FS_TF_MIN_U)
            contributions.append({
                "component": "term_frequency",
                "weight": tf_w,
                "detail": f"surname '{sur}' frequency = {freq:.5f}",
            })

        total = sum(c["weight"] for c in contributions)
        prob = 2 ** total / (1 + 2 ** total) if total < 60 else 1.0

        running, series = 0.0, []
        for c in contributions:
            running += c["weight"]
            series.append({**c, "running_total": running})

        return {
            "level": level,
            "match_weight": total,
            "probability": prob,
            "contributions": series,
        }

    def predict_proba(self, df: pd.DataFrame) -> list[float]:
        return [
            self.score(r.payer_name_observed, r.candidate_name)["probability"]
            for r in df.itertuples()
        ]

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "m": self.m, "u": self.u, "weights": self.weights,
            "prior": self.prior, "prior_weight": self.prior_weight,
            "level_counts": self.level_counts,
            "surname_tf_size": len(self.surname_tf),
        }

    def save(self, path, surname_tf_path=None) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        if surname_tf_path:
            with open(surname_tf_path, "w") as f:
                json.dump(self.surname_tf, f)

    @classmethod
    def load(cls, path, surname_tf_path=None) -> "FellegiSunter":
        obj = cls()
        with open(path) as f:
            d = json.load(f)
        obj.m, obj.u, obj.weights = d["m"], d["u"], d["weights"]
        obj.prior, obj.prior_weight = d["prior"], d["prior_weight"]
        obj.level_counts = d.get("level_counts", {})
        if surname_tf_path:
            try:
                with open(surname_tf_path) as f:
                    obj.surname_tf = json.load(f)
            except FileNotFoundError:
                obj.surname_tf = {}
        return obj

    def weight_table(self) -> pd.DataFrame:
        rows = []
        for lvl in C.FS_LEVELS:
            rows.append({
                "comparison_level": lvl,
                "m": round(self.m.get(lvl, 0), 6),
                "u": round(self.u.get(lvl, 0), 6),
                "bayes_factor": round(self.m.get(lvl, 0) / max(self.u.get(lvl, 1e-9), 1e-9), 2),
                "match_weight_log2": round(self.weights.get(lvl, 0), 3),
                "n_match": self.level_counts.get(lvl, {}).get("n_match", 0),
                "n_nonmatch": self.level_counts.get(lvl, {}).get("n_nonmatch", 0),
            })
        return pd.DataFrame(rows)
