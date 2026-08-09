"""
End-to-end scoring pipeline.

Every stage records what it received and what it produced, so the UI can show
the transaction walking through the system instead of a single opaque score.

    STAGE 1  parse        - pull identity evidence out of the raw payload
    STAGE 2  normalize    - VOP-aligned clean-up (deterministic, no model)
    STAGE 3  block        - restrict candidates to identities on this account
    STAGE 4  featurize    - build the comparison vector per candidate
    STAGE 5  score        - Fellegi-Sunter weights and LightGBM probability
    STAGE 6  rank         - order candidates, compute top-2 separation
    STAGE 7  trust        - look up governance state as-of the query time
    STAGE 8  decide       - thresholds + governance override -> final action

Stage 8 is where a high string score can still be overruled. That is the point
of the design: string similarity answers "same name?", governance answers
"allowed to auto-resolve?".
"""
from __future__ import annotations

import re
from datetime import datetime

from . import config as C
from .features import FEATURE_NAMES, build_features, explain_features, feature_vector
from .fs_model import comparison_level
from .normalization import normalize, normalize_sorted, split_name, tokens
from .trust import STATE_NONE, STATE_PROVISIONAL, STATE_SUSPENDED, STATE_TRUSTED

DECISION_AUTO_CARDHOLDER = "AUTO_RESOLVE_CARDHOLDER"
DECISION_AUTO_ALTERNATE = "AUTO_RESOLVE_TRUSTED_PAYER"
DECISION_REVIEW_NEW_PAYER = "REVIEW_NEW_PAYER"
DECISION_REVIEW_AMBIGUOUS = "REVIEW_AMBIGUOUS"
DECISION_REVIEW_LOW_SCORE = "REVIEW_LOW_CONFIDENCE"
DECISION_REVIEW_SUSPENDED = "REVIEW_TRUST_SUSPENDED"
DECISION_REVIEW_PROVISIONAL = "REVIEW_PROVISIONAL_PAYER"

_REMIT_NAME_RE = re.compile(r"DE:\s*([A-Za-zÀ-ÿ\-\.\s]+?)\s+DATE:", re.IGNORECASE)
_REMIT_FRAG_RE = re.compile(r"\*\*(\d+)\*\*")


def parse_remit(narrative: str | None) -> dict:
    """Extract the second name observation and the masked card fragment."""
    if not narrative:
        return {"remit_name": None, "card_fragment": None}
    name_m = _REMIT_NAME_RE.search(narrative)
    frag_m = _REMIT_FRAG_RE.search(narrative)
    return {
        "remit_name": name_m.group(1).strip() if name_m else None,
        "card_fragment": frag_m.group(1) if frag_m else None,
    }


class MatchPipeline:
    def __init__(self, fs_model, ml_model=None, surname_tf=None,
                 trust_store=None, identity_index=None):
        self.fs = fs_model
        self.ml = ml_model
        self.surname_tf = surname_tf or {}
        self.trust = trust_store
        # identity_index: account_id -> list of {identity_id, name, identity_type, relationship}
        self.identity_index = identity_index or {}

    # ------------------------------------------------------------------
    def run(self, payload: dict, history: dict | None = None) -> dict:
        """
        Score one incoming payment.

        payload keys used:
            account_id, payer_name, remit_narrative (optional),
            payer_bank_account (optional), event_ts (optional),
            card_account_number (optional)

        history (optional, as-of): {"seen_bank_accounts": set, "name_counts": dict}
        """
        trace = []
        history = history or {}

        # ---- STAGE 1: parse -------------------------------------------
        payer_name = str(payload.get("payer_name", "")).strip()
        account_id = payload.get("account_id")
        event_ts = payload.get("event_ts") or datetime.utcnow().isoformat()
        remit = parse_remit(payload.get("remit_narrative"))
        card_no = str(payload.get("card_account_number") or "")
        frag_match = bool(
            remit["card_fragment"] and card_no and remit["card_fragment"] in card_no
        )
        trace.append({
            "stage": "1_parse",
            "description": "Pull identity evidence from the raw payload. "
                           "Amount, date and reference are carried for audit "
                           "but are deliberately NOT identity evidence.",
            "output": {
                "payer_name": payer_name,
                "account_id": account_id,
                "remit_name": remit["remit_name"],
                "card_fragment": remit["card_fragment"],
                "card_fragment_matches_account": frag_match,
                "ignored_as_non_identity": ["paymentAmount", "event_ts",
                                            "reference", "merchant", "currency"],
            },
        })

        # ---- STAGE 2: normalize ---------------------------------------
        norm = normalize(payer_name)
        norm_sorted = normalize_sorted(payer_name)
        fore, sur = split_name(payer_name)
        trace.append({
            "stage": "2_normalize",
            "description": "EPC Verification of Payee clean-up: lowercase, strip "
                           "diacritics and punctuation, remove titles, normalise "
                           "French particles. Fully deterministic - no model.",
            "output": {
                "raw": payer_name,
                "normalized": norm,
                "normalized_sorted": norm_sorted,
                "tokens": tokens(payer_name),
                "forename": fore,
                "surname": sur,
            },
        })

        # ---- STAGE 3: block -------------------------------------------
        candidates = self.identity_index.get(account_id, [])
        trace.append({
            "stage": "3_block",
            "description": "Blocking on account_id. Candidates are only the "
                           "identities registered on this card account, which is "
                           "why this is verification against a tiny closed set "
                           "rather than population-scale entity resolution.",
            "output": {
                "n_candidates": len(candidates),
                "candidates": [
                    {"identity_id": c["identity_id"], "name": c["name"],
                     "type": c["identity_type"]} for c in candidates
                ],
            },
        })

        if not candidates:
            trace.append({
                "stage": "8_decide",
                "description": "No identities registered on this account.",
                "output": {"decision": DECISION_REVIEW_NEW_PAYER},
            })
            return {
                "decision": DECISION_REVIEW_NEW_PAYER,
                "confidence_band": "low",
                "top_candidate": None,
                "candidates": [],
                "trace": trace,
                "explanation": "No registered identities for this account - manual review.",
            }

        # ---- STAGE 4 + 5: featurize and score --------------------------
        seen_accounts = set(history.get("seen_bank_accounts") or [])
        name_counts = history.get("name_counts") or {}
        payer_bank = payload.get("payer_bank_account")
        bank_seen = bool(payer_bank and payer_bank in seen_accounts)
        name_seen_n = int(name_counts.get(norm, 0))

        scored = []
        for c in candidates:
            feats = build_features(
                payer_name, c["name"],
                surname_tf=self.surname_tf,
                remit_name=remit["remit_name"],
                account_fragment_match=frag_match,
                payer_account_seen_before=bank_seen,
                payer_name_seen_before_count=name_seen_n,
            )
            fs_out = self.fs.score(payer_name, c["name"])
            ml_prob = None
            if self.ml is not None:
                ml_prob = float(self.ml.predict_proba([feature_vector(feats)])[0][1])

            scored.append({
                "identity_id": c["identity_id"],
                "candidate_name": c["name"],
                "identity_type": c["identity_type"],
                "relationship": c.get("relationship"),
                "comparison_level": fs_out["level"],
                "fs_match_weight": round(fs_out["match_weight"], 4),
                "fs_probability": round(fs_out["probability"], 6),
                "ml_probability": round(ml_prob, 6) if ml_prob is not None else None,
                "score": round(ml_prob if ml_prob is not None else fs_out["probability"], 6),
                "waterfall": fs_out["contributions"],
                "features": feats,
                "top_features": explain_features(feats),
            })

        trace.append({
            "stage": "4_featurize",
            "description": f"Build the {len(FEATURE_NAMES)}-dimension comparison "
                           "vector for each candidate. All features are "
                           "deterministic string/phonetic comparisons plus "
                           "as-of history counts. No embeddings.",
            "output": {
                "feature_names": FEATURE_NAMES,
                "n_features": len(FEATURE_NAMES),
                "as_of_context": {
                    "payer_bank_seen_before": bank_seen,
                    "payer_name_seen_before_count": name_seen_n,
                    "note": "Computed strictly from history BEFORE this "
                            "transaction's timestamp - no future leakage.",
                },
                "per_candidate_features": {
                    s["identity_id"]: s["top_features"] for s in scored
                },
            },
        })

        trace.append({
            "stage": "5_score",
            "description": "Two scorers on the same vector. Fellegi-Sunter gives "
                           "an auditable log2 Bayes-factor waterfall; LightGBM "
                           "gives a calibrated probability. Neither sees the "
                           "trust state.",
            "output": {
                s["identity_id"]: {
                    "comparison_level": s["comparison_level"],
                    "fs_match_weight_log2": s["fs_match_weight"],
                    "fs_probability": s["fs_probability"],
                    "ml_probability": s["ml_probability"],
                } for s in scored
            },
        })

        # ---- STAGE 6: rank --------------------------------------------
        scored.sort(key=lambda s: -s["score"])
        top = scored[0]
        runner = scored[1] if len(scored) > 1 else None
        margin = (top["score"] - runner["score"]) if runner else 1.0

        # FS guard: if the two best candidates sit in the same comparison level,
        # Fellegi-Sunter assigns identical evidence weight - it is saying the
        # available evidence genuinely cannot separate them. Honour that even
        # when the ML model is confident.
        fs_margin = (abs(top["fs_probability"] - runner["fs_probability"])
                     if runner else 1.0)
        fs_tie = bool(
            C.AMBIGUITY_USE_FS_GUARD and runner is not None
            and fs_margin < C.FS_TIE_EPSILON
            and top["comparison_level"] == runner["comparison_level"]
            and top["score"] >= C.T_LOWER
        )
        is_ambiguous = bool(
            (margin < C.AMBIGUITY_MARGIN and top["score"] >= C.T_LOWER) or fs_tie
        )

        trace.append({
            "stage": "6_rank",
            "description": "Rank candidates and measure separation between the "
                           "top two. A near-tie means the system genuinely "
                           "cannot tell which registered person paid.",
            "output": {
                "ranked": [{"identity_id": s["identity_id"],
                            "name": s["candidate_name"],
                            "score": s["score"],
                            "fs_probability": s["fs_probability"],
                            "comparison_level": s["comparison_level"]}
                           for s in scored],
                "ml_top_2_margin": round(margin, 6),
                "fs_top_2_margin": round(fs_margin, 6),
                "ambiguity_threshold": C.AMBIGUITY_MARGIN,
                "fs_guard_triggered": fs_tie,
                "fs_guard_note": (
                    "Both candidates fall in the same FS comparison level "
                    f"('{top['comparison_level']}') so FS scores them "
                    "identically. The ML model separated them anyway - that "
                    "separation is not evidence, so this routes to review."
                ) if fs_tie else None,
                "is_ambiguous": is_ambiguous,
            },
        })

        # ---- STAGE 7: trust -------------------------------------------
        trust_state = STATE_NONE
        trust_detail = {}
        if self.trust is not None and top["identity_type"] == "alternate_payer":
            trust_state = self.trust.state_as_of(account_id, top["identity_id"], event_ts)
            rec = self.trust.get(account_id, top["identity_id"])
            if rec:
                trust_detail = {
                    "evidence_count": rec.evidence_count,
                    "rejection_count": rec.rejection_count,
                    "first_seen": rec.first_seen,
                    "last_seen": rec.last_seen,
                }
        elif top["identity_type"] == "cardholder":
            trust_state = "n/a_cardholder"

        trace.append({
            "stage": "7_trust",
            "description": "Governance lookup, as-of the query timestamp. This is "
                           "a state machine, not a model. It is what makes the "
                           "fifth payment from the same relative resolve without "
                           "a human.",
            "output": {
                "identity_type": top["identity_type"],
                "trust_state": trust_state,
                "detail": trust_detail,
                "promotion_threshold": C.TRUST_PROMOTION_THRESHOLD,
            },
        })

        # ---- STAGE 8: decide ------------------------------------------
        decision, band, reason = self._decide(top, margin, trust_state,
                                              is_ambiguous, fs_tie, fs_margin)
        trace.append({
            "stage": "8_decide",
            "description": "Thresholds plus governance override. A perfect string "
                           "match can still be routed to review if trust is "
                           "suspended or not yet earned.",
            "output": {
                "score": top["score"],
                "T_upper": C.T_UPPER,
                "T_lower": C.T_LOWER,
                "ml_top_2_margin": round(margin, 6),
                "fs_top_2_margin": round(fs_margin, 6),
                "fs_guard_triggered": fs_tie,
                "trust_state": trust_state,
                "decision": decision,
                "confidence_band": band,
                "reason": reason,
            },
        })

        return {
            "decision": decision,
            "confidence_band": band,
            "explanation": reason,
            "top_candidate": {
                "identity_id": top["identity_id"],
                "name": top["candidate_name"],
                "identity_type": top["identity_type"],
                "relationship": top["relationship"],
                "score": top["score"],
                "fs_probability": top["fs_probability"],
                "ml_probability": top["ml_probability"],
                "comparison_level": top["comparison_level"],
                "trust_state": trust_state,
            },
            "candidates": [
                {k: s[k] for k in
                 ("identity_id", "candidate_name", "identity_type",
                  "comparison_level", "fs_match_weight", "fs_probability",
                  "ml_probability", "score")}
                for s in scored
            ],
            "waterfall": top["waterfall"],
            "features": top["features"],
            "trace": trace,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _decide(top: dict, margin: float, trust_state: str,
                is_ambiguous: bool = False, fs_tie: bool = False,
                fs_margin: float = 1.0) -> tuple[str, str, str]:
        score = top["score"]
        is_cardholder = top["identity_type"] == "cardholder"

        if score < C.T_LOWER:
            return (DECISION_REVIEW_NEW_PAYER, "low",
                    f"Best candidate scored {score:.3f}, below the non-match "
                    f"threshold {C.T_LOWER}. No registered identity on this "
                    f"account resembles this payer - treat as a new payer and "
                    f"route to manual review.")

        if is_ambiguous:
            if fs_tie:
                return (DECISION_REVIEW_AMBIGUOUS, "low",
                        f"Fellegi-Sunter scores the top two candidates "
                        f"identically (margin {fs_margin:.4f}) - both sit in the "
                        f"'{top['comparison_level']}' comparison level, so the "
                        f"evidence genuinely cannot separate them. The ML model "
                        f"separated them by {margin:.3f}, but that separation "
                        f"comes from incidental character differences, not "
                        f"identity evidence. Routing to review.")
            return (DECISION_REVIEW_AMBIGUOUS, "low",
                    f"Top two candidates are within {margin:.3f} "
                    f"(threshold {C.AMBIGUITY_MARGIN}). The system cannot "
                    f"distinguish which registered person paid - review.")

        if score < C.T_UPPER:
            return (DECISION_REVIEW_LOW_SCORE, "medium",
                    f"Score {score:.3f} falls in the possible-match band "
                    f"[{C.T_LOWER}, {C.T_UPPER}) - review.")

        # score >= T_UPPER from here
        if is_cardholder:
            return (DECISION_AUTO_CARDHOLDER, "high",
                    f"Strong match to the cardholder ({top['comparison_level']}, "
                    f"score {score:.3f}). Auto-resolve.")

        if trust_state == STATE_TRUSTED:
            return (DECISION_AUTO_ALTERNATE, "high",
                    f"Strong match to a registered alternate payer "
                    f"({top['comparison_level']}, score {score:.3f}) with trust "
                    f"state 'trusted'. Auto-resolve without review.")

        if trust_state == STATE_SUSPENDED:
            return (DECISION_REVIEW_SUSPENDED, "governance_override",
                    f"Name matches strongly (score {score:.3f}) BUT trust for "
                    f"this payer was suspended by a prior rejection. Governance "
                    f"overrides the score - review.")

        if trust_state == STATE_PROVISIONAL:
            return (DECISION_REVIEW_PROVISIONAL, "medium",
                    f"Name matches a known alternate payer (score {score:.3f}) "
                    f"but trust is still provisional "
                    f"(< {C.TRUST_PROMOTION_THRESHOLD} approvals). Review - and "
                    f"an approval here may promote it to trusted.")

        return (DECISION_REVIEW_NEW_PAYER, "low",
                f"Name matches a registered alternate payer (score {score:.3f}) "
                f"but no approval history exists yet. First occurrence of an "
                f"alternate payer always goes to review - this is structural, "
                f"not a model limitation.")
