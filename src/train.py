"""
Train both scorers, evaluate them, and replay the event stream through the
trust layer to produce the business metric.

Outputs (all under artifacts/):
    fs_model.json           the Fellegi-Sunter weight table
    lgbm_model.pkl          calibrated gradient-boosted classifier
    feature_matrix.parquet  cached features so the UI starts fast
    metrics.json            every evaluation number
    trust_replay.csv        per-event decisions from the chronological replay
"""
from __future__ import annotations

import json
import pickle
import random
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from . import config as C
from .features import FEATURE_NAMES, build_features, build_surname_tf
from .fs_model import FellegiSunter, comparison_level
from .normalization import normalize
from .pipeline import MatchPipeline
from .trust import STATE_TRUSTED, TrustStore
from .utils import ensure_dirs, save_json


# ---------------------------------------------------------------------------
# Feature matrix
# ---------------------------------------------------------------------------

def build_feature_matrix(pairs: pd.DataFrame, surname_tf: dict) -> pd.DataFrame:
    """
    Compute the comparison vector for every pair.

    Note the as-of context features (payer_account_seen_before, name count) are
    set to neutral here. They are exercised in the chronological replay, where
    history genuinely exists. Baking them in at this stage would leak future
    information into the training rows.
    """
    rows = []
    for r in pairs.itertuples():
        feats = build_features(
            r.payer_name_observed, r.candidate_name,
            surname_tf=surname_tf,
            remit_name=None,
            account_fragment_match=False,
            payer_account_seen_before=False,
            payer_name_seen_before_count=0,
        )
        rows.append(feats)
    fm = pd.DataFrame(rows, columns=FEATURE_NAMES)
    for col in ("event_id", "account_id", "candidate_identity_id",
                "payer_name_observed", "candidate_name", "candidate_type",
                "label", "split", "pair_source", "corruption_families"):
        fm[col] = pairs[col].values
    return fm


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def calc_metrics(y_true, y_prob, threshold=None) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 precision_recall_fscore_support, roc_auc_score)
    threshold = threshold if threshold is not None else C.T_UPPER
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    out = {}
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["roc_auc"] = None
    try:
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["pr_auc"] = None
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    out.update({"precision": float(p), "recall": float(r), "f1": float(f)})
    try:
        out["brier"] = float(brier_score_loss(y_true, y_prob))
    except Exception:
        out["brier"] = None
    out["ece"] = float(expected_calibration_error(y_true, y_prob))
    out["n"] = int(len(y_true))
    out["n_positive"] = int(y_true.sum())
    out["threshold"] = float(threshold)

    # Precision on the auto-approve slice specifically. This is the safety
    # metric that actually gates deployment - a false auto-approval moves money
    # to the wrong identity, an unnecessary review costs a few ops minutes.
    auto = y_prob >= C.T_UPPER
    out["n_auto_approved"] = int(auto.sum())
    out["precision_at_auto_approve"] = (
        float(y_true[auto].mean()) if auto.sum() > 0 else None
    )
    return out


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def reliability_table(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({
            "bin_lower": round(float(bins[b]), 3),
            "bin_upper": round(float(bins[b + 1]), 3),
            "n": int(m.sum()),
            "mean_predicted": round(float(y_prob[m].mean()), 4),
            "observed_rate": round(float(y_true[m].mean()), 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Trust replay - the business metric
# ---------------------------------------------------------------------------

def replay_with_trust(events: pd.DataFrame, identities: pd.DataFrame,
                      fs, ml, surname_tf: dict, rng: random.Random) -> tuple[pd.DataFrame, dict]:
    """
    Walk the event stream in chronological order.

    Each event is scored with only the history available at that moment. When
    a decision routes to review, a simulated reviewer adjudicates it (with a
    small amount of label noise), and the outcome updates the trust store -
    which then changes how the NEXT payment from the same payer is handled.

    This is what produces "same relative pays five times, only the first needs
    a human" as a measured number rather than an assertion.
    """
    idx: dict[str, list[dict]] = {}
    for r in identities.to_dict("records"):
        idx.setdefault(r["account_id"], []).append(r)

    trust = TrustStore()
    pipe = MatchPipeline(fs_model=fs, ml_model=ml, surname_tf=surname_tf,
                         trust_store=trust, identity_index=idx)

    seen_banks: dict[str, set] = {}
    name_counts: dict[str, dict] = {}
    out = []

    ev = events.sort_values("event_ts")
    for e in ev.to_dict("records"):
        acct = e["account_id"]
        hist = {
            "seen_bank_accounts": seen_banks.get(acct, set()),
            "name_counts": name_counts.get(acct, {}),
        }
        res = pipe.run({
            "account_id": acct,
            "payer_name": e["payer_name_observed"],
            "remit_narrative": e["remit_narrative"],
            "payer_bank_account": e["payer_bank_account"],
            "card_account_number": e["card_account_number"],
            "event_ts": e["event_ts"],
        }, history=hist)

        top = res["top_candidate"]
        decision = res["decision"]
        went_to_review = decision.startswith("REVIEW")
        predicted_id = top["identity_id"] if top else None
        correct = (predicted_id == e["true_identity_id"])

        # Simulated ops adjudication for anything routed to review.
        if went_to_review and top is not None:
            truly_this_identity = (e["true_identity_id"] == top["identity_id"])
            if truly_this_identity:
                approve = rng.random() > C.P_REVIEWER_FALSE_REJECT
            else:
                approve = rng.random() < C.P_REVIEWER_FALSE_APPROVE
            if top["identity_type"] == "alternate_payer":
                if approve:
                    trust.record_approval(acct, top["identity_id"],
                                          top["name"], e["event_ts"])
                else:
                    trust.record_rejection(acct, top["identity_id"],
                                           top["name"], e["event_ts"])
        elif top is not None and top["identity_type"] == "alternate_payer":
            trust.record_auto_resolve(acct, top["identity_id"], e["event_ts"])

        seen_banks.setdefault(acct, set()).add(e["payer_bank_account"])
        nkey = normalize(e["payer_name_observed"])
        name_counts.setdefault(acct, {})
        name_counts[acct][nkey] = name_counts[acct].get(nkey, 0) + 1

        out.append({
            "event_id": e["event_id"],
            "account_id": acct,
            "event_ts": e["event_ts"],
            "payer_name_observed": e["payer_name_observed"],
            "true_identity_id": e["true_identity_id"],
            "true_identity_type": e["true_identity_type"],
            "predicted_identity_id": predicted_id,
            "predicted_name": top["name"] if top else None,
            "score": top["score"] if top else 0.0,
            "trust_state": top["trust_state"] if top else "none",
            "decision": decision,
            "went_to_review": went_to_review,
            "prediction_correct": correct,
            "split": e.get("split"),
        })

    rep = pd.DataFrame(out)

    n = len(rep)
    n_review = int(rep.went_to_review.sum())
    n_auto = n - n_review
    auto_rows = rep[~rep.went_to_review]
    # A false auto-approval: resolved without a human, to the wrong identity.
    n_false_auto = int((~auto_rows.prediction_correct).sum()) if n_auto else 0

    summary = {
        "total_events": n,
        "sent_to_review": n_review,
        "auto_resolved": n_auto,
        "auto_resolution_rate": round(n_auto / n, 4) if n else 0.0,
        "grip_volume_reduction_pct": round(100.0 * n_auto / n, 2) if n else 0.0,
        "false_auto_approvals": n_false_auto,
        "precision_at_auto_approve": round(
            float(auto_rows.prediction_correct.mean()), 6) if n_auto else None,
        "trust_summary": trust.summary(),
        "decision_breakdown": {k: int(v) for k, v in
                               rep.decision.value_counts().to_dict().items()},
    }

    # Repeat-payer effect: for alternate payers, does review volume fall as
    # occurrences accumulate? This is the headline demo claim, measured.
    alt = rep[rep.true_identity_type == "alternate_payer"].copy()
    if len(alt):
        alt["occurrence"] = alt.groupby(
            ["account_id", "true_identity_id"]).cumcount() + 1
        by_occ = alt.groupby("occurrence").agg(
            n=("event_id", "count"),
            review_rate=("went_to_review", "mean"),
        ).reset_index()
        by_occ = by_occ[by_occ.occurrence <= 10]
        summary["alternate_payer_review_rate_by_occurrence"] = [
            {"occurrence": int(r.occurrence), "n": int(r.n),
             "review_rate": round(float(r.review_rate), 4)}
            for r in by_occ.itertuples()
        ]

    return rep, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> dict:
    ensure_dirs()
    rng = random.Random(C.RANDOM_SEED)
    np.random.seed(C.RANDOM_SEED)

    print("[1/7] Loading generated data ...")
    pairs = pd.read_csv(C.DATA_DIR / "pairs.csv", dtype={"corruption_families": str})
    pairs["corruption_families"] = pairs["corruption_families"].fillna("")
    events = pd.read_csv(C.DATA_DIR / "events.csv")
    identities = pd.read_csv(C.DATA_DIR / "identities.csv")
    surname_tf = build_surname_tf(identities.name.tolist())
    print(f"      {len(pairs)} pairs, {len(events)} events, {len(identities)} identities")

    print("[2/7] Building feature matrix ...")
    fm = build_feature_matrix(pairs, surname_tf)
    fm.to_parquet(C.ARTIFACT_DIR / "feature_matrix.parquet", index=False)

    train = fm[fm.split == "train"]
    valid = fm[fm.split == "valid"]
    test = fm[fm.split == "test"]
    holdout = fm[fm.split == "test_holdout_family"]
    print(f"      train={len(train)} valid={len(valid)} test={len(test)} "
          f"holdout_family={len(holdout)}")

    print("[3/7] Fitting Fellegi-Sunter (m/u by direct counting) ...")
    fs = FellegiSunter().fit(train, surname_tf=surname_tf)
    fs.save(C.ARTIFACT_DIR / "fs_model.json",
            C.ARTIFACT_DIR / "surname_tf.json")
    print(fs.weight_table().to_string(index=False))

    print("[4/7] Training LightGBM ...")
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV

    Xtr, ytr = train[FEATURE_NAMES].values, train.label.values
    Xva, yva = valid[FEATURE_NAMES].values, valid.label.values

    base = lgb.LGBMClassifier(**C.LGBM_PARAMS)
    base.fit(Xtr, ytr, eval_set=[(Xva, yva)],
             callbacks=[lgb.early_stopping(C.LGBM_EARLY_STOPPING_ROUNDS, verbose=False)])

    print(f"[5/7] Calibrating ({C.CALIBRATION_METHOD}) on the validation split ...")
    # sklearn >= 1.6 removed cv="prefit" in favour of wrapping in FrozenEstimator.
    # Keep both paths so this runs on older installs too.
    try:
        from sklearn.frozen import FrozenEstimator
        cal = CalibratedClassifierCV(FrozenEstimator(base), method=C.CALIBRATION_METHOD)
    except ImportError:
        cal = CalibratedClassifierCV(base, method=C.CALIBRATION_METHOD, cv="prefit")
    cal.fit(Xva, yva)
    with open(C.ARTIFACT_DIR / "lgbm_model.pkl", "wb") as f:
        pickle.dump(cal, f)

    print("[6/7] Evaluating ...")
    metrics = {"config": {
        "n_accounts": C.N_ACCOUNTS, "n_months": C.N_MONTHS,
        "trust_promotion_threshold": C.TRUST_PROMOTION_THRESHOLD,
        "T_upper": C.T_UPPER, "T_lower": C.T_LOWER,
        "holdout_corruption_families": C.HOLDOUT_CORRUPTION_FAMILIES,
    }}

    for name, dset in (("test", test), ("holdout_family", holdout),
                       ("valid", valid)):
        if not len(dset):
            continue
        fs_p = np.array(fs.predict_proba(dset))
        ml_p = cal.predict_proba(dset[FEATURE_NAMES].values)[:, 1]
        metrics[f"fs_{name}"] = calc_metrics(dset.label.values, fs_p)
        metrics[f"ml_{name}"] = calc_metrics(dset.label.values, ml_p)
        if name == "test":
            metrics["reliability_ml_test"] = reliability_table(dset.label.values, ml_p)
            metrics["reliability_fs_test"] = reliability_table(dset.label.values, fs_p)
            # Disagreement cases - the most instructive rows.
            d = dset.copy()
            d["fs_prob"], d["ml_prob"] = fs_p, ml_p
            d["disagree"] = (d.fs_prob >= C.T_UPPER) != (d.ml_prob >= C.T_UPPER)
            dis = d[d.disagree][["payer_name_observed", "candidate_name", "label",
                                 "fs_prob", "ml_prob"]].head(40)
            dis.to_csv(C.ARTIFACT_DIR / "disagreement_cases.csv", index=False)
            metrics["n_disagreements_test"] = int(d.disagree.sum())

    imp = sorted(zip(FEATURE_NAMES, base.feature_importances_),
                 key=lambda kv: -kv[1])
    metrics["feature_importance"] = [
        {"feature": k, "gain": int(v)} for k, v in imp
    ]
    metrics["fs_weight_table"] = fs.weight_table().to_dict("records")

    print("[7/7] Replaying event stream through the trust layer ...")
    replay, trust_summary = replay_with_trust(
        events, identities, fs, cal, surname_tf, rng)
    replay.to_csv(C.ARTIFACT_DIR / "trust_replay.csv", index=False)
    metrics["business"] = trust_summary

    save_json(metrics, C.ARTIFACT_DIR / "metrics.json")

    print("\n=== SUMMARY ===")
    print(f"FS  test  PR-AUC: {metrics.get('fs_test', {}).get('pr_auc')}")
    print(f"ML  test  PR-AUC: {metrics.get('ml_test', {}).get('pr_auc')}")
    print(f"ML  test  ECE   : {metrics.get('ml_test', {}).get('ece')}")
    print(f"Auto-resolution rate: {trust_summary['auto_resolution_rate']}")
    print(f"False auto-approvals: {trust_summary['false_auto_approvals']}")
    return metrics


if __name__ == "__main__":
    main()
