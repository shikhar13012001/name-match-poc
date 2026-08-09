"""
Flask API.

Endpoints
    GET  /health                    liveness + what is loaded
    GET  /model/fs                  the Fellegi-Sunter weight table
    GET  /model/features            the feature contract
    GET  /metrics                   evaluation + business metrics
    GET  /accounts?limit=            browse accounts and their identities
    GET  /accounts/<account_id>     identities + trust state for one account
    POST /score                     score one payment, returns full trace
    POST /score/raw                 score a GRIP-shaped request payload

/score body:
    {
      "account_id": "ACC-100042",
      "payer_name": "S Gupta",
      "remit_narrative": "...",            optional
      "payer_bank_account": "FR76...",     optional
      "card_account_number": "3759...",    optional
      "event_ts": "2026-05-10T12:00:00"    optional
    }
"""
from __future__ import annotations

import json
import pickle

import pandas as pd
from flask import Flask, jsonify, request

from . import config as C
from .features import FEATURE_NAMES
from .fs_model import FellegiSunter
from .pipeline import MatchPipeline
from .trust import TrustStore

app = Flask(__name__)

STATE: dict = {}


def _boot() -> None:
    """Load artifacts once at startup."""
    fs = FellegiSunter.load(C.ARTIFACT_DIR / "fs_model.json",
                            C.ARTIFACT_DIR / "surname_tf.json")
    try:
        with open(C.ARTIFACT_DIR / "lgbm_model.pkl", "rb") as f:
            ml = pickle.load(f)
    except FileNotFoundError:
        ml = None

    identities = pd.read_csv(C.DATA_DIR / "identities.csv")
    accounts = pd.read_csv(C.DATA_DIR / "accounts.csv")
    idx: dict[str, list[dict]] = {}
    for r in identities.to_dict("records"):
        idx.setdefault(r["account_id"], []).append(r)

    # Rebuild the trust store from the chronological replay so the API reflects
    # end-of-history trust state.
    trust = TrustStore()
    try:
        replay = pd.read_csv(C.ARTIFACT_DIR / "trust_replay.csv")
        for r in replay.sort_values("event_ts").to_dict("records"):
            if not isinstance(r.get("predicted_identity_id"), str):
                continue
            ident = r["predicted_identity_id"]
            row = identities[identities.identity_id == ident]
            if row.empty or row.iloc[0].identity_type != "alternate_payer":
                continue
            if r["went_to_review"]:
                if r["prediction_correct"]:
                    trust.record_approval(r["account_id"], ident,
                                          row.iloc[0]["name"], r["event_ts"])
                else:
                    trust.record_rejection(r["account_id"], ident,
                                           row.iloc[0]["name"], r["event_ts"])
    except FileNotFoundError:
        pass

    STATE["fs"] = fs
    STATE["ml"] = ml
    STATE["identities"] = identities
    STATE["accounts"] = accounts
    STATE["trust"] = trust
    STATE["pipeline"] = MatchPipeline(
        fs_model=fs, ml_model=ml, surname_tf=fs.surname_tf,
        trust_store=trust, identity_index=idx,
    )


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "fs_model_loaded": "fs" in STATE,
        "ml_model_loaded": STATE.get("ml") is not None,
        "n_accounts": int(len(STATE["accounts"])) if "accounts" in STATE else 0,
        "n_identities": int(len(STATE["identities"])) if "identities" in STATE else 0,
        "n_features": len(FEATURE_NAMES),
        "thresholds": {"T_upper": C.T_UPPER, "T_lower": C.T_LOWER,
                       "ambiguity_margin": C.AMBIGUITY_MARGIN,
                       "trust_promotion_threshold": C.TRUST_PROMOTION_THRESHOLD},
    })


@app.route("/model/fs")
def model_fs():
    fs: FellegiSunter = STATE["fs"]
    return jsonify({
        "prior": fs.prior,
        "prior_weight_log2": fs.prior_weight,
        "weight_table": fs.weight_table().to_dict("records"),
        "explanation": "match_weight_log2 = log2(m/u). Weights are additive; "
                       "P(match) = 2^total / (1 + 2^total).",
    })


@app.route("/model/features")
def model_features():
    return jsonify({"n_features": len(FEATURE_NAMES), "features": FEATURE_NAMES})


@app.route("/metrics")
def metrics():
    with open(C.ARTIFACT_DIR / "metrics.json") as f:
        return jsonify(json.load(f))


@app.route("/accounts")
def accounts():
    limit = int(request.args.get("limit", 50))
    acc = STATE["accounts"].head(limit)
    idt = STATE["identities"]
    out = []
    for a in acc.to_dict("records"):
        rows = idt[idt.account_id == a["account_id"]]
        out.append({
            "account_id": a["account_id"],
            "cardholder_name": a["cardholder_name"],
            "card_account_category": a["card_account_category"],
            "n_identities": int(len(rows)),
            "identities": rows[["identity_id", "name", "identity_type",
                                "relationship"]].to_dict("records"),
        })
    return jsonify({"count": len(out), "accounts": out})


@app.route("/accounts/<account_id>")
def account_detail(account_id):
    idt = STATE["identities"]
    rows = idt[idt.account_id == account_id]
    if rows.empty:
        return jsonify({"error": f"unknown account {account_id}"}), 404
    trust: TrustStore = STATE["trust"]
    out = []
    for r in rows.to_dict("records"):
        rec = trust.get(account_id, r["identity_id"])
        out.append({
            **{k: r[k] for k in ("identity_id", "name", "identity_type", "relationship")},
            "trust": rec.to_dict() if rec else {"state": "none", "evidence_count": 0},
        })
    return jsonify({"account_id": account_id, "identities": out})


@app.route("/score", methods=["POST"])
def score():
    payload = request.get_json(force=True) or {}
    if not payload.get("payer_name"):
        return jsonify({"error": "payer_name is required"}), 400
    if not payload.get("account_id"):
        return jsonify({"error": "account_id is required"}), 400
    result = STATE["pipeline"].run(payload)
    return jsonify(result)


@app.route("/score/raw", methods=["POST"])
def score_raw():
    """Accept a GRIP-shaped exceptionsRequest and map it onto /score."""
    body = request.get_json(force=True) or {}
    try:
        grp = body["exceptionsRequest"]["exceptionCaseDetailGrp"][0]
    except (KeyError, IndexError, TypeError):
        return jsonify({"error": "expected exceptionsRequest.exceptionCaseDetailGrp[0]"}), 400

    card_no = (grp.get("customerIdentificationDetails") or {}).get("cardMemberAccountNumber")
    acc = STATE["accounts"]
    row = acc[acc.card_account_number.astype(str) == str(card_no)]
    account_id = row.iloc[0]["account_id"] if not row.empty else grp.get("accountId")
    if not account_id:
        return jsonify({"error": f"could not resolve account for card {card_no}"}), 404

    remit = grp.get("exceptionRemitInfo") or []
    payload = {
        "account_id": account_id,
        "payer_name": grp.get("payorName"),
        "remit_narrative": remit[0] if remit else None,
        "payer_bank_account": grp.get("custBankAccountIdentifier"),
        "card_account_number": card_no,
        "event_ts": grp.get("exceptionRecievedTimestamp"),
    }
    return jsonify({"mapped_payload": payload, "result": STATE["pipeline"].run(payload)})


_boot()

if __name__ == "__main__":
    app.run(host=C.API_HOST, port=C.API_PORT, debug=False)
