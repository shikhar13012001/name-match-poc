"""
Streamlit demo UI.

Run:  streamlit run app.py

Five tabs:
    Score a payment   - the interactive walkthrough, all 8 pipeline stages
    Model internals   - FS weight table, feature contract, LightGBM importance
    Evaluation        - PR/calibration/holdout, FS vs ML, disagreements
    Business impact   - trust replay, the repeat-payer curve
    Data explorer     - what the generator produced
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config as C
from src.features import FEATURE_NAMES
from src.fs_model import FellegiSunter
from src.pipeline import MatchPipeline
from src.trust import TrustStore

st.set_page_config(page_title="Payer Match — Record Linkage POC",
                   layout="wide", initial_sidebar_state="expanded")

# --- styling: muted, dense, document-like rather than dashboard-like --------
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1400px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .stage-card {
      border-left: 3px solid #4a5568; padding: 0.6rem 0 0.6rem 1rem;
      margin-bottom: 0.9rem; background: rgba(128,128,128,0.04);
  }
  .stage-num {font-family: ui-monospace, monospace; font-size: 0.75rem;
              color: #718096; letter-spacing: 0.08em; text-transform: uppercase;}
  .stage-title {font-weight: 600; font-size: 1.0rem; margin: 0.15rem 0;}
  .stage-desc {color: #718096; font-size: 0.86rem; line-height: 1.45;}
  .verdict {padding: 0.9rem 1.1rem; border-radius: 4px; font-weight: 600;
            font-size: 1.05rem; margin: 0.5rem 0;}
  .v-auto {background: rgba(56,161,105,0.14); border-left: 4px solid #38a169;}
  .v-review {background: rgba(214,158,46,0.14); border-left: 4px solid #d69e2e;}
  .v-override {background: rgba(229,62,62,0.14); border-left: 4px solid #e53e3e;}
  code {font-size: 0.84rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_all():
    fs = FellegiSunter.load(C.ARTIFACT_DIR / "fs_model.json",
                            C.ARTIFACT_DIR / "surname_tf.json")
    ml = None
    p = C.ARTIFACT_DIR / "lgbm_model.pkl"
    if p.exists():
        with open(p, "rb") as f:
            ml = pickle.load(f)

    identities = pd.read_csv(C.DATA_DIR / "identities.csv")
    accounts = pd.read_csv(C.DATA_DIR / "accounts.csv")
    events = pd.read_csv(C.DATA_DIR / "events.csv")

    idx: dict[str, list[dict]] = {}
    for r in identities.to_dict("records"):
        idx.setdefault(r["account_id"], []).append(r)

    trust = TrustStore()
    rp = C.ARTIFACT_DIR / "trust_replay.csv"
    replay = pd.read_csv(rp) if rp.exists() else pd.DataFrame()
    if len(replay):
        name_by_id = dict(zip(identities.identity_id, identities.name))
        type_by_id = dict(zip(identities.identity_id, identities.identity_type))
        for r in replay.sort_values("event_ts").to_dict("records"):
            ident = r.get("predicted_identity_id")
            if not isinstance(ident, str) or type_by_id.get(ident) != "alternate_payer":
                continue
            if r["went_to_review"]:
                if r["prediction_correct"]:
                    trust.record_approval(r["account_id"], ident,
                                          name_by_id.get(ident, ""), r["event_ts"])
                else:
                    trust.record_rejection(r["account_id"], ident,
                                           name_by_id.get(ident, ""), r["event_ts"])

    metrics = {}
    mp = C.ARTIFACT_DIR / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text())

    pipe = MatchPipeline(fs_model=fs, ml_model=ml, surname_tf=fs.surname_tf,
                         trust_store=trust, identity_index=idx)
    return dict(fs=fs, ml=ml, identities=identities, accounts=accounts,
                events=events, trust=trust, replay=replay, metrics=metrics,
                pipeline=pipe)


if not (C.ARTIFACT_DIR / "fs_model.json").exists():
    st.error("No trained artifacts found. Run:  `python -m src.run_all`")
    st.stop()

S = load_all()

st.title("Payer-Name Record Linkage")
st.caption("Fellegi-Sunter + LightGBM with an account-scoped candidate set and a "
           "trust governance layer · POC on synthetic data")

tab_score, tab_model, tab_eval, tab_biz, tab_data = st.tabs(
    ["Score a payment", "Model internals", "Evaluation",
     "Business impact", "Data explorer"])


# ===========================================================================
# TAB 1 — SCORE
# ===========================================================================
with tab_score:
    left, right = st.columns([1, 2.1])

    with left:
        st.subheader("Incoming payment")

        preset = st.selectbox("Jump to a planted scenario", [
            "— pick manually —",
            "Exact cardholder match",
            "Noisy variant (initial-only forename)",
            "Noisy variant (typo + uppercase)",
            "Trusted alternate payer (auto-resolves)",
            "Alternate payer, trust suspended",
            "Ambiguous — FS guard vetoes ML",
            "Unknown payer (never seen)",
        ])

        trusted = [r for r in S["trust"].records.values() if r.state == "trusted"]
        suspended = [r for r in S["trust"].records.values() if r.state == "suspended"]
        acc_list = S["accounts"].account_id.tolist()

        default_acct = acc_list[0]
        default_payer = S["accounts"].iloc[0]["cardholder_name"]

        def _find_ambiguous():
            """Two identities on one account sharing surname + first initial."""
            idt_all = S["identities"]
            for a, grp in idt_all.groupby("account_id"):
                if len(grp) < 2:
                    continue
                ch = grp[grp.identity_type == "cardholder"]
                al = grp[grp.identity_type == "alternate_payer"]
                if ch.empty or al.empty:
                    continue
                n1, n2 = ch.iloc[0]["name"], al.iloc[0]["name"]
                if (n1.split()[-1] == n2.split()[-1]
                        and n1.split()[0][0] == n2.split()[0][0]):
                    return a, f"{n1.split()[0][0]} {n1.split()[-1]}"
            return None, None

        if preset != "— pick manually —":
            if preset.startswith("Ambiguous"):
                a, q = _find_ambiguous()
                if a:
                    default_acct, default_payer = a, q
            elif preset.startswith("Trusted") and trusted:
                default_acct = trusted[0].account_id
                default_payer = trusted[0].name
            elif preset.startswith("Alternate payer, trust suspended") and suspended:
                default_acct = suspended[0].account_id
                default_payer = suspended[0].name
            else:
                default_acct = acc_list[0]
                ch = S["accounts"].iloc[0]["cardholder_name"]
                parts = ch.split()
                if preset.startswith("Exact"):
                    default_payer = ch
                elif "initial-only" in preset:
                    default_payer = f"{parts[0][0]} {parts[-1]}"
                elif "typo" in preset:
                    default_payer = (ch.upper()[:-1] + "Z")
                elif preset.startswith("Unknown"):
                    default_payer = "Ousmane Konate Diarra"

        acct = st.selectbox("Account", acc_list,
                            index=acc_list.index(default_acct)
                            if default_acct in acc_list else 0)
        payer = st.text_input("Payer name (as received)", value=default_payer)

        with st.expander("Optional payload fields"):
            remit = st.text_area("Remit narrative", value="", height=70,
                                 placeholder="/LIB/VIR INST RE ... DE: NAME DATE: ...")
            bank = st.text_input("Payer bank account", value="")

        st.markdown("**Registered identities on this account**")
        idt = S["identities"]
        rows = idt[idt.account_id == acct]
        disp = []
        for r in rows.to_dict("records"):
            rec = S["trust"].get(acct, r["identity_id"])
            disp.append({
                "name": r["name"],
                "type": r["identity_type"],
                "relationship": r["relationship"],
                "trust": rec.state if rec else ("n/a" if r["identity_type"] == "cardholder" else "none"),
                "approvals": rec.evidence_count if rec else 0,
            })
        st.dataframe(pd.DataFrame(disp), hide_index=True, width="stretch")

        run = st.button("Score this payment", type="primary", width="stretch")

    with right:
        if run or payer:
            card_no = S["accounts"][S["accounts"].account_id == acct].iloc[0]["card_account_number"]
            result = S["pipeline"].run({
                "account_id": acct,
                "payer_name": payer,
                "remit_narrative": remit or None,
                "payer_bank_account": bank or None,
                "card_account_number": card_no,
            })

            dec = result["decision"]
            cls = ("v-auto" if dec.startswith("AUTO")
                   else "v-override" if "SUSPENDED" in dec else "v-review")
            st.markdown(
                f'<div class="verdict {cls}">{dec}<br>'
                f'<span style="font-weight:400;font-size:0.88rem;">'
                f'{result["explanation"]}</span></div>',
                unsafe_allow_html=True)

            top = result["top_candidate"]
            if top:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Matched to", top["name"])
                c2.metric("FS probability", f"{top['fs_probability']:.4f}")
                c3.metric("ML probability",
                          f"{top['ml_probability']:.4f}" if top["ml_probability"] is not None else "n/a")
                c4.metric("Trust state", top["trust_state"])

            st.divider()
            st.subheader("How the system got there")

            for stg in result["trace"]:
                num, _, name = stg["stage"].partition("_")
                st.markdown(
                    f'<div class="stage-card">'
                    f'<div class="stage-num">Stage {num}</div>'
                    f'<div class="stage-title">{name.replace("_", " ").title()}</div>'
                    f'<div class="stage-desc">{stg["description"]}</div></div>',
                    unsafe_allow_html=True)
                with st.expander("output", expanded=(name in ("score", "decide"))):
                    st.json(stg["output"], expanded=False)

            st.divider()
            st.subheader("Fellegi-Sunter waterfall")
            st.caption("Every decision decomposes into named log2 Bayes-factor "
                       "contributions. Nothing here is a black box.")
            wf = pd.DataFrame(result["waterfall"])
            if len(wf):
                wf_disp = wf[["component", "weight", "running_total", "detail"]].copy()
                wf_disp["weight"] = wf_disp["weight"].round(3)
                wf_disp["running_total"] = wf_disp["running_total"].round(3)
                st.dataframe(wf_disp, hide_index=True, width="stretch")
                st.bar_chart(wf.set_index("component")["weight"])

            st.subheader("All candidates, ranked")
            st.dataframe(pd.DataFrame(result["candidates"]), hide_index=True,
                         width="stretch")

            with st.expander("Full feature vector fed to LightGBM"):
                fv = pd.DataFrame([
                    {"feature": k, "value": round(v, 4)}
                    for k, v in result["features"].items()
                ])
                st.dataframe(fv, hide_index=True, width="stretch",
                             height=420)


# ===========================================================================
# TAB 2 — MODEL INTERNALS
# ===========================================================================
with tab_model:
    st.subheader("Fellegi-Sunter weight table")
    st.caption("The entire trained probabilistic model. m = P(level | match), "
               "u = P(level | non-match), weight = log2(m/u). Weights are additive; "
               "P(match) = 2^total / (1 + 2^total).")
    fs = S["fs"]
    st.dataframe(fs.weight_table(), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.metric("Prior P(random candidate matches)", f"{fs.prior:.4f}")
    c2.metric("Prior weight (log2)", f"{fs.prior_weight:.3f}")
    st.bar_chart(fs.weight_table().set_index("comparison_level")["match_weight_log2"])

    st.divider()
    st.subheader("Feature contract")
    st.caption(f"{len(FEATURE_NAMES)} deterministic comparison features. "
               "No embeddings, no neural networks - every feature is a string, "
               "phonetic or as-of history comparison you can compute by hand.")
    st.code("\n".join(f"{i+1:>2}. {f}" for i, f in enumerate(FEATURE_NAMES)))

    imp = S["metrics"].get("feature_importance", [])
    if imp:
        st.subheader("LightGBM feature importance vs FS weights")
        st.caption("Do the learned splits agree with the probabilistic weights? "
                   "Agreement builds confidence; disagreement is a finding.")
        idf = pd.DataFrame(imp).head(18)
        st.bar_chart(idf.set_index("feature")["gain"])


# ===========================================================================
# TAB 3 — EVALUATION
# ===========================================================================
with tab_eval:
    m = S["metrics"]
    if not m:
        st.info("Run training to populate metrics.")
    else:
        st.subheader("FS vs LightGBM")
        rows = []
        for key, label in [("fs_test", "Fellegi-Sunter · test"),
                           ("ml_test", "LightGBM · test"),
                           ("fs_holdout_family", "Fellegi-Sunter · unseen corruption"),
                           ("ml_holdout_family", "LightGBM · unseen corruption")]:
            if key in m:
                d = m[key]
                rows.append({
                    "model": label,
                    "PR-AUC": round(d["pr_auc"], 4) if d["pr_auc"] else None,
                    "ROC-AUC": round(d["roc_auc"], 4) if d["roc_auc"] else None,
                    "precision": round(d["precision"], 4),
                    "recall": round(d["recall"], 4),
                    "ECE": round(d["ece"], 4),
                    "Brier": round(d["brier"], 5) if d["brier"] else None,
                    "prec@auto-approve": (round(d["precision_at_auto_approve"], 4)
                                          if d["precision_at_auto_approve"] else None),
                    "n": d["n"],
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("The `unseen corruption` rows use corruption families held out "
                   "of training entirely. A large drop there would mean the model "
                   "memorised the generator's fingerprint rather than learning "
                   "what name noise looks like.")

        st.divider()
        st.subheader("Calibration")
        st.caption("Does a score of 0.9 actually mean 90%? This matters more than "
                   "raw AUC when the score gates an automated money decision.")
        cc1, cc2 = st.columns(2)
        for col, key, label in [(cc1, "reliability_ml_test", "LightGBM"),
                                (cc2, "reliability_fs_test", "Fellegi-Sunter")]:
            if key in m:
                rl = pd.DataFrame(m[key])
                col.markdown(f"**{label}**")
                col.line_chart(rl.set_index("mean_predicted")[["observed_rate"]])
                col.dataframe(rl, hide_index=True, width="stretch")

        st.divider()
        st.subheader("Where the two models disagree")
        st.caption("Concrete rows where FS and LightGBM land on opposite sides of "
                   "the threshold - more instructive than any aggregate number.")
        dp = C.ARTIFACT_DIR / "disagreement_cases.csv"
        if dp.exists():
            st.dataframe(pd.read_csv(dp), hide_index=True, width="stretch")
        st.metric("Total disagreements on test", m.get("n_disagreements_test", 0))


# ===========================================================================
# TAB 4 — BUSINESS IMPACT
# ===========================================================================
with tab_biz:
    b = S["metrics"].get("business", {})
    if not b:
        st.info("Run training to populate the trust replay.")
    else:
        st.subheader("Chronological replay through the trust layer")
        st.caption("Every event scored using only the history available at that "
                   "moment. Review outcomes update trust state, which changes how "
                   "the NEXT payment from the same payer is handled.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total events", f"{b['total_events']:,}")
        c2.metric("Auto-resolved", f"{b['auto_resolved']:,}",
                  f"{b['auto_resolution_rate']*100:.1f}%")
        c3.metric("Sent to review", f"{b['sent_to_review']:,}")
        c4.metric("False auto-approvals", b["false_auto_approvals"])

        st.divider()
        st.subheader("The repeat-payer effect")
        st.caption("This is the core claim, measured: the same alternate payer "
                   "paying repeatedly stops generating manual reviews once trust "
                   f"reaches the promotion threshold (N = {C.TRUST_PROMOTION_THRESHOLD}).")
        occ = b.get("alternate_payer_review_rate_by_occurrence", [])
        if occ:
            od = pd.DataFrame(occ)
            st.bar_chart(od.set_index("occurrence")["review_rate"])
            st.dataframe(od, hide_index=True, width="stretch")
            st.caption("Occurrences 1..N-1 always go to review. That floor is "
                       "structural - a genuinely new payer has no history and no "
                       "model can auto-approve it safely. The value is in repeats.")

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Decision breakdown")
            dd = pd.DataFrame([{"decision": k, "n": v}
                               for k, v in b["decision_breakdown"].items()]
                              ).sort_values("n", ascending=False)
            st.dataframe(dd, hide_index=True, width="stretch")
        with c2:
            st.subheader("Trust states reached")
            ts = b.get("trust_summary", {})
            st.json(ts)


# ===========================================================================
# TAB 5 — DATA
# ===========================================================================
with tab_data:
    st.subheader("What the generator produced")
    sp = C.ARTIFACT_DIR / "generation_stats.json"
    if sp.exists():
        st.json(json.loads(sp.read_text()))

    st.divider()
    st.subheader("Seed characterization")
    st.caption("Your real mismatch pairs, split into noisy-variant vs genuinely-"
               "different vs junk. The Cat-1 rate is the ceiling on achievable "
               "straight-through processing.")
    scp = C.DATA_DIR / "seed_characterized.csv"
    if scp.exists():
        sc = pd.read_csv(scp)
        c1, c2 = st.columns([1, 2])
        c1.dataframe(sc.category.value_counts().rename("count"),
                     width="stretch")
        c2.dataframe(sc.head(200), hide_index=True, width="stretch",
                     height=320)

    st.divider()
    c1, c2 = st.columns(2)
    c1.subheader("Identities")
    c1.dataframe(S["identities"].head(200), hide_index=True,
                 width="stretch", height=300)
    c2.subheader("Events")
    c2.dataframe(S["events"].head(200), hide_index=True,
                 width="stretch", height=300)

    st.divider()
    st.subheader("GRIP-shaped contract sample")
    cp = C.CONTRACT_DIR / "sample_grip_pairs.json"
    if cp.exists():
        samples = json.loads(cp.read_text())
        i = st.number_input("Sample #", 0, max(len(samples) - 1, 0), 0)
        c1, c2 = st.columns(2)
        c1.markdown("**me-to-grip-request**")
        c1.json(samples[i]["request"], expanded=False)
        c2.markdown("**grip-to-me-resolution**")
        c2.json(samples[i]["resolution"], expanded=False)


st.sidebar.header("Configuration")
st.sidebar.caption("All knobs live in `src/config.py`. Change and re-run "
                   "`python -m src.run_all`.")
st.sidebar.json({
    "N_ACCOUNTS": C.N_ACCOUNTS,
    "N_MONTHS": C.N_MONTHS,
    "SPLIT": [C.SPLIT_TRAIN, C.SPLIT_VALID, C.SPLIT_TEST],
    "T_UPPER": C.T_UPPER,
    "T_LOWER": C.T_LOWER,
    "AMBIGUITY_MARGIN": C.AMBIGUITY_MARGIN,
    "TRUST_PROMOTION_THRESHOLD": C.TRUST_PROMOTION_THRESHOLD,
    "HOLDOUT_CORRUPTION_FAMILIES": C.HOLDOUT_CORRUPTION_FAMILIES,
})
