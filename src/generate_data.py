"""
Synthetic data generator.

Input:  a CSV with columns `payer_name` and `account_holder_name` - real
        mismatch pairs from the exception population. Only these two columns
        are used; nothing else is required.

Output: an event stream, not a flat table. The whole point of the demo is
        "same relative pays five times, only the first needs a human", and a
        static pairs table cannot show that. So we simulate accounts ->
        identities -> monthly payment events over a time window, with ground
        truth attached because we constructed it.

The seed CSV is used two ways:
  1. as a name vocabulary (so synthetic identities look like real ones), and
  2. as an empirical corruption source - pairs that are near-matches show us
     what real noise looks like, so the generator isn't purely inventing it.
"""
from __future__ import annotations

import json
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import config as C
from .corruption import corrupt
from .features import build_surname_tf
from .normalization import normalize, normalize_sorted, split_name
from .utils import ensure_dirs, jw

# ---------------------------------------------------------------------------
# Seed ingestion & characterization
# ---------------------------------------------------------------------------

def load_seed(path=None) -> pd.DataFrame:
    path = path or C.SEED_CSV
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = {C.SEED_COL_PAYER, C.SEED_COL_HOLDER} - set(df.columns)
    if missing:
        raise ValueError(
            f"Seed CSV missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )
    df = df[[C.SEED_COL_PAYER, C.SEED_COL_HOLDER]].copy()
    df.columns = ["payer_name", "account_holder_name"]
    df = df[(df.payer_name.str.strip() != "") & (df.account_holder_name.str.strip() != "")]
    return df.reset_index(drop=True)


def characterize_seed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split the real mismatch pairs into:
      cat1_noisy_variant  - same person, messy name
      cat2_different      - genuinely different payer
      cat3_junk           - corporate / unparseable

    This is a heuristic pass, not ground truth. Its value is that it gives the
    generator an empirical Cat-1 : Cat-2 ratio instead of an invented one, and
    it surfaces the population statistics before any model is built.
    """
    from .normalization import looks_corporate, has_digits

    rows = []
    for _, r in df.iterrows():
        p, h = r.payer_name, r.account_holder_name
        sim_norm = jw(normalize(p), normalize(h))
        sim_sorted = jw(normalize_sorted(p), normalize_sorted(h))
        _, p_sur = split_name(p)
        _, h_sur = split_name(h)
        sur_match = int(bool(p_sur) and p_sur == h_sur)
        best = max(sim_norm, sim_sorted)

        if looks_corporate(p) or looks_corporate(h) or has_digits(p):
            cat = "cat3_junk"
        elif best >= 0.88 or (sur_match and best >= 0.70):
            cat = "cat1_noisy_variant"
        else:
            cat = "cat2_different"

        rows.append({
            "payer_name": p,
            "account_holder_name": h,
            "sim_normalized": round(sim_norm, 4),
            "sim_sorted": round(sim_sorted, 4),
            "surname_match": sur_match,
            "category": cat,
        })
    return pd.DataFrame(rows)


def build_name_pool(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Extract full names, forenames and surnames from the seed vocabulary."""
    full_names, forenames, surnames = [], [], []
    for col in ["payer_name", "account_holder_name"]:
        for name in df[col].tolist():
            n = " ".join(w.capitalize() for w in normalize(name).split())
            if not n or len(n.split()) < 2:
                continue
            full_names.append(n)
            f, s = split_name(name)
            if f and len(f) > 1:
                forenames.append(f.capitalize())
            if s and len(s) > 1:
                surnames.append(s.capitalize())
    dedup = lambda xs: sorted(set(xs))
    return dedup(full_names), dedup(forenames), dedup(surnames)


# ---------------------------------------------------------------------------
# Population construction
# ---------------------------------------------------------------------------

def make_name(rng: random.Random, forenames: list[str], surnames: list[str],
              surname: str | None = None) -> str:
    fore = rng.choice(forenames)
    sur = surname or rng.choice(surnames)
    return f"{fore} {sur}"


def build_population(seed_df: pd.DataFrame, rng: random.Random) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create accounts and their registered identities."""
    full_names, forenames, surnames = build_name_pool(seed_df)
    if len(forenames) < 5 or len(surnames) < 5:
        raise ValueError(
            "Seed CSV has too few parseable names to build a population. "
            "Need at least ~5 distinct forenames and surnames."
        )

    accounts, identities = [], []
    for i in range(C.N_ACCOUNTS):
        acct_id = f"ACC-{100000 + i}"
        card_number = f"3759{rng.randint(10**11, 10**12 - 1)}"
        cardholder = make_name(rng, forenames, surnames)
        category = "CONSUMER_CARD" if rng.random() < 0.92 else "CORPORATE_CARD"

        accounts.append({
            "account_id": acct_id,
            "card_account_number": card_number,
            "card_account_category": category,
            "cardholder_name": cardholder,
        })
        identities.append({
            "identity_id": f"{acct_id}-ID0",
            "account_id": acct_id,
            "identity_type": "cardholder",
            "relationship": "self",
            "name": cardholder,
            "registered_at": None,
        })

        # Alternate payers
        if rng.random() < C.P_ACCOUNT_HAS_ALTERNATE:
            n_alt = 2 if rng.random() < C.P_SECOND_ALTERNATE else 1
            rels = list(C.RELATIONSHIP_MIX.keys())
            wts = [C.RELATIONSHIP_MIX[r] for r in rels]
            _, ch_sur = split_name(cardholder)
            for k in range(n_alt):
                rel = rng.choices(rels, weights=wts, k=1)[0]
                if rel in ("spouse", "adult_child"):
                    # Shares the surname -> genuinely hard, partial agreement
                    alt_name = make_name(rng, forenames, surnames,
                                         surname=ch_sur.capitalize())
                else:
                    # Different surname -> the "no string similarity" case
                    alt_name = make_name(rng, forenames, surnames)
                identities.append({
                    "identity_id": f"{acct_id}-ID{k+1}",
                    "account_id": acct_id,
                    "identity_type": "alternate_payer",
                    "relationship": rel,
                    "name": alt_name,
                    "registered_at": None,
                })

    acc_df = pd.DataFrame(accounts)
    idt_df = pd.DataFrame(identities)

    # Hard-negative twins: near-duplicate cardholder names on OTHER accounts.
    n_twins = int(len(acc_df) * C.P_HARD_NEGATIVE_TWIN)
    twin_idx = rng.sample(range(len(acc_df)), min(n_twins, len(acc_df)))
    for idx in twin_idx:
        src = acc_df.iloc[idx]
        tgt_idx = rng.randrange(len(acc_df))
        if tgt_idx == idx:
            continue
        fore, sur = split_name(src.cardholder_name)
        twin = f"{rng.choice(forenames)} {sur.capitalize()}"
        acc_df.at[tgt_idx, "cardholder_name"] = twin
        idt_df.loc[
            (idt_df.account_id == acc_df.at[tgt_idx, "account_id"]) &
            (idt_df.identity_type == "cardholder"), "name"
        ] = twin

    return acc_df, idt_df


# ---------------------------------------------------------------------------
# Event stream
# ---------------------------------------------------------------------------

def generate_events(acc_df: pd.DataFrame, idt_df: pd.DataFrame,
                    rng: random.Random, forenames: list[str],
                    surnames: list[str]) -> pd.DataFrame:
    """Simulate monthly payment events per account with ground truth."""
    start = datetime.fromisoformat(C.START_DATE)
    idt_by_acct: dict[str, list[dict]] = {}
    for r in idt_df.to_dict("records"):
        idt_by_acct.setdefault(r["account_id"], []).append(r)

    events = []
    for acct in acc_df.to_dict("records"):
        acct_id = acct["account_id"]
        idents = idt_by_acct[acct_id]
        cardholder = [i for i in idents if i["identity_type"] == "cardholder"][0]
        alternates = [i for i in idents if i["identity_type"] == "alternate_payer"]

        # Stable bank account per identity - the deterministic key if available.
        acct_bank = {i["identity_id"]: f"FR76{rng.randint(10**16, 10**17 - 1)}"
                     for i in idents}

        for m in range(C.N_MONTHS):
            if rng.random() < C.P_SKIP_MONTH:
                continue
            ts = start + timedelta(days=30 * m + rng.randint(0, 6),
                                   hours=rng.randint(0, 23))

            # Who paid?
            oneoff = False
            if rng.random() < C.P_ONEOFF_UNKNOWN_PAYER:
                payer_identity = None
                true_name = make_name(rng, forenames, surnames)
                oneoff = True
            elif alternates and rng.random() > C.P_PAID_BY_CARDHOLDER:
                payer_identity = rng.choice(alternates)
                true_name = payer_identity["name"]
            else:
                payer_identity = cardholder
                true_name = cardholder["name"]

            # Corrupt the observed name?
            if rng.random() < C.P_NAME_CORRUPTED:
                observed, families = corrupt(
                    true_name, rng, C.CORRUPTION_WEIGHTS,
                    C.CORRUPTION_DEPTH_WEIGHTS,
                )
            else:
                observed, families = true_name, []

            payer_bank = (f"FR76{rng.randint(10**16, 10**17 - 1)}" if oneoff
                          else acct_bank[payer_identity["identity_id"]])

            # Remit narrative - a second, independent observation of the name
            # plus a masked card-number fragment, mirroring the real feed.
            card_frag = f"**{acct['card_account_number'][-10:-4]}**{acct['card_account_number'][-1]}"
            _, obs_sur = split_name(observed)
            remit = (f"/LIB/VIR INST RE {rng.randint(10**11, 10**12-1)} "
                     f"DE: {observed.upper()} DATE: {ts.strftime('%d/%m/%Y')} "
                     f"{ts.strftime('%H:%M')} MOTIF: Amex reward fee "
                     f"{card_frag} {obs_sur.upper()}")

            events.append({
                "event_id": f"TXN-{uuid.UUID(int=rng.getrandbits(128)).hex[:16]}",
                "account_id": acct_id,
                "card_account_number": acct["card_account_number"],
                "card_account_category": acct["card_account_category"],
                "event_ts": ts.isoformat(),
                "payer_name_observed": observed,
                "payer_name_true": true_name,
                "payer_bank_account": payer_bank,
                "remit_narrative": remit,
                "corruption_families": "|".join(families),
                # ---- ground truth ----
                "true_identity_id": None if oneoff else payer_identity["identity_id"],
                "true_identity_type": "unknown_oneoff" if oneoff else payer_identity["identity_type"],
                "true_relationship": "none" if oneoff else payer_identity["relationship"],
                "payment_amount": round(rng.uniform(20, 6000), 2),
                "currency": "EUR",
            })

    ev = pd.DataFrame(events).sort_values("event_ts").reset_index(drop=True)
    return ev


# ---------------------------------------------------------------------------
# Candidate pair expansion (what the model actually trains on)
# ---------------------------------------------------------------------------

def build_pairs(ev_df: pd.DataFrame, idt_df: pd.DataFrame,
                rng: random.Random) -> pd.DataFrame:
    """
    Expand each event into (event, candidate_identity) rows.

    Within-account candidates come from blocking on account_id. Cross-account
    random negatives are added for u-probability estimation and to give the
    classifier easy negatives alongside the hard within-account ones.
    """
    idt_by_acct: dict[str, list[dict]] = {}
    for r in idt_df.to_dict("records"):
        idt_by_acct.setdefault(r["account_id"], []).append(r)
    all_identities = idt_df.to_dict("records")

    rows = []
    for e in ev_df.to_dict("records"):
        cands = idt_by_acct.get(e["account_id"], [])
        for c in cands:
            rows.append({
                "event_id": e["event_id"],
                "account_id": e["account_id"],
                "event_ts": e["event_ts"],
                "payer_name_observed": e["payer_name_observed"],
                "candidate_identity_id": c["identity_id"],
                "candidate_name": c["name"],
                "candidate_type": c["identity_type"],
                "candidate_relationship": c["relationship"],
                "remit_narrative": e["remit_narrative"],
                "corruption_families": e["corruption_families"],
                "pair_source": "within_account",
                "label": 1 if c["identity_id"] == e["true_identity_id"] else 0,
            })
        for _ in range(C.N_RANDOM_NEGATIVES_PER_EVENT):
            c = rng.choice(all_identities)
            if c["account_id"] == e["account_id"]:
                continue
            rows.append({
                "event_id": e["event_id"],
                "account_id": e["account_id"],
                "event_ts": e["event_ts"],
                "payer_name_observed": e["payer_name_observed"],
                "candidate_identity_id": c["identity_id"],
                "candidate_name": c["name"],
                "candidate_type": c["identity_type"],
                "candidate_relationship": c["relationship"],
                "remit_narrative": e["remit_narrative"],
                "corruption_families": e["corruption_families"],
                "pair_source": "cross_account_random",
                "label": 0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Splits - by ACCOUNT, never by transaction
# ---------------------------------------------------------------------------

def assign_splits(acc_df: pd.DataFrame, rng: random.Random) -> dict[str, str]:
    ids = acc_df.account_id.tolist()
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(n * C.SPLIT_TRAIN)
    n_va = int(n * C.SPLIT_VALID)
    mapping = {}
    for i, a in enumerate(ids):
        if i < n_tr:
            mapping[a] = "train"
        elif i < n_tr + n_va:
            mapping[a] = "valid"
        else:
            mapping[a] = "test"
    return mapping


# ---------------------------------------------------------------------------
# GRIP-shaped contract emission
# ---------------------------------------------------------------------------

def emit_contracts(ev_df: pd.DataFrame, acc_df: pd.DataFrame, n: int) -> None:
    """Write sample request/resolution JSON matching the real contract shape."""
    ensure_dirs()
    acc_by_id = {a["account_id"]: a for a in acc_df.to_dict("records")}
    sample = ev_df.head(n).to_dict("records")
    out = []
    for e in sample:
        a = acc_by_id[e["account_id"]]
        req = {
            "exceptionsRequest": {
                "exceptionCaseDetailGrp": [{
                    "bankAccountIdentifier": "REDACTED",
                    "custBankAccountIdentifier": e["payer_bank_account"],
                    "currencyCode": e["currency"],
                    "customerIdentificationDetails": {
                        "cardMemberAccountNumber": a["card_account_number"],
                        "corporateRemitControlAccountNumber": None,
                    },
                    "customerName": a["cardholder_name"],
                    "payorName": e["payer_name_observed"],
                    "exceptionRemitInfo": [e["remit_narrative"]],
                    "exceptionRecievedTimestamp": e["event_ts"],
                    "externalTrackerIdentifier": e["event_id"],
                    "instrumentCode": "WIRE",
                    "paymentAmount": e["payment_amount"],
                    "paymentDirectionIndicator": "CREDIT",
                    "paymentTypeIdentifier": "PT_OTHER",
                    "processingCountryCode": C.PROCESSING_COUNTRY,
                    "programContext": "PAYMENT",
                    "programId": C.PROGRAM_ID,
                    "rejectReason": "NAME_MISMATCH",
                    "transactionCode": "RRCT",
                    "uniqueMessageIdentifier": str(uuid.uuid4()),
                }],
                "sourceSystemCode": "MTCH_ENGINE",
            }
        }
        res = {
            "data": {
                "exceptionDetails": {
                    "ccpUserName": "ACE",
                    "exceptionCaseIdentifier": f"FR-{abs(hash(e['event_id'])) % 999999}",
                    "exceptionCaseResolvedRsnCode": "DETAILS_RESEARCHTOOLS",
                    "exceptionCaseStatus": "SUCCESS",
                    "exceptionCaseTimestamp": e["event_ts"],
                    "reopeningTransaction": None,
                },
                "paymentAllocation": [{
                    "allocationAmount": e["payment_amount"],
                    "allocationAmtCurrency": e["currency"],
                    "cardAccountCategory": a["card_account_category"],
                    "cardAccountNumber": a["card_account_number"],
                    "cardHolderName": a["cardholder_name"],
                    "crDrIndicator": "CREDIT",
                }],
                "transactionAmount": e["payment_amount"],
                "transactionCurrency": e["currency"],
                "transactionType": "PAYMENT",
            },
            "identity": {
                "internalPaymentIdentifier": e["event_id"],
                "exceptionCaseIdentifier": f"FR-{abs(hash(e['event_id'])) % 999999}",
                "matchedPaymentIdentifier": None,
                "uniqueMessageIdentifier": str(uuid.uuid4()),
            },
            "program": C.PROGRAM_ID,
            "source": "GRIP",
            "specversion": "1.0",
            "time": e["event_ts"],
            "type": "com.aexp.m3.grip.transactionResolution.v1",
        }
        out.append({"request": req, "resolution": res})

    with open(C.CONTRACT_DIR / "sample_grip_pairs.json", "w") as f:
        json.dump(out, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

seed_df_categorized = None  # module-level handle for inspection


def main(seed_path=None) -> dict:
    global seed_df_categorized
    ensure_dirs()
    rng = random.Random(C.RANDOM_SEED)
    np.random.seed(C.RANDOM_SEED)

    print("[1/6] Loading seed pairs ...")
    seed = load_seed(seed_path)
    print(f"      {len(seed)} seed pairs loaded")

    print("[2/6] Characterizing seed population ...")
    seed_df_categorized = characterize_seed(seed)
    cat_counts = seed_df_categorized.category.value_counts().to_dict()
    total = len(seed_df_categorized)
    print(f"      {cat_counts}")
    seed_df_categorized.to_csv(C.DATA_DIR / "seed_characterized.csv", index=False)

    print("[3/6] Building accounts and identities ...")
    _, forenames, surnames = build_name_pool(seed)
    acc_df, idt_df = build_population(seed, rng)
    print(f"      {len(acc_df)} accounts, {len(idt_df)} identities")

    print("[4/6] Generating payment events ...")
    ev_df = generate_events(acc_df, idt_df, rng, forenames, surnames)
    print(f"      {len(ev_df)} events")

    print("[5/6] Expanding candidate pairs ...")
    pair_df = build_pairs(ev_df, idt_df, rng)
    splits = assign_splits(acc_df, rng)
    for df in (ev_df, pair_df):
        df["split"] = df.account_id.map(splits)
    acc_df["split"] = acc_df.account_id.map(splits)
    print(f"      {len(pair_df)} pairs "
          f"({pair_df.label.sum()} positive / {len(pair_df)-pair_df.label.sum()} negative)")

    # Hold out corruption families: pull those events out of train/valid.
    if C.HOLDOUT_CORRUPTION_FAMILIES:
        held = set(C.HOLDOUT_CORRUPTION_FAMILIES)
        def uses_holdout(s: str) -> bool:
            return bool(held & set(str(s).split("|"))) if s else False
        mask = pair_df.corruption_families.apply(uses_holdout) & pair_df.split.isin(["train", "valid"])
        moved = int(mask.sum())
        pair_df.loc[mask, "split"] = "test_holdout_family"
        print(f"      moved {moved} pairs with held-out corruption families to test_holdout_family")

    print("[6/6] Writing outputs ...")
    acc_df.to_csv(C.DATA_DIR / "accounts.csv", index=False)
    idt_df.to_csv(C.DATA_DIR / "identities.csv", index=False)
    ev_df.to_csv(C.DATA_DIR / "events.csv", index=False)
    pair_df.to_csv(C.DATA_DIR / "pairs.csv", index=False)
    emit_contracts(ev_df, acc_df, C.N_CONTRACT_SAMPLES)

    surname_tf = build_surname_tf(idt_df.name.tolist())
    with open(C.ARTIFACT_DIR / "surname_tf.json", "w") as f:
        json.dump(surname_tf, f)

    stats = {
        "seed_pairs": int(total),
        "seed_categories": {k: int(v) for k, v in cat_counts.items()},
        "cat1_rate": round(cat_counts.get("cat1_noisy_variant", 0) / max(total, 1), 4),
        "accounts": int(len(acc_df)),
        "identities": int(len(idt_df)),
        "events": int(len(ev_df)),
        "pairs": int(len(pair_df)),
        "positives": int(pair_df.label.sum()),
        "split_counts": {k: int(v) for k, v in pair_df.split.value_counts().to_dict().items()},
        "accounts_with_alternates": int(
            (idt_df[idt_df.identity_type == "alternate_payer"].account_id.nunique())
        ),
    }
    with open(C.ARTIFACT_DIR / "generation_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("      done.")
    return stats


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
