"""
Central configuration for the payer-name record linkage POC.

EVERY tunable knob lives here. Nothing downstream hardcodes a number.
Change values here and re-run `python -m src.run_all` to regenerate end to end.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
CONTRACT_DIR = ROOT / "contracts"

# Your real seed file. Must contain columns: payer_name, account_holder_name
# Drop your work-laptop CSV here and re-run. A sample is shipped for testing.
SEED_CSV = DATA_DIR / "seed_pairs.csv"

SEED_COL_PAYER = "payer_name"
SEED_COL_HOLDER = "account_holder_name"

# ----------------------------------------------------------------------------
# REPRODUCIBILITY
# ----------------------------------------------------------------------------
RANDOM_SEED = 42

# ----------------------------------------------------------------------------
# SYNTHETIC POPULATION SIZE
# ----------------------------------------------------------------------------
N_ACCOUNTS = 1200              # number of card accounts to simulate
N_MONTHS = 18                  # months of payment history per account
START_DATE = "2025-01-15"      # first billing cycle

# ----------------------------------------------------------------------------
# IDENTITY / RELATIONSHIP MIX
# ----------------------------------------------------------------------------
# Fraction of accounts that have at least one registered alternate payer.
P_ACCOUNT_HAS_ALTERNATE = 0.35
# Given an account has alternates, chance it has a second one.
P_SECOND_ALTERNATE = 0.25

# Relationship type mix for alternate payers (must sum to 1.0).
# spouse/child share the surname -> genuinely hard cases.
# relative/third_party have a different surname -> the "Shikhar <-> Maruti" case.
RELATIONSHIP_MIX = {
    "spouse": 0.35,
    "adult_child": 0.20,
    "relative": 0.30,
    "third_party": 0.15,
}

# ----------------------------------------------------------------------------
# PAYMENT EVENT BEHAVIOUR
# ----------------------------------------------------------------------------
# Probability a given month's bill is paid by the cardholder themselves
# (vs. one of the registered alternate payers).
P_PAID_BY_CARDHOLDER = 0.78

# Probability the payer's name arrives corrupted (noisy variant).
# This is the Cat-1 rate driver: how much of the traffic is "same person, messy name".
P_NAME_CORRUPTED = 0.55

# Number of corruption transforms stacked on a corrupted name.
CORRUPTION_DEPTH_WEIGHTS = {1: 0.65, 2: 0.28, 3: 0.07}

# Probability a month is simply skipped (no payment that cycle).
P_SKIP_MONTH = 0.08

# Probability an event comes from a completely unknown one-off payer
# (never seen before, never seen again) - stress-tests the abstain path.
P_ONEOFF_UNKNOWN_PAYER = 0.04

# ----------------------------------------------------------------------------
# HARD NEGATIVES
# ----------------------------------------------------------------------------
# Fraction of accounts seeded with a near-duplicate cardholder name
# that exists on a DIFFERENT account (tests cross-account discrimination).
P_HARD_NEGATIVE_TWIN = 0.15

# Random cross-account negative pairs per event, used for u-probability estimation
# and to give the classifier easy negatives alongside the hard ones.
N_RANDOM_NEGATIVES_PER_EVENT = 2

# ----------------------------------------------------------------------------
# CORRUPTION FAMILY WEIGHTS
# ----------------------------------------------------------------------------
# Relative frequency of each corruption family. Set any to 0.0 to disable.
# HOLDOUT_CORRUPTION_FAMILIES are excluded from TRAIN and only appear in TEST,
# which measures generalization to unseen noise instead of memorization.
CORRUPTION_WEIGHTS = {
    "strip_diacritics": 1.0,
    "initial_forename": 1.0,
    "initial_surname": 0.5,
    "drop_particle": 0.7,
    "reorder_surname_first": 0.6,
    "hyphen_split": 0.5,
    "hyphen_merge": 0.3,
    "add_title": 0.6,
    "typo_substitute": 0.9,
    "typo_transpose": 0.7,
    "typo_delete": 0.5,
    "drop_middle_name": 0.6,
    "phonetic_substitute": 0.6,
    "case_and_spacing": 0.8,
    "truncate_embossed": 0.4,
}

HOLDOUT_CORRUPTION_FAMILIES = ["phonetic_substitute"]

# ----------------------------------------------------------------------------
# TRAIN / VALIDATION / TEST SPLIT  (split by ACCOUNT, never by transaction)
# ----------------------------------------------------------------------------
SPLIT_TRAIN = 0.60
SPLIT_VALID = 0.20   # used for probability calibration
SPLIT_TEST = 0.20

# ----------------------------------------------------------------------------
# FELLEGI-SUNTER MODEL
# ----------------------------------------------------------------------------
# Similarity bins -> comparison levels. Ordered best to worst.
# Each level gets its own m and u estimated from labelled training pairs.
FS_LEVELS = [
    "exact",
    "exact_normalized",
    "high_similarity",
    "initial_match",
    "phonetic_match",
    "moderate_similarity",
    "surname_only",
    "no_match",
]

FS_HIGH_SIM_THRESHOLD = 0.92        # Jaro-Winkler >= this -> high_similarity
FS_MODERATE_SIM_THRESHOLD = 0.80    # Jaro-Winkler >= this -> moderate_similarity

# Laplace smoothing so a level never gets m=0 or u=0 (which would blow up log2).
FS_SMOOTHING = 0.5

# Term-frequency adjustment: rare surnames carry more evidence than common ones.
FS_TF_ADJUSTMENT = True
FS_TF_WEIGHT = 1.0        # 0.0 = off, 1.0 = full effect, 0.5 = halved
FS_TF_MIN_U = 0.001       # floor so a one-off typo can't earn absurd weight

# ----------------------------------------------------------------------------
# LIGHTGBM
# ----------------------------------------------------------------------------
LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 30,
    "n_estimators": 400,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "verbose": -1,
}
LGBM_EARLY_STOPPING_ROUNDS = 50
CALIBRATION_METHOD = "sigmoid"   # "sigmoid" (Platt) or "isotonic"

# ----------------------------------------------------------------------------
# DECISION THRESHOLDS
# ----------------------------------------------------------------------------
# Fellegi-Sunter three-way rule: >= T_UPPER auto-match, <= T_LOWER non-match,
# anything between goes to manual review (GRIP).
T_UPPER = 0.90
T_LOWER = 0.40

# If the top two candidates are within this margin, the decision is ambiguous
# and routes to review regardless of absolute score.
AMBIGUITY_MARGIN = 0.10

# Conservative ensemble guard.
#
# When two candidates land in the SAME Fellegi-Sunter comparison level, FS
# assigns them identical weight - it is saying, correctly, that the available
# evidence cannot separate them. LightGBM will often still break that tie on
# incidental character-level differences that carry no identity information
# (observed: "I Rousseau" against cardholder "Ibrahima Rousseau" and alternate
# payer "Isabelle Rousseau" - FS margin 0.0000, ML margin 0.196).
#
# With this on, an FS tie forces manual review even when the ML score is
# confident. The interpretable model gets a veto over the accurate one on
# exactly the cases where overconfidence is most expensive.
AMBIGUITY_USE_FS_GUARD = True
FS_TIE_EPSILON = 0.02

# ----------------------------------------------------------------------------
# TRUST GOVERNANCE STATE MACHINE
# ----------------------------------------------------------------------------
# Approvals required before an alternate payer auto-resolves without review.
TRUST_PROMOTION_THRESHOLD = 3
# A single rejection suspends trust (asymmetric on purpose).
TRUST_REJECTIONS_TO_SUSPEND = 1
# Trust decays back to provisional after this many days of inactivity.
TRUST_STALENESS_DAYS = 365

# Probability an ops reviewer rejects a legitimate alternate payer (label noise),
# and probability they approve one they should not. Demo realism only.
P_REVIEWER_FALSE_REJECT = 0.02
P_REVIEWER_FALSE_APPROVE = 0.01

# ----------------------------------------------------------------------------
# CONTRACT EMISSION
# ----------------------------------------------------------------------------
# How many GRIP-shaped request/resolution JSON pairs to emit as samples.
N_CONTRACT_SAMPLES = 25
PROGRAM_ID = "FR_SGEN_CAMT_EOD"
PROCESSING_COUNTRY = "FR"

# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
API_HOST = "0.0.0.0"
API_PORT = 5001
