# Payer-Name Record Linkage — POC

Matching an incoming bill payment to a known identity on a card account, so that
the same relative paying five times generates **one** manual review instead of five.

Classical ML only: Fellegi-Sunter probabilistic linkage plus gradient boosting on
engineered string features. No embeddings, no transformers, no deep learning.

---

## Quick start

```bash
pip install -r requirements.txt
python preflight.py                  # 33 checks: versions, ports, data, presets, slide sync

# 1. drop your seed CSV in (columns: payer_name, account_holder_name)
cp /path/to/your_pairs.csv data/seed_pairs.csv

# 2. generate synthetic data, train, evaluate, replay
python -m src.run_all

# 3. explore
streamlit run app.py        # demo UI
python -m src.api           # REST API on :5001
```

A sample `data/seed_pairs.csv` ships with the repo so everything runs before your
real file is available. Swap it and re-run — nothing else changes.

Every tunable lives in **`src/config.py`**: population size, split ratios,
corruption mix, thresholds, trust promotion threshold.

---

## What problem this solves

In France, card bills are expected to be paid by the account holder. When the
payer name doesn't match, the transaction is flagged `NAME_MISMATCH` and routed
to GRIP for manual review. Two very different things trigger that flag:

1. **A noisy variant of the cardholder's own name** — `S Gupta`, `GUPTA Shikhar`,
   `M. Shikhar Gupta`, accents stripped, typos. This is a *string matching*
   problem and the scorer handles it.
2. **A genuinely different payer** — a relative pays. `Shikhar` vs `Maruti` share
   no orthographic or phonetic signal whatsoever. **No string model can or should
   match these on first sight.** This is a *memory* problem, solved by the trust
   layer: the first occurrence goes to a human, and the approval is remembered.

Conflating these two is the main design trap. They need different mechanisms.

---

## Architecture

```
incoming payment
      │
  1. parse         pull identity evidence; amount/date/reference are
      │            carried for audit but are NOT identity evidence
  2. normalize     EPC Verification-of-Payee clean-up — deterministic,
      │            no model: diacritics, titles, French particles, ordering
  3. block         candidates = identities registered on THIS account
      │            (1–3 of them, not a population-scale gallery)
  4. featurize     32 deterministic comparison features per candidate
      │
  5. score         Fellegi-Sunter log2 Bayes weights  +  LightGBM probability
      │
  6. rank          order candidates, measure top-2 separation, FS tie guard
      │
  7. trust         governance state as-of the query timestamp
      │
  8. decide        thresholds + governance override → action
```

Stage 8 can overrule stage 5. A perfect string match still routes to review if
trust is suspended. String similarity answers *"same name?"*; governance answers
*"allowed to auto-resolve?"*.

### What is ML and what is not

| Component | ML? |
|---|---|
| Fellegi-Sunter weight table | Yes — m/u estimated from data (Naive Bayes with categorical features) |
| LightGBM classifier | Yes |
| Jaro-Winkler, Soundex, Metaphone | No — deterministic algorithms |
| VoP normalization | No — a rulebook |
| Account blocking | No — a filter |
| **Trust state machine** | **No — an auditable state machine** |

The trust layer is what actually solves the repeat-payer problem. Describing the
whole system as "pure ML" would not survive a reviewer tracing how the fifth
payment resolves. "Classical ML scoring with a deterministic governance layer"
is accurate and, in a regulated payments context, a stronger claim.

---

## Findings from the current run

**1. The repeat-payer effect is real and measurable.**

| occurrence | n | review rate |
|---|---|---|
| 1 | 473 | 1.000 |
| 2 | 389 | 1.000 |
| 3 | 290 | 0.997 |
| **4** | **184** | **0.288** |
| 5 | 95 | 0.295 |

Review rate collapses exactly at occurrence 4, where the trust promotion
threshold (N=3) fires. Occurrences 1..N-1 always going to review is
**structural, not a model limitation** — a genuinely new payer has no history,
and no model can safely auto-approve one.

**2. LightGBM beats Fellegi-Sunter on aggregate metrics — and is less safe on
the case that matters most.**

| model | PR-AUC (test) | PR-AUC (unseen corruption) | ECE |
|---|---|---|---|
| Fellegi-Sunter | 0.985 | 0.965 | 0.004 |
| LightGBM | 0.9995 | 0.9991 | 0.002 |

Both generalize well to held-out corruption families, so neither has simply
memorized the generator's fingerprint.

But consider account `ACC-100146` — cardholder `Ibrahima Rousseau`, registered
alternate payer `Isabelle Rousseau`, incoming payer name `I Rousseau`:

| candidate | FS level | FS prob | ML prob |
|---|---|---|---|
| Isabelle Rousseau | initial_match | 0.9860 | 0.9247 |
| Ibrahima Rousseau | initial_match | 0.9860 | 0.7286 |

`I Rousseau` genuinely could be either person. **FS margin is 0.0000 — it
correctly abstains.** LightGBM separates them by 0.196 and would have
auto-resolved to the wrong person, on incidental character-level differences
that carry no identity information.

This is why `AMBIGUITY_USE_FS_GUARD` exists: when both candidates fall in the
same FS comparison level, the tie is honoured and the case routes to review even
if the ML model is confident. **The interpretable model gets a veto over the
accurate one.** Cost: auto-resolution drops from 88.2% to 87.8%. Cheap insurance.

**3. Headline business number: 87.8% auto-resolution, 0 false auto-approvals.**
Treat both as mechanism validation, not a forecast — see below.

---

## What this demo does NOT prove

- **Not a production STP forecast.** The 87.8% is a function of generator
  parameters chosen in `config.py` (`P_NAME_CORRUPTED`, `P_PAID_BY_CARDHOLDER`,
  `P_ACCOUNT_HAS_ALTERNATE`). Only shadow-mode against real GRIP outcomes gives
  a real number.
- **The relationship mechanism is demonstrated, not validated.** Alternate-payer
  links work because the generator planted them. That proves the architecture is
  sound; it says nothing about real, human-confirmed relationships.
- **Zero false auto-approvals is a synthetic-data artifact**, not a safety
  guarantee. Real name distributions have far nastier collisions.
- **Cold start is unsolvable.** Every genuinely new payer costs one review,
  always.

The two numbers that would actually size this project — the Cat-1 rate (what
share of real exceptions are just noisy variants) and the repeat rate (how often
the same payer recurs on an account) — are computable from real exception data
without any model. `data/seed_characterized.csv` computes the first one for
whatever seed file you supply.

---

## Presentation

`DEMO_RUNBOOK.md` — every command, expected response and talk track for the live
demo, all values verified against the shipped dataset. Read this before rehearsing.


`slides.html` — a self-contained 13-slide deck (no build step, no network needed).
Open it in any browser. Arrow keys or space to advance, dots to jump, swipe on
mobile. Every figure in it is cross-checked against `artifacts/metrics.json`.

Print to PDF straight from the browser — the print stylesheet lays out one slide
per page.

Suggested live-demo cut-in: present through REC 09, then switch to the Streamlit
app for the FS-guard toggle before returning for REC 12–13.

## Layout

```
src/
  config.py          every tunable knob
  normalization.py   VoP-aligned clean-up (deterministic)
  corruption.py      15 named corruption families
  generate_data.py   accounts → identities → monthly event stream
  features.py        32 pairwise comparison features
  fs_model.py        Fellegi-Sunter: m/u, weights, waterfall
  trust.py           trust state machine
  pipeline.py        8-stage scorer with full trace
  train.py           training, evaluation, chronological replay
  api.py             Flask
  run_all.py         orchestrator
app.py               Streamlit UI
data/                seed + generated CSVs
artifacts/           models, metrics, replay
contracts/           GRIP-shaped request/resolution samples
```

## API

```bash
curl -X POST localhost:5001/score -H 'Content-Type: application/json' -d '{
  "account_id": "ACC-100021",
  "payer_name": "S Mamadou"
}'
```

Returns the decision, ranked candidates with FS and ML scores, the FS waterfall,
the full feature vector, and the 8-stage trace.

| endpoint | purpose |
|---|---|
| `GET /health` | liveness, what's loaded, active thresholds |
| `GET /model/fs` | the Fellegi-Sunter weight table |
| `GET /model/features` | the 32-feature contract |
| `GET /metrics` | all evaluation + business metrics |
| `GET /accounts/<id>` | identities and their trust state |
| `POST /score` | score a payment |
| `POST /score/raw` | score a GRIP-shaped `exceptionsRequest` payload |

---

## Leakage controls

These are enforced, not aspirational:

- **Split by account, never by transaction** — the same identity never appears
  in both train and test.
- **Held-out corruption families** (`phonetic_substitute` by default) are
  excluded from train/valid entirely and only appear in test, so generalization
  to unseen noise is measured rather than assumed.
- **As-of computation** — every trust and history feature is derived only from
  events strictly before the query transaction's timestamp. The chronological
  replay in `train.py` enforces this by construction.
- **No outcome feedback** — a transaction's own resolution never becomes a
  feature for scoring that transaction.
- **Mutable fields excluded** — amount, date, reference, merchant are carried
  for audit but never enter a comparison. They are event attributes, not
  identity evidence.

---

## Tuning notes

| Knob | Effect |
|---|---|
| `TRUST_PROMOTION_THRESHOLD` | Approvals before auto-resolve. Higher = safer, less STP. Sweep 1/2/3/5 for the frontier chart. |
| `T_UPPER` / `T_LOWER` | The three-way FS decision band. Raise `T_UPPER` when false auto-approval is expensive. |
| `AMBIGUITY_USE_FS_GUARD` | The FS veto described above. Turning it off recovers ~0.4pp STP and reintroduces the `I Rousseau` failure. |
| `HOLDOUT_CORRUPTION_FAMILIES` | Move families here to test generalization to noise the model never saw. |
| `P_REVIEWER_FALSE_REJECT` | Simulated reviewer label noise. Drives how many identities end up `suspended`. |
