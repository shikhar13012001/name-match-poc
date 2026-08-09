# Copilot prompt — add name-only population search

Paste the block below into Copilot Chat with the repo open. It is written to be
pasted verbatim.

**Before you run it:** commit or stash. This is additive, but you want a clean
diff to review.

---

```
Add a name-only population search endpoint to this Fellegi-Sunter record
linkage project. Read src/pipeline.py, src/fs_model.py, src/api.py and
src/config.py first to match existing conventions.

CONTEXT
The existing /score endpoint requires an account_id. It blocks candidates to the
1-3 identities registered on that card account, then scores the incoming payer
name against each. I now want a second, separate capability: search a payer name
against ALL identities in the gallery, with no account_id.

This is a RETRIEVAL/INVESTIGATION tool, not a decision tool. It must never
auto-resolve anything.

HARD CONSTRAINTS - do not violate these
1. Do NOT modify MatchPipeline.run() or any existing endpoint. This is purely
   additive. Existing behaviour and all existing metrics must be unchanged.
2. Do NOT retrain, regenerate data, or touch anything in artifacts/.
3. Do NOT reuse the account-scoped thresholds C.T_UPPER / C.T_LOWER for this
   endpoint. They are calibrated for a 1-3 candidate set and are invalid here.
4. The response must never contain an auto-resolve decision. The only decision
   value this endpoint may return is "REVIEW_ONLY".

THE CORE STATISTICAL POINT - get this right
The Fellegi-Sunter prior changes drastically without account scoping:
  - account-scoped: prior ~0.2788, prior weight log2(p/(1-p)) ~= -1.371
  - population-wide over N identities: prior = 1/N, so for N=1713 the prior
    weight is ~= -10.741
That is a ~9.4 bit swing. Evidence that scores 0.9887 account-scoped scores
about 0.1166 population-wide. This is correct behaviour, not a bug: a name alone
genuinely cannot identify one person out of thousands.

Compute the population prior weight at request time from the actual gallery
size, do not hardcode it:
    pop_prior = 1.0 / gallery_size
    pop_prior_weight = math.log2(pop_prior / (1 - pop_prior))

Note that the prior is a constant added to every candidate, so it does NOT
change the ranking order - only the absolute probabilities. Rank by evidence
weight; report the population-adjusted probability alongside it.

DO NOT report the LightGBM probability as a headline score here. That model was
calibrated on an account-scoped candidate distribution and its probabilities are
not valid population-wide. You may include it in the response as
"ml_probability_account_calibrated" with a comment saying it is informational
only, or omit it entirely.

IMPLEMENTATION

Create src/search.py with a PopulationSearch class:

  class PopulationSearch:
      def __init__(self, fs_model, identities_df, trust_store=None)
          - build a phonetic blocking index: map jellyfish.soundex(surname) ->
            list of identity records, using split_name() from src.normalization
          - store gallery_size = len(identities_df)

      def search(self, payer_name: str, top_k: int = 10,
                 min_level: str = "moderate_similarity") -> dict

Search behaviour:
  - derive candidates via the phonetic block on the query surname; if the block
    yields fewer than 50 candidates, fall back to scanning the full gallery so
    recall is not silently lost
  - for each candidate call comparison_level(payer_name, candidate_name) from
    src.fs_model
  - evidence_weight = fs.weights[level] + fs.tf_weight(candidate_name), where
    the tf term is only added for levels exact, exact_normalized,
    high_similarity, initial_match (mirror how FellegiSunter.score does it)
  - drop anything worse than min_level using the ordering in C.FS_LEVELS
  - match_probability = 2**t / (1 + 2**t) where t = pop_prior_weight +
    evidence_weight; guard the overflow case as fs_model.score does
  - sort by evidence_weight descending, take top_k
  - include trust_state via trust_store.state_as_of(...) when a trust store is
    available, otherwise "unknown"

Return this exact shape:

{
  "query": "A Lefevr",
  "normalized_query": "a lefevr",
  "gallery_size": 1713,
  "prior_weight_population": -10.741,
  "prior_weight_account_scoped": -1.371,
  "n_candidates_scanned": 47,
  "n_results": 4,
  "distinct_accounts_matched": 4,
  "decision": "REVIEW_ONLY",
  "note": "Name-only search cannot identify a payer. Ranked candidates for human review.",
  "results": [
    {
      "rank": 1,
      "identity_id": "ACC-100943-ID0",
      "name": "Antoine Lefevr",
      "account_id": "ACC-100943",
      "identity_type": "cardholder",
      "comparison_level": "initial_match",
      "evidence_weight": 7.82,
      "match_probability": 0.1166,
      "match_probability_if_account_scoped": 0.9887,
      "trust_state": "n/a_cardholder"
    }
  ]
}

Include match_probability_if_account_scoped (same evidence weight, but using the
account-scoped prior) so the contrast between the two regimes is visible in the
response. That contrast is the whole point of the endpoint.

Add distinct_accounts_matched because the same payer name scoring highly across
many unrelated accounts is itself a fraud signal worth surfacing.

API

Add to src/api.py:

  POST /search
    body: {"payer_name": "A Lefevr", "top_k": 10}
    - 400 if payer_name is missing or blank
    - top_k defaults to 10, clamp to 1..50
    - instantiate PopulationSearch once in _boot(), store it in STATE, do not
      rebuild it per request

  GET /search?payer_name=A+Lefevr&top_k=10
    - same behaviour, for easy browser/curl use

CONFIG
Add to src/config.py with comments explaining they are separate from and NOT
interchangeable with the account-scoped thresholds:
  SEARCH_TOP_K_DEFAULT = 10
  SEARCH_MIN_LEVEL = "moderate_similarity"
  SEARCH_MAX_TOP_K = 50

TESTS
Create tests/test_search.py using pytest:
  1. Searching "A Lefevr" returns at least 4 results at initial_match or better,
     spanning more than one distinct account.
  2. Every match_probability in the response is below C.T_UPPER - assert that
     name-only search never produces an auto-resolve-grade score.
  3. The response "decision" is always exactly "REVIEW_ONLY".
  4. Ranking order by evidence_weight is identical whether the account-scoped or
     population prior is used (prior is a constant, so order is invariant).
  5. A garbage query like "Zzzz Qqqq Wwww" returns zero results or only
     moderate_similarity and below.
  6. Regression: POST /score with account_id still returns
     AUTO_RESOLVE_CARDHOLDER for {"account_id":"ACC-100000",
     "payer_name":"Andre Lefevr"} - proving this change did not affect the
     existing path.

DOCS
Add a "Name-only search" section to README.md explaining that account_id
contributes about 9.4 bits of evidence - more than the name comparison itself at
7.8 bits - which is why removing it collapses scores, and that this endpoint is
for investigation and fraud signals only, never for auto-approval.

Run the tests and show me the diff before applying anything.
```

---

## Reviewing what Copilot gives you

Check these four things specifically. They are where it is most likely to go
wrong:

1. **Did it hardcode the prior?** It must compute `1/gallery_size` at request
   time. A literal `-10.741` is wrong the moment the gallery changes size.
2. **Did it leak the ML probability into the headline score?** The LightGBM
   model is calibrated on an account-scoped distribution. Its probabilities are
   meaningless here.
3. **Did it touch `pipeline.run()`?** It should not appear in the diff at all.
   If it does, reject and re-prompt.
4. **Does test 6 pass?** That is the regression guard proving your demo path is
   untouched.

Then re-run to confirm nothing moved:

```bash
python preflight.py          # expect 0 FAIL
pytest tests/test_search.py -v
```

**Do not run this before your presentation.** It is additive and low-risk, but
any change is a change, and the demo currently works.
