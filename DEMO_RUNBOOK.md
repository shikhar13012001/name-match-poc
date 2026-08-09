# Demo Runbook

Every command and every expected value below was executed against the shipped
dataset. If your output differs, something changed — check the mismatch before
you present, don't improvise around it.

**Cast (fixed in the shipped data):**

| Account | Cardholder | Alternate payers | Trust |
|---|---|---|---|
| `ACC-100000` | Andre Lefevr | Renaud Chevalier, Anne Bakary | none |
| `ACC-100021` | Sci Mamadou | **Laure Ibrahima** | **trusted**, 4 approvals |
| `ACC-100173` | Claire Fontaine | **Benali Ndiay** | **suspended**, 1 rejection |
| `ACC-100146` | Ibrahima Rousseau | **Isabelle Rousseau** | trusted |

---

## T-60 — Setup

```bash
cd payer_match
pip install -r requirements.txt
python preflight.py
```

**Expect:** `33 checks · 0 FAIL · 1 WARN` → `Clear to demo.`
The single WARN (8 single-token names) is expected and harmless.

Any FAIL — stop and fix. Most likely: port 5001 taken on macOS (AirPlay), or
streamlit below 1.49.

```bash
# Terminal 1 — API
python -m src.api
# Expect: * Running on http://0.0.0.0:5001

# Terminal 2 — UI
streamlit run app.py
# Expect: Local URL: http://localhost:8501
```

```bash
# Terminal 3 — smoke test before anyone is watching
curl -s localhost:5001/health | python -m json.tool
```

**Expect exactly:**
```json
{
  "fs_model_loaded": true,
  "ml_model_loaded": true,
  "n_accounts": 1200,
  "n_features": 32,
  "n_identities": 1713,
  "status": "ok",
  "thresholds": {"T_lower": 0.4, "T_upper": 0.9,
                 "ambiguity_margin": 0.1, "trust_promotion_threshold": 3}
}
```

**Window layout:** browser tab 1 = `slides.html`, tab 2 = `localhost:8501`,
terminal 3 visible for curl. Practice the alt-tab order — fumbling windows is
what makes a demo feel shaky.

---

## The run — 20 minutes

### Part 1 · Slides, REC 01 → 09 (7 min)

Straight through. Two places to slow down:

**REC 03 (the trap)** — the point people miss. Say it plainly:
> "One flag, two completely different problems. `S Gupta` is a string problem.
> `Maruti` is a memory problem. Tune one scorer loose enough to catch both and
> it links everyone to everyone."

**REC 08 (waterfall)** — let the bars finish animating before talking. Then:
> "Prior is negative — most candidates aren't a match. The name evidence adds
> 7.77 bits. Surname rarity adds a little more. Total 6.45, which is 98.9%.
> Every number here is auditable."

Land REC 09 (the collapse from 100% to 31.5%), then switch to the app.

---

### Part 2 · Live app (8 min)

#### Beat 1 — Clean match

Streamlit → account `ACC-100000` → payer `Andre Lefevr` → **Score this payment**

| Expect | Value |
|---|---|
| Decision | `AUTO_RESOLVE_CARDHOLDER` (green) |
| Matched to | Andre Lefevr |
| FS probability | `0.9986` |
| ML probability | `0.9990` |
| Level | `exact` |

Open Stage 3 (block): 3 candidates. Say:
> "Three candidates, not a million. Every payment carries an account number, so
> this is verification against a closed set."

#### Beat 2 — The `S Gupta` case

Payer → `A Lefevr`

| Expect | Value |
|---|---|
| Decision | `AUTO_RESOLVE_CARDHOLDER` |
| FS | `0.9887` · ML `0.9626` |
| Level | `initial_match` |

Scroll to the waterfall — matches REC 08 exactly: `−1.371 / +7.774 / +0.046 = 6.449`.
> "Initial-only forename with a matching surname. The EPC Verification of Payee
> rulebook lists this as a close-match category, so we're aligned with the
> regulation, not inventing our own tolerance."

#### Beat 3 — Unknown payer abstains

Payer → `Ousmane Konate Diarra`

| Expect | Value |
|---|---|
| Decision | `REVIEW_NEW_PAYER` (amber) |
| FS | `0.0043` · ML `0.0003` |
| Level | `no_match` |

> "It still returns the closest candidate with a score — it just says clearly
> that nobody on this account looks like this. It doesn't force a match."

#### Beat 4 — The repeat payer pays off

Account `ACC-100021` → payer `Laure Ibrahima`

| Expect | Value |
|---|---|
| Decision | `AUTO_RESOLVE_TRUSTED_PAYER` (green) |
| Trust state | `trusted` |
| Approvals | 4 |

Show the identities table on the left — `Laure Ibrahima`, trust `trusted`, approvals 4.
> "Third-party payer. No relation to the cardholder's name at all. It resolves
> automatically because a human approved it three times and we remembered."

Optional audit-trail flourish in Terminal 3:
```bash
curl -s localhost:5001/accounts/ACC-100021 | python -m json.tool | head -40
```
Shows the dated approval history per identity.

#### Beat 5 — Governance beats the score ★

Account `ACC-100173` → payer `Benali Ndiay`

| Expect | Value |
|---|---|
| Decision | `REVIEW_TRUST_SUSPENDED` (red) |
| Confidence band | `governance_override` |
| FS | `0.9990` · ML `0.9990` |
| Level | `exact` |

**This is the strongest 20 seconds in the demo. Pause on it.**
> "Perfect name match. Both models at 0.999. And it still goes to a human,
> because this payer was rejected once and trust was suspended. The score
> answers 'same name'. Governance answers 'allowed through'. They're different
> questions and the second one wins."

#### Beat 6 — The FS guard ★★

Preset dropdown → **Ambiguous — FS guard vetoes ML** (loads `ACC-100146` / `I Rousseau`)

| Expect | Value |
|---|---|
| Decision | `REVIEW_AMBIGUOUS` |
| Isabelle Rousseau | FS `0.9860` · ML `0.9247` |
| Ibrahima Rousseau | FS `0.9860` · ML `0.7286` |

> "Cardholder Ibrahima, registered alternate Isabelle, payment from `I Rousseau`.
> It could be either person. Fellegi-Sunter scores them identically — margin
> zero — because the evidence genuinely can't separate them. LightGBM separates
> them by 0.196 on character-length differences that carry no identity
> information, and would have auto-resolved to the wrong person."

**The toggle** — only if you're ahead of schedule and comfortable:
```bash
# edit src/config.py: AMBIGUITY_USE_FS_GUARD = False
# restart streamlit, re-run the same preset -> AUTO_RESOLVE_TRUSTED_PAYER (wrong)
# set back to True, restart -> REVIEW_AMBIGUOUS
```
Costs ~90 seconds and two restarts. **Rehearse it or skip it** — the table above
makes the point on its own.

---

### Part 3 · Slides, REC 10 → 13 (5 min)

REC 10–11 now land as explanation of what they just watched. REC 13 — read it
out. Don't rush the limitations; leading with them is what makes 87.8% credible.

> "87.8% is a function of parameters I chose. Zero false approvals is a synthetic
> artifact. What's real is that the architecture works and the safety rule caught
> a failure the accurate model created."

Close on the two numbers you need from production data: the Cat-1 rate and the
repeat rate.

---

## Postman

Import `postman_collection.json` (Import → File). One collection variable,
`baseUrl`, defaults to `http://localhost:5001`.

**Use it as your preflight:** Run collection → expect **74/74 green**. Any red
means artifacts are stale — `python -m src.run_all` and re-run. This is faster
and more thorough than eyeballing curl output.

**Use it as your demo surface:** folder `1 — Demo scenarios (in order)` is the
six beats in presentation order. Each request's Description holds the talk track,
so you can present from Postman alone if Streamlit misbehaves. Folder 4 is the
trust audit trail — pair it with Beats 4 and 5.

Folder 5 (error handling) is for questions only. Never demo an error path
unprompted.

## curl reference

```bash
curl -s -X POST localhost:5001/score -H 'Content-Type: application/json' \
  -d '{"account_id":"ACC-100000","payer_name":"A Lefevr"}' | python -m json.tool
```

Expected core of the response:
```json
{
  "decision": "AUTO_RESOLVE_CARDHOLDER",
  "confidence_band": "high",
  "explanation": "Strong match to the cardholder (initial_match, score 0.963). Auto-resolve.",
  "top_candidate": {
    "name": "Andre Lefevr",
    "identity_type": "cardholder",
    "comparison_level": "initial_match",
    "fs_probability": 0.988684,
    "ml_probability": 0.962648,
    "trust_state": "n/a_cardholder"
  },
  "waterfall": [
    {"component": "prior",              "weight": -1.371, "running_total": -1.371},
    {"component": "name:initial_match", "weight":  7.774, "running_total":  6.403},
    {"component": "term_frequency",     "weight":  0.046, "running_total":  6.449}
  ]
}
```
Plus `trace` (8 stages), `features` (32), `candidates` (all, ranked).

**All six scenarios as one-liners:**
```bash
S=localhost:5001/score; H='Content-Type: application/json'
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100000","payer_name":"Andre Lefevr"}'          # AUTO_RESOLVE_CARDHOLDER
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100000","payer_name":"A Lefevr"}'              # AUTO_RESOLVE_CARDHOLDER
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100000","payer_name":"Ousmane Konate Diarra"}' # REVIEW_NEW_PAYER
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100021","payer_name":"Laure Ibrahima"}'        # AUTO_RESOLVE_TRUSTED_PAYER
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100173","payer_name":"Benali Ndiay"}'          # REVIEW_TRUST_SUSPENDED
curl -s -X POST $S -H "$H" -d '{"account_id":"ACC-100146","payer_name":"I Rousseau"}'            # REVIEW_AMBIGUOUS
```

**Real GRIP contract in, decision out:**
```bash
python -c "
import json,requests
s=json.load(open('contracts/sample_grip_pairs.json'))[0]['request']
r=requests.post('http://localhost:5001/score/raw',json=s).json()
print(r['mapped_payload']['payer_name'],'->',r['result']['decision'])"
```
Expect: `Girard Rnaud -> AUTO_RESOLVE_CARDHOLDER`

---

## Questions you will get

**"Is this just fuzzy string matching?"**
No. Fuzzy matching gives an arbitrary similarity number. Fellegi-Sunter gives a
likelihood ratio estimated from the actual match and non-match distributions,
so the score means something. And the repeat-payer problem isn't a matching
problem at all — that's the trust layer.

**"Why not an LLM / embeddings / a transformer?"**
One field, small data, needs to be calibrated and auditable. The critical
re-evaluation literature — Papadakis et al. at ICDE 2024, Leone et al. at PVLDB
2022 — shows reported deep-learning gains on entity matching are often benchmark
artifacts, and simple methods stay competitive. Here the interpretable model
caught a failure the stronger model created. Add a transformer only if it beats
this baseline on held-out noise.

**"87.8% — is that what we'd get in production?"**
No, and I'd push back on anyone who quotes it that way. It falls out of
generator parameters I chose. Only shadow mode against real GRIP outcomes gives
a real number.

**"Zero false approvals seems too good."**
It is. Synthetic name distributions collide far less than real French ones.
Treat it as "the mechanism works", not "the system is safe."

**"What stops someone farming trust for a mule account?"**
Partly the asymmetry — three approvals to earn trust, one rejection to lose it —
plus staleness decay. But it's a real attack surface and the trust store needs
treating as a security-controlled asset, with velocity monitoring on newly
trusted payers. That's a design item, not something this POC solves.

**"How long to production?"**
The scorer is weeks. The blockers aren't modelling: the
`exceptionCaseResolvedRsnCode` enum to derive labels, the request→resolution
join key, which bank-account field carries the payer IBAN, and where the
cardholder name comes from at inference — it's only in the resolution today.

**"Why is the cardholder name in the resolution and not the request?"**
Good catch, and it's the one real architectural gap. At training time we
reconstruct history so it's fine. At inference we'd need an account-master
lookup. Flagged, not solved.

**"Does it work for corporate cards?"**
`cardAccountCategory` is carried and consumer/corporate is a feature, but
corporate cards have completely different legitimate-payer norms. I'd scope v1
to consumer.

---

## If something breaks

| Symptom | Fix |
|---|---|
| Streamlit blank / stale | `Ctrl-C`, `streamlit run app.py`. Cache is `@st.cache_resource`; restart clears it. |
| `port 5001 in use` (macOS) | AirPlay Receiver. Disable in System Settings, or set `API_PORT = 5055`. |
| API 500s | Artifacts missing or half-written → `python -m src.run_all` (~70s). |
| Preset finds nothing | You regenerated data. Use `ACC-100146` / `I Rousseau` manually. |
| Slide numbers ≠ app | You regenerated. Say so out loud and read from the app — never present figures you know are stale. |
| Everything is on fire | Present `slides.html` alone. It stands on its own; the app is evidence, not the argument. |

**Do not, in the next 8 hours:** retrain, change thresholds, raise `N_ACCOUNTS`,
or add features. Every number in the deck is cross-checked against the current
artifacts. Regenerating invalidates all of them.

---

## Rehearsal checklist

Run it three times. First for sequence, second for timing, third out loud
standing up.

- [ ] `python preflight.py` → 0 FAIL
- [ ] Both services up, health returns 1200 accounts
- [ ] Slides advance on arrow keys; REC 08 and REC 09 animations fire
- [ ] All six app beats produce the decisions in this document
- [ ] Waterfall in the app matches REC 08 (`−1.371 / +7.774 / +0.046`)
- [ ] You can say the REC 03 "two problems" line without reading it
- [ ] You can say the Beat 5 governance line without reading it
- [ ] You've decided whether the FS-guard toggle is in or out
- [ ] Timed: slides 1–9 ≈ 7 min, app ≈ 8 min, slides 10–13 ≈ 5 min
- [ ] Laptop won't sleep; notifications off; browser zoom set for the projector
- [ ] `slides.html` opened once on the presentation machine (font fallback check)
