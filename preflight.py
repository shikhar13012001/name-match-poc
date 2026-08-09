"""
Pre-demo preflight check.

    python preflight.py                     # check environment + shipped data
    python preflight.py my_real_pairs.csv   # also validate YOUR seed file

Run this first. It catches the things that actually break a demo - versions,
ports, encodings, malformed seed data, missing artifacts, dead presets -
before you are standing in front of people.

Exit code 0 = clear to demo. 1 = something needs attention.
"""
from __future__ import annotations

import importlib
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    icon = {"PASS": "  ok  ", "WARN": " warn ", "FAIL": " FAIL "}[status]
    print(f"[{icon}] {name}" + (f"\n         {detail}" if detail else ""))


# ---------------------------------------------------------------------------
print("\n=== 1. PYTHON & PACKAGES ===")
v = sys.version_info
check("Python >= 3.10", PASS if v >= (3, 10) else FAIL,
      f"found {v.major}.{v.minor}.{v.micro}")

PKGS = {
    "pandas": "2.0", "numpy": "1.24", "sklearn": "1.3", "lightgbm": "4.0",
    "jellyfish": "1.0", "rapidfuzz": "3.0", "flask": "3.0", "streamlit": "1.49",
    "pyarrow": "14.0",
}
for pkg, minv in PKGS.items():
    try:
        mod = importlib.import_module(pkg)
        got = getattr(mod, "__version__", "?")
        ok = True
        try:
            tup = lambda s: tuple(int(x) for x in str(s).split(".")[:2])
            ok = tup(got) >= tup(minv)
        except Exception:
            ok = True
        check(f"{pkg} >= {minv}", PASS if ok else WARN, f"found {got}")
    except ImportError:
        check(f"{pkg} >= {minv}", FAIL, "not installed - pip install -r requirements.txt")

# streamlit width= API (needs >= 1.49; app.py uses width="stretch")
try:
    import streamlit as st
    sv = tuple(int(x) for x in st.__version__.split(".")[:2])
    if sv < (1, 49):
        check("streamlit width= API", FAIL,
              f"streamlit {st.__version__} does not support width='stretch'. "
              "Either upgrade, or sed -i 's/width=\"stretch\"/use_container_width=True/g' app.py")
    else:
        check("streamlit width= API", PASS)
except Exception:
    pass

# ---------------------------------------------------------------------------
print("\n=== 2. PORTS ===")
def port_free(p: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", p)) != 0

for port, what in [(5001, "Flask API"), (8501, "Streamlit")]:
    if port_free(port):
        check(f"port {port} free ({what})", PASS)
    else:
        extra = ""
        if port == 5001 and sys.platform == "darwin":
            extra = ("macOS AirPlay Receiver binds 5000/5001. "
                     "Turn it off in System Settings > General > AirDrop & Handoff, "
                     "or set API_PORT = 5055 in src/config.py")
        check(f"port {port} free ({what})", WARN,
              extra or f"something is already listening on {port}")

# ---------------------------------------------------------------------------
print("\n=== 3. PROJECT FILES ===")
for rel in ["src/config.py", "src/pipeline.py", "app.py", "slides.html",
            "requirements.txt", "data/seed_pairs.csv"]:
    p = ROOT / rel
    check(f"{rel}", PASS if p.exists() else FAIL,
          "" if p.exists() else "missing")

print("\n=== 4. TRAINED ARTIFACTS ===")
arts = ["artifacts/fs_model.json", "artifacts/lgbm_model.pkl",
        "artifacts/metrics.json", "artifacts/trust_replay.csv",
        "artifacts/surname_tf.json"]
missing = [a for a in arts if not (ROOT / a).exists()]
if missing:
    check("artifacts present", FAIL,
          f"missing {missing} - run: python -m src.run_all")
else:
    check("artifacts present", PASS)

# ---------------------------------------------------------------------------
print("\n=== 5. SEED CSV ===")
seed_arg = sys.argv[1] if len(sys.argv) > 1 else None
seed_path = Path(seed_arg) if seed_arg else (ROOT / "data" / "seed_pairs.csv")

if not seed_path.exists():
    check(f"seed file {seed_path.name}", FAIL, "not found")
else:
    import pandas as pd
    df, enc_used, err = None, None, None
    for enc in ["utf-8", "utf-8-sig", "cp1252", "latin-1"]:
        try:
            df = pd.read_csv(seed_path, dtype=str, encoding=enc)
            enc_used = enc
            break
        except (UnicodeDecodeError, LookupError) as e:
            err = e
        except Exception as e:
            err = e
            break

    if df is None:
        check("seed readable", FAIL, f"{err}")
    else:
        if enc_used == "utf-8":
            check("seed encoding", PASS, "utf-8")
        else:
            check("seed encoding", WARN,
                  f"file is {enc_used}, not utf-8. generate_data.load_seed() reads "
                  f"without an explicit encoding and WILL mangle accented names. "
                  f"Fix: re-save as UTF-8, or add encoding='{enc_used}' to the "
                  f"pd.read_csv call in src/generate_data.py")

        cols = set(df.columns)
        need = {"payer_name", "account_holder_name"}
        if need <= cols:
            check("required columns", PASS, f"{sorted(need)}")
        else:
            check("required columns", FAIL,
                  f"missing {need - cols}; found {sorted(cols)[:8]}")

        if need <= cols:
            d = df[["payer_name", "account_holder_name"]].fillna("")
            d = d[(d.payer_name.str.strip() != "") &
                  (d.account_holder_name.str.strip() != "")]
            check("non-empty rows", PASS if len(d) >= 50 else WARN,
                  f"{len(d)} usable rows"
                  + ("" if len(d) >= 50 else " - thin; population variety will suffer"))

            sys.path.insert(0, str(ROOT))
            try:
                from src.normalization import split_name
                fores, surs, one_token = set(), set(), 0
                for col in ["payer_name", "account_holder_name"]:
                    for n in d[col]:
                        f, s = split_name(n)
                        if not f:
                            one_token += 1
                        if f and len(f) > 1:
                            fores.add(f)
                        if s and len(s) > 1:
                            surs.add(s)
                check("parseable name pool", PASS if (len(fores) >= 5 and len(surs) >= 5) else FAIL,
                      f"{len(fores)} forenames / {len(surs)} surnames"
                      + ("" if len(fores) >= 5 and len(surs) >= 5
                         else " - build_population() raises below 5 of each"))
                if one_token:
                    check("single-token names", WARN,
                          f"{one_token} values have no forename/surname split "
                          f"(corporate or mononym) - they still score, just weakly")

                from src.generate_data import characterize_seed
                cat = characterize_seed(d.reset_index(drop=True))
                vc = cat.category.value_counts().to_dict()
                c1 = vc.get("cat1_noisy_variant", 0) / max(len(cat), 1)
                check("seed characterization", PASS,
                      f"{vc}  ->  Cat-1 rate = {c1:.1%} "
                      f"(this is your STP ceiling, and a slide-worthy number)")
            except Exception as e:
                check("seed parse", WARN, f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------------------
print("\n=== 6. END-TO-END SCORE ===")
try:
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from src import api
    c = api.app.test_client()
    h = c.get("/health").get_json()
    check("API boots", PASS,
          f"{h['n_accounts']} accounts, {h['n_identities']} identities, "
          f"ML loaded={h['ml_model_loaded']}")

    acc = pd.read_csv(ROOT / "data" / "accounts.csv")
    a0 = acc.iloc[0]
    r = c.post("/score", json={"account_id": a0.account_id,
                               "payer_name": a0.cardholder_name}).get_json()
    ok = r["decision"] == "AUTO_RESOLVE_CARDHOLDER"
    check("exact cardholder -> auto-resolve", PASS if ok else FAIL,
          f"got {r['decision']}")

    r2 = c.post("/score", json={"account_id": a0.account_id,
                                "payer_name": "Zzzz Qqqqq Wwww"}).get_json()
    ok2 = r2["decision"].startswith("REVIEW")
    check("unknown payer -> review", PASS if ok2 else FAIL, f"got {r2['decision']}")

    # trust states actually reached
    trust = api.STATE["trust"]
    from collections import Counter
    states = Counter(x.state for x in trust.records.values())
    has_trusted = states.get("trusted", 0) > 0
    check("trusted identities exist (for the repeat-payer demo)",
          PASS if has_trusted else FAIL, dict(states))

    has_susp = states.get("suspended", 0) > 0
    check("suspended identities exist (for the override demo)",
          PASS if has_susp else WARN, f"{states.get('suspended', 0)} suspended")
except Exception as e:
    check("API smoke test", FAIL, f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------------------
print("\n=== 7. DEMO PRESETS ===")
try:
    import pandas as pd
    idt = pd.read_csv(ROOT / "data" / "identities.csv")
    found = None
    for a, grp in idt.groupby("account_id"):
        ch = grp[grp.identity_type == "cardholder"]
        al = grp[grp.identity_type == "alternate_payer"]
        if ch.empty or al.empty:
            continue
        n1, n2 = ch.iloc[0]["name"], al.iloc[0]["name"]
        if (n1.split()[-1] == n2.split()[-1]
                and n1.split()[0][0] == n2.split()[0][0]):
            found = (a, n1, n2)
            break
    check("ambiguity preset has a case (FS-guard slide)",
          PASS if found else WARN,
          f"{found[0]}: {found[1]} vs {found[2]}" if found
          else "no shared-surname same-initial pair in this population - the "
               "'Ambiguous' preset will fall back and REC 10/11 will have no live example")
except Exception as e:
    check("preset check", WARN, str(e))

# ---------------------------------------------------------------------------
print("\n=== 8. SLIDES vs ARTIFACTS ===")
try:
    import json
    m = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
    s = (ROOT / "slides.html").read_text()
    b = m["business"]
    pairs = [
        (f"{b['total_events']:,}", "total events"),
        (f"{b['auto_resolution_rate']*100:.1f}%", "auto-resolution rate"),
        (f"{b['auto_resolved']:,}", "auto-resolved count"),
        (f"{m['fs_test']['pr_auc']:.4f}", "FS PR-AUC"),
        (f"{m['ml_test']['pr_auc']:.4f}", "ML PR-AUC"),
    ]
    stale = [(val, what) for val, what in pairs if val not in s]
    if stale:
        check("slide figures match artifacts", FAIL,
              "slides.html is STALE for: "
              + ", ".join(f"{w} (now {v})" for v, w in stale)
              + ". You regenerated data but slides.html has the old numbers "
                "hardcoded. Either edit slides.html, or demo on the dataset the "
                "slides were built from.")
    else:
        check("slide figures match artifacts", PASS, "all spot-checked values agree")
except Exception as e:
    check("slides check", WARN, str(e))

# ---------------------------------------------------------------------------
n_fail = sum(1 for _, s, _ in results if s == FAIL)
n_warn = sum(1 for _, s, _ in results if s == WARN)
print("\n" + "=" * 66)
print(f"  {len(results)} checks · {n_fail} FAIL · {n_warn} WARN")
print("=" * 66)
if n_fail:
    print("\n  NOT clear to demo. Fix the FAIL lines above.")
    for nm, s, d in results:
        if s == FAIL:
            print(f"    - {nm}: {d}")
elif n_warn:
    print("\n  Clear to demo, but read the WARN lines - each is a live-demo trap.")
else:
    print("\n  Clear to demo.")
sys.exit(1 if n_fail else 0)
