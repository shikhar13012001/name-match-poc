"""
Name normalization aligned to the EPC Verification of Payee (VOP) Scheme
Rulebook clean-up rules, extended for French / Francophone name structure.

The VOP recommendations require, before matching:
  - ignore case
  - normalize diacritics and accents
  - strip non-alphabetic punctuation
  - remove honorifics / titles
  - truncate leading and trailing spaces

Everything here is deterministic. No model, no training. A meaningful share
of "name mismatch" exceptions clear on normalization alone, which is worth
measuring separately from anything the scorer contributes.
"""
from __future__ import annotations

import re
import unicodedata

# Honorifics and titles seen in French payment narratives.
TITLES = {
    "m", "mr", "mme", "mlle", "monsieur", "madame", "mademoiselle",
    "dr", "docteur", "me", "maitre", "prof", "professeur",
    "sir", "miss", "mrs", "ms",
}

# French nobiliary / prepositional particles.
PARTICLES = {
    "de", "du", "des", "le", "la", "les", "da", "di", "van", "von",
    "el", "al", "ben", "bin", "ould", "dit",
}

# Corporate / legal-entity suffixes, useful for detecting non-person payers.
CORPORATE_TOKENS = {
    "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "gie", "asso",
    "association", "societe", "ste", "cie", "company", "ltd", "gmbh",
    "bv", "nv", "srl", "spa", "plc", "inc", "corp", "llc",
}

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"\d")


def strip_diacritics(text: str) -> str:
    """e -> e, c -> c, u -> u. NFD decompose then drop combining marks."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def basic_clean(name: str) -> str:
    """VOP clean-up: lowercase, de-accent, strip punctuation, collapse spaces."""
    if not name:
        return ""
    out = strip_diacritics(str(name)).lower()
    out = out.replace("-", " ").replace("'", " ")
    out = _PUNCT_RE.sub(" ", out)
    out = _WS_RE.sub(" ", out).strip()
    return out


def tokens(name: str) -> list[str]:
    return [t for t in basic_clean(name).split(" ") if t]


def strip_titles(toks: list[str]) -> list[str]:
    return [t for t in toks if t not in TITLES]


def strip_particles(toks: list[str]) -> list[str]:
    kept = [t for t in toks if t not in PARTICLES]
    return kept if kept else toks


def normalize(name: str, drop_particles: bool = False) -> str:
    """Full normalization pipeline -> canonical space-joined token string."""
    toks = strip_titles(tokens(name))
    if drop_particles:
        toks = strip_particles(toks)
    return " ".join(toks)


def normalize_sorted(name: str, drop_particles: bool = True) -> str:
    """Order-insensitive form. Handles surname-first vs forename-first."""
    toks = strip_titles(tokens(name))
    if drop_particles:
        toks = strip_particles(toks)
    return " ".join(sorted(toks))


def split_name(name: str) -> tuple[str, str]:
    """
    Best-effort (forename, surname) split.

    Heuristic and deliberately simple: first token is the forename, the last
    non-particle token is the surname. Real payment narratives carry no field
    structure, so any split is a guess - which is exactly why the scorer also
    uses order-insensitive whole-name features rather than relying on this.
    """
    toks = strip_titles(tokens(name))
    if not toks:
        return "", ""
    if len(toks) == 1:
        return "", toks[0]
    forename = toks[0]
    surname_toks = [t for t in toks[1:] if t not in PARTICLES]
    surname = surname_toks[-1] if surname_toks else toks[-1]
    return forename, surname


def is_initial(token: str) -> bool:
    return len(token) == 1 and token.isalpha()


def looks_corporate(name: str) -> bool:
    return bool(set(tokens(name)) & CORPORATE_TOKENS)


def has_digits(name: str) -> bool:
    return bool(_DIGIT_RE.search(str(name or "")))


def exact_after_normalization(a: str, b: str) -> bool:
    """Did the two names collapse to the same string after VOP clean-up?"""
    return normalize(a) == normalize(b) and normalize(a) != ""


def exact_after_full_normalization(a: str, b: str) -> bool:
    """Order-insensitive, particle-free equality."""
    na, nb = normalize_sorted(a), normalize_sorted(b)
    return na == nb and na != ""
