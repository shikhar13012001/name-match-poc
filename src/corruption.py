"""
Corruption families - the noise model for generating "same person, messy name".

Each family is a named, independently-toggleable transform. Families can be
held out entirely from training (see config.HOLDOUT_CORRUPTION_FAMILIES) so
that test performance measures generalization to unseen noise rather than
memorization of the generator's fingerprint.

Every corrupted name carries the list of families applied, so the evaluation
can be sliced by noise type.
"""
from __future__ import annotations

import random
import unicodedata

from .normalization import PARTICLES, strip_diacritics

TITLE_CHOICES = ["M.", "MME", "MLLE", "MONSIEUR", "MADAME", "DR"]

# Same-phonetics substitutions relevant to French / Francophone spellings.
PHONETIC_SUBS = [
    ("ph", "f"), ("f", "ph"), ("ss", "s"), ("c", "k"), ("k", "c"),
    ("y", "i"), ("i", "y"), ("ou", "u"), ("z", "s"), ("s", "z"),
    ("th", "t"), ("ch", "sh"), ("qu", "k"), ("eau", "o"),
]

# Keyboard-adjacency for realistic typos (AZERTY-ish, close enough for a POC).
ADJACENT = {
    "a": "zqs", "b": "vgn", "c": "xdv", "d": "sfe", "e": "zrd",
    "f": "dgr", "g": "fht", "h": "gjy", "i": "uok", "j": "hkn",
    "k": "jli", "l": "kmo", "m": "ln", "n": "bjm", "o": "ipl",
    "p": "om", "q": "as", "r": "etf", "s": "qdz", "t": "ryg",
    "u": "yio", "v": "cbf", "w": "xs", "x": "wcz", "y": "tuh",
    "z": "aes",
}


def _toks(name: str) -> list[str]:
    return [t for t in str(name).split() if t]


# ---------------------------------------------------------------------------
# Individual corruption families
# ---------------------------------------------------------------------------

def strip_diacritics_f(name: str, rng: random.Random) -> str:
    return strip_diacritics(name)


def initial_forename(name: str, rng: random.Random) -> str:
    t = _toks(name)
    if len(t) < 2:
        return name
    return " ".join([t[0][0] + ("." if rng.random() < 0.5 else "")] + t[1:])


def initial_surname(name: str, rng: random.Random) -> str:
    t = _toks(name)
    if len(t) < 2:
        return name
    return " ".join(t[:-1] + [t[-1][0] + ("." if rng.random() < 0.5 else "")])


def drop_particle(name: str, rng: random.Random) -> str:
    t = _toks(name)
    kept = [x for x in t if x.lower().strip(".") not in PARTICLES]
    return " ".join(kept) if len(kept) >= 1 else name


def reorder_surname_first(name: str, rng: random.Random) -> str:
    t = _toks(name)
    if len(t) < 2:
        return name
    return " ".join([t[-1]] + t[:-1])


def hyphen_split(name: str, rng: random.Random) -> str:
    return name.replace("-", " ")


def hyphen_merge(name: str, rng: random.Random) -> str:
    t = _toks(name)
    if len(t) < 2:
        return name
    i = rng.randrange(len(t) - 1)
    merged = t[:i] + [t[i] + "-" + t[i + 1]] + t[i + 2:]
    return " ".join(merged)


def add_title(name: str, rng: random.Random) -> str:
    return f"{rng.choice(TITLE_CHOICES)} {name}"


def typo_substitute(name: str, rng: random.Random) -> str:
    chars = list(name)
    idxs = [i for i, c in enumerate(chars) if c.isalpha()]
    if not idxs:
        return name
    i = rng.choice(idxs)
    base = strip_diacritics(chars[i]).lower()
    repl = ADJACENT.get(base)
    if not repl:
        return name
    new = rng.choice(repl)
    chars[i] = new.upper() if chars[i].isupper() else new
    return "".join(chars)


def typo_transpose(name: str, rng: random.Random) -> str:
    chars = list(name)
    idxs = [i for i in range(len(chars) - 1) if chars[i].isalpha() and chars[i + 1].isalpha()]
    if not idxs:
        return name
    i = rng.choice(idxs)
    chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


def typo_delete(name: str, rng: random.Random) -> str:
    chars = list(name)
    idxs = [i for i, c in enumerate(chars) if c.isalpha()]
    if len(idxs) <= 3:
        return name
    i = rng.choice(idxs)
    del chars[i]
    return "".join(chars)


def drop_middle_name(name: str, rng: random.Random) -> str:
    t = _toks(name)
    if len(t) < 3:
        return name
    return " ".join([t[0], t[-1]])


def phonetic_substitute(name: str, rng: random.Random) -> str:
    base = name
    rng.shuffle(subs := list(PHONETIC_SUBS))
    for src, dst in subs:
        low = base.lower()
        if src in low:
            i = low.index(src)
            return base[:i] + dst + base[i + len(src):]
    return base


def case_and_spacing(name: str, rng: random.Random) -> str:
    choice = rng.random()
    if choice < 0.4:
        return name.upper()
    if choice < 0.7:
        return name.lower()
    if choice < 0.85:
        return "  ".join(_toks(name))
    return " " + name + "  "


def truncate_embossed(name: str, rng: random.Random) -> str:
    """Card-embossed names are length-capped, so tails get chopped."""
    cap = rng.choice([14, 16, 18, 20])
    return name[:cap].strip()


FAMILIES = {
    "strip_diacritics": strip_diacritics_f,
    "initial_forename": initial_forename,
    "initial_surname": initial_surname,
    "drop_particle": drop_particle,
    "reorder_surname_first": reorder_surname_first,
    "hyphen_split": hyphen_split,
    "hyphen_merge": hyphen_merge,
    "add_title": add_title,
    "typo_substitute": typo_substitute,
    "typo_transpose": typo_transpose,
    "typo_delete": typo_delete,
    "drop_middle_name": drop_middle_name,
    "phonetic_substitute": phonetic_substitute,
    "case_and_spacing": case_and_spacing,
    "truncate_embossed": truncate_embossed,
}


def corrupt(
    name: str,
    rng: random.Random,
    weights: dict[str, float],
    depth_weights: dict[int, float],
    allowed: set[str] | None = None,
) -> tuple[str, list[str]]:
    """
    Apply 1..N corruption transforms to a name.

    Returns (corrupted_name, families_applied). If nothing changed the name,
    families_applied is empty and the caller can treat it as a clean pass.
    """
    pool = {k: v for k, v in weights.items() if v > 0}
    if allowed is not None:
        pool = {k: v for k, v in pool.items() if k in allowed}
    if not pool:
        return name, []

    depths = list(depth_weights.keys())
    dweights = [depth_weights[d] for d in depths]
    depth = rng.choices(depths, weights=dweights, k=1)[0]

    names = list(pool.keys())
    wts = [pool[n] for n in names]
    chosen = []
    for _ in range(depth):
        pick = rng.choices(names, weights=wts, k=1)[0]
        if pick not in chosen:
            chosen.append(pick)

    out = name
    applied = []
    for fam in chosen:
        new = FAMILIES[fam](out, rng)
        if new != out:
            out = new
            applied.append(fam)
    return out, applied
