"""Small shared helpers."""
from __future__ import annotations

import json
from pathlib import Path

import jellyfish

from . import config as C


def ensure_dirs() -> None:
    for d in (C.DATA_DIR, C.ARTIFACT_DIR, C.CONTRACT_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def jw(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return float(jellyfish.jaro_winkler_similarity(a, b))


def save_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)
