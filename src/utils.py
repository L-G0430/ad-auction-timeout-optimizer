"""Utility helpers for reproducibility and persistence."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_pickle(obj, path: str | Path) -> None:
    ensure_parent_dir(path)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path):
    with open(path, "rb") as f:
        return pickle.load(f)
