"""Made-up data for the prototype: delayed bleeding after colonoscopic resection.

Same simulation as ``examples/theory_bleeding/build.py`` (Learn chapter 6), plus
one post-treatment variable, ``hospital_days``. Columns shared with the Learn
data are identical for the same ``n`` and ``seed``.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate(n: int = 3000, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(68, 10, n), 30, 95).round()
    male = rng.binomial(1, 0.6, n)
    antithrombotic = rng.binomial(1, _expit(-1.6 + 0.08 * (age - 68)))
    hypertension = rng.binomial(1, _expit(-0.4 + 0.09 * (age - 68) + 1.8 * antithrombotic))
    size_mm = np.clip(np.exp(rng.normal(np.log(14), 0.55, n)), 5, 80).round()
    proximal = rng.binomial(1, 0.55, n)
    clip = rng.binomial(
        1,
        _expit(-2.4 + 1.8 * (size_mm >= 20) + 0.08 * (size_mm - 15) + 1.6 * antithrombotic + 0.8 * proximal),
    )
    clip_effect = np.where(size_mm >= 20, -1.0, -0.2)
    logit = (
        -3.6
        + 0.15 * (age - 70) / 10
        + 0.9 * antithrombotic
        + 0.55 * (size_mm - 15) / 10
        + 0.6 * proximal
        + clip_effect * clip
    )
    bleed = rng.binomial(1, _expit(logit))
    # Decided after treatment: longer with a clip, much longer after bleeding.
    hospital_days = 1 + rng.poisson(0.3 + 0.2 * clip + 3.0 * bleed)
    return pl.DataFrame(
        {
            "patient_id": np.arange(1, n + 1),
            "age": age.astype(int),
            "male": male,
            "antithrombotic": antithrombotic,
            "hypertension": hypertension,
            "size_mm": size_mm.astype(int),
            "proximal": proximal,
            "clip": clip,
            "bleed": bleed,
            "hospital_days": hospital_days,
        }
    )
