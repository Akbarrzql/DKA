from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def triangular(x, a: float, b: float, c: float):
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if a == b else (x - a) / (b - a)
    right = np.ones_like(x) if b == c else (c - x) / (c - b)
    return np.maximum(np.minimum(left, right), 0.0)


def trapezoidal(x, a: float, b: float, c: float, d: float):
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if a == b else (x - a) / (b - a)
    right = np.ones_like(x) if c == d else (d - x) / (d - c)
    return np.maximum(np.minimum(np.minimum(left, 1.0), right), 0.0)


def fuzzify(avg_delay: float, utilization: float, payment_ratio: float) -> dict:
    delay = float(np.clip(avg_delay, -2, 8))
    util = float(np.clip(utilization, 0, 2))
    ratio = float(np.clip(payment_ratio, 0, 2))
    return {
        "delay": {
            "low": float(trapezoidal(delay, -2, -2, 0, 1)),
            "medium": float(triangular(delay, 0, 1.5, 3)),
            "high": float(trapezoidal(delay, 2, 4, 8, 8)),
        },
        "util": {
            "low": float(trapezoidal(util, 0, 0, 0.3, 0.5)),
            "medium": float(triangular(util, 0.3, 0.65, 1.0)),
            "high": float(trapezoidal(util, 0.8, 1.0, 2.0, 2.0)),
        },
        "payment": {
            "low": float(trapezoidal(ratio, 0, 0, 0.05, 0.15)),
            "medium": float(triangular(ratio, 0.05, 0.25, 0.5)),
            "high": float(trapezoidal(ratio, 0.3, 0.6, 2.0, 2.0)),
        },
    }


@dataclass(frozen=True)
class Rule:
    delay: str
    utilization: str
    payment: str
    risk: str


RULES = [
    Rule("high", "high", "low", "high"),
    Rule("high", "high", "medium", "high"),
    Rule("high", "medium", "low", "high"),
    Rule("high", "low", "low", "high"),
    Rule("high", "low", "medium", "high"),
    Rule("high", "medium", "medium", "high"),
    Rule("high", "high", "high", "medium"),
    Rule("medium", "high", "low", "high"),
    Rule("medium", "high", "medium", "high"),
    Rule("medium", "medium", "low", "medium"),
    Rule("medium", "medium", "medium", "medium"),
    Rule("medium", "low", "low", "medium"),
    Rule("medium", "low", "medium", "low"),
    Rule("medium", "low", "high", "low"),
    Rule("medium", "medium", "high", "low"),
    Rule("medium", "high", "high", "medium"),
    Rule("low", "high", "low", "medium"),
    Rule("low", "high", "medium", "medium"),
    Rule("low", "high", "high", "low"),
    Rule("low", "medium", "low", "medium"),
    Rule("low", "medium", "medium", "low"),
    Rule("low", "medium", "high", "low"),
    Rule("low", "low", "low", "low"),
    Rule("low", "low", "medium", "low"),
    Rule("low", "low", "high", "low"),
]


def rule_strengths(avg_delay: float, utilization: float, payment_ratio: float):
    memberships = fuzzify(avg_delay, utilization, payment_ratio)
    strengths = []
    for rule in RULES:
        strength = min(
            memberships["delay"][rule.delay],
            memberships["util"][rule.utilization],
            memberships["payment"][rule.payment],
        )
        strengths.append((rule, strength))
    return memberships, strengths


def mamdani_score(avg_delay: float, utilization: float, payment_ratio: float) -> float:
    _, strengths = rule_strengths(avg_delay, utilization, payment_ratio)
    universe = np.linspace(0, 100, 501)
    output_sets = {
        "low": trapezoidal(universe, 0, 0, 25, 45),
        "medium": triangular(universe, 30, 50, 70),
        "high": trapezoidal(universe, 55, 75, 100, 100),
    }
    aggregated = np.zeros_like(universe)
    for rule, strength in strengths:
        aggregated = np.maximum(
            aggregated, np.minimum(strength, output_sets[rule.risk])
        )
    denominator = aggregated.sum()
    return float((universe * aggregated).sum() / denominator) if denominator else 50.0


def sugeno_score(avg_delay: float, utilization: float, payment_ratio: float) -> float:
    _, strengths = rule_strengths(avg_delay, utilization, payment_ratio)
    inputs = {
        "delay": float(np.clip((avg_delay + 2) / 10, 0, 1)),
        "util": float(np.clip(utilization, 0, 1)),
        "payment": float(np.clip(payment_ratio, 0, 1)),
    }
    base = {"low": 18.0, "medium": 50.0, "high": 82.0}
    weighted_sum = 0.0
    total_strength = 0.0
    for rule, strength in strengths:
        consequence = np.clip(
            base[rule.risk]
            + 12 * inputs["delay"]
            + 8 * inputs["util"]
            - 10 * inputs["payment"],
            0,
            100,
        )
        weighted_sum += strength * consequence
        total_strength += strength
    return float(weighted_sum / total_strength) if total_strength else 50.0


def risk_label(score: float) -> str:
    if score < 35:
        return "Rendah"
    if score < 65:
        return "Sedang"
    return "Tinggi"


def predict_frame(df: pd.DataFrame, method: str = "mamdani") -> np.ndarray:
    scorer = mamdani_score if method.lower() == "mamdani" else sugeno_score
    return np.array(
        [
            scorer(row.AVG_PAY_STATUS, row.CREDIT_UTILIZATION, row.PAYMENT_RATIO)
            for row in df.itertuples()
        ]
    )

