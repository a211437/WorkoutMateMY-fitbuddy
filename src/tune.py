"""Choose the confidence thresholds on data/dev_set.csv (never on the test set).

Each dev question scores +1 for the right behaviour, -1 for a confident wrong
reply, and 0 for a clarifying question or an unnecessary fallback.

Usage: python -m src.tune --modes tfidf sbert
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluate import run_eval
from src.retriever import THRESHOLDS_PATH, HybridWorkoutChatbot

DEV_PATH = Path("data/dev_set.csv")


def tune(mode: str) -> dict[str, float]:
    bot = HybridWorkoutChatbot(mode=mode)  # type: ignore[arg-type]
    results = []
    for high in np.arange(0.10, 0.86, 0.025):
        for low in np.arange(0.05, high, 0.025):
            bot.high, bot.low = float(high), float(low)
            _, log = run_eval(mode, DEV_PATH, bot)
            results.append((int(log["correct"].sum() - log["wrong_answer"].sum()), int(log["correct"].sum()), high, low))
    best = max(r[:2] for r in results)
    # several pairs can tie: take the middle one so the choice is not on an edge
    ties = [r for r in results if r[:2] == best]
    pick = ties[len(ties) // 2]
    print(f"{mode}: high={pick[2]:.3f} low={pick[3]:.3f} | dev score {pick[0]}, correct {pick[1]}/{len(log)} ({len(ties)} tied pairs)")
    return {"high": round(float(pick[2]), 3), "low": round(float(pick[3]), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["tfidf", "sbert"], choices=["tfidf", "sbert"])
    args = ap.parse_args()
    saved = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8")) if THRESHOLDS_PATH.exists() else {}
    for mode in args.modes:
        saved[mode] = tune(mode)
    THRESHOLDS_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
