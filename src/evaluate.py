"""Evaluate the chatbot on a held-out question set.

Usage:
  python -m src.evaluate                              # both engines, data/test_set.csv
  python -m src.evaluate --modes tfidf                # one engine
  python -m src.evaluate --data data/diagnostic_set.csv --tag diagnostic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.preprocess import detect_language
from src.retriever import HybridWorkoutChatbot

OUT_DIR = Path("outputs")
FAQ_CATS = {"ordinary", "paraphrase", "negation"}


def judge(row: pd.Series, res: dict) -> bool:
    """Was the final behaviour right for this kind of question?"""
    cat = row["category"]
    if cat == "program_rec":
        if not res["top_programs"]:
            return False
        first = res["top_programs"][0]
        return (
            row["expected_level"].lower() in first["level"].lower()
            and row["expected_equipment"].lower() in first["equipment"].lower()
        )
    if cat == "safety_redirect":
        return res["status"] == "safety_redirect"
    if cat == "out_of_scope":
        return res["status"] == "fallback"
    if cat == "ambiguous":
        return res["status"] == "clarify"
    # FAQ: the exact topic must be answered, not only the same broad intent
    return res["status"] == "answered" and res.get("top_k_topics", [""])[0] == row["expected_topic"]


def run_eval(mode: str, data: Path, bot: HybridWorkoutChatbot | None = None):
    bot = bot or HybridWorkoutChatbot(mode=mode)  # type: ignore[arg-type]
    df = pd.read_csv(data).fillna("")
    rows = []
    for _, r in df.iterrows():
        res = bot.reply(str(r["query"]))
        topics = res.get("top_k_topics", [])
        rank = topics.index(r["expected_topic"]) + 1 if r["expected_topic"] in topics else 0
        is_faq = r["category"] in FAQ_CATS
        correct = judge(r, res)
        rows.append(
            {
                "mode": mode,
                "test_id": r["test_id"],
                "category": r["category"],
                "language": r["language"],
                "query": r["query"],
                "expected_topic": r["expected_topic"],
                "layer": res["layer"],
                "status": res["status"],
                "score": res["score"],
                "top1_program": res["top_programs"][0]["title"] if res["top_programs"] else "",
                "top3_topics": "|".join(topics),
                "correct": int(correct),
                # a confident but wrong reply is worse than asking the user to clarify
                "wrong_answer": int(not correct and res["status"] == "answered"),
                "top1": int(rank == 1) if is_faq else None,
                "hit_at_3": int(rank > 0) if is_faq else None,
                "rr": (1.0 / rank if rank else 0.0) if is_faq else None,
                "language_ok": int(detect_language(str(r["query"])) == r["language"]),
            }
        )
    out = pd.DataFrame(rows)
    faq = out[out["category"].isin(FAQ_CATS)]

    def acc(cat: str) -> float:
        return float(out.loc[out["category"] == cat, "correct"].mean())

    summary = {
        "Overall Acc": float(out["correct"].mean()),
        "FAQ Answered Correctly": float(faq["correct"].mean()),
        "FAQ Top-1": float(faq["top1"].mean()),
        "FAQ Recall@3": float(faq["hit_at_3"].mean()),
        "FAQ MRR": float(faq["rr"].mean()),
        "Program Acc": acc("program_rec"),
        "Safety Recall": acc("safety_redirect"),
        "Out-of-scope Acc": acc("out_of_scope"),
        "Ambiguous Acc": acc("ambiguous"),
        "Wrong Answers": float(out["wrong_answer"].sum()),
    }
    return summary, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/test_set.csv"))
    ap.add_argument("--modes", nargs="+", default=["tfidf", "sbert"], choices=["tfidf", "sbert"])
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    end = f"_{args.tag}" if args.tag else ""

    summaries, logs = {}, []
    for mode in args.modes:
        print(f"Evaluating {mode} on {args.data} ...")
        summaries[mode], log = run_eval(mode, args.data)
        logs.append(log)

    summary = pd.DataFrame(summaries).T.round(4)
    print("\n" + summary.T.to_string())
    summary.to_csv(OUT_DIR / f"eval_summary{end}.csv")
    full = pd.concat(logs, ignore_index=True)
    full.to_csv(OUT_DIR / f"eval_results{end}.csv", index=False)
    full[full["correct"] == 0].to_csv(OUT_DIR / f"failures_to_analyse{end}.csv", index=False)

    cols = [c for c in summary.columns if c != "Wrong Answers"]
    ax = summary[cols].T.plot(kind="barh", figsize=(8.5, 5), xlim=(0, 1.08))
    ax.invert_yaxis()
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlabel("Score (0 to 1)")
    ax.set_title(f"WorkoutMate MY on {args.data.name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"metrics_comparison{end}.png", dpi=200)
    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
