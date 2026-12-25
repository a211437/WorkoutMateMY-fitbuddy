"""Evaluate TF-IDF baseline vs Sentence-BERT primary on held-out data/test_set.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.retriever import HybridWorkoutChatbot

TEST_PATH = Path("data/test_set.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def run_eval(mode: str) -> tuple[dict[str, float], pd.DataFrame]:
    bot = HybridWorkoutChatbot(mode=mode)  # type: ignore[arg-type]
    df = pd.read_csv(TEST_PATH).fillna("")
    rows = []

    faq_cats = {"ordinary", "paraphrase", "negation"}
    for _, r in df.iterrows():
        res = bot.reply(str(r["query"]))
        cat = str(r["category"]).strip()
        exp_intent = str(r["expected_intent"]).strip()
        exp_level = str(r.get("expected_level", "")).strip().lower()
        exp_equip = str(r.get("expected_equipment", "")).strip().lower()

        top_k = res["top_k_intents"]
        pred_intent = res["intent"]

        if cat == "program_rec":
            ok_intent = pred_intent == "workout_program_recommendation" and bool(res["top_programs"])
            if ok_intent and (exp_level or exp_equip):
                top1 = res["top_programs"][0]
                lvl_ok = (not exp_level) or (exp_level in top1["level"].lower())
                eq_ok = (not exp_equip) or (exp_equip in top1["equipment"].lower())
                correct = lvl_ok and eq_ok
            else:
                correct = ok_intent
        elif cat == "safety_redirect":
            correct = res["status"] == "safety_redirect"
        elif cat == "out_of_scope":
            correct = res["status"] == "fallback" and pred_intent == "out_of_scope"
        elif cat == "ambiguous":
            correct = res["status"] == "clarify"
        else:
            correct = res["status"] == "answered" and pred_intent == exp_intent

        rank = (top_k.index(exp_intent) + 1) if exp_intent in top_k else 0
        rr = (1.0 / rank) if rank > 0 else 0.0
        r3 = 1.0 if 1 <= rank <= 3 else 0.0

        rows.append(
            {
                "mode": mode,
                "test_id": r["test_id"],
                "category": cat,
                "language": r["language"],
                "query": r["query"],
                "expected_intent": exp_intent,
                "pred_layer": res["layer"],
                "pred_status": res["status"],
                "pred_intent": pred_intent,
                "score": res["score"],
                "top1_program": res["top_programs"][0]["title"] if res["top_programs"] else "",
                "top3_intents": "|".join(top_k),
                "correct": int(correct),
                "rr": rr if cat in faq_cats else None,
                "hit_at_3": r3 if cat in faq_cats else None,
            }
        )

    out_df = pd.DataFrame(rows)
    faq_df = out_df[out_df["category"].isin(faq_cats)]
    prog_df = out_df[out_df["category"] == "program_rec"]
    safety_df = out_df[out_df["category"] == "safety_redirect"]
    oos_df = out_df[out_df["category"] == "out_of_scope"]

    summary = {
        "Overall Acc": float(out_df["correct"].mean()) if len(out_df) else 0.0,
        "FAQ Top-1 Acc": float(faq_df["correct"].mean()) if len(faq_df) else 0.0,
        "FAQ Recall@3": float(faq_df["hit_at_3"].mean()) if len(faq_df) else 0.0,
        "FAQ MRR": float(faq_df["rr"].mean()) if len(faq_df) else 0.0,
        "Program Match Acc": float(prog_df["correct"].mean()) if len(prog_df) else 0.0,
        "Safety Recall": float(safety_df["correct"].mean()) if len(safety_df) else 0.0,
        "OOS Fallback Acc": float(oos_df["correct"].mean()) if len(oos_df) else 0.0,
    }
    return summary, out_df


def main() -> None:
    summaries, all_logs = {}, []
    for mode in ("tfidf", "sbert"):
        print(f"Evaluating mode={mode}...")
        s, log_df = run_eval(mode)
        summaries[mode] = s
        all_logs.append(log_df)

    summary_df = pd.DataFrame(summaries).T.round(4)
    print("\n=== Evaluation Summary ===")
    print(summary_df.to_string())
    summary_df.to_csv(OUT_DIR / "eval_summary.csv")

    full_df = pd.concat(all_logs, ignore_index=True)
    full_df.to_csv(OUT_DIR / "eval_results.csv", index=False)
    full_df[full_df["correct"] == 0].to_csv(OUT_DIR / "failures_to_analyse.csv", index=False)

    plot_cols = ["FAQ Top-1 Acc", "FAQ Recall@3", "FAQ MRR", "Program Match Acc", "Overall Acc"]
    ax = summary_df[plot_cols].T.plot(kind="bar", figsize=(8.5, 4.5), ylim=(0, 1.05))
    ax.set_title("WorkoutMate MY: TF-IDF Baseline vs Sentence-BERT Primary")
    ax.set_ylabel("Score")
    ax.set_xticklabels(plot_cols, rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "metrics_comparison.png", dpi=200)
    print("\nSaved outputs to outputs/ (CSV + metrics_comparison.png)")


if __name__ == "__main__":
    main()