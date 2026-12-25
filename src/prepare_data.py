"""Clean Kaggle 600K+ Fitness Exercise & Workout Program Dataset.

Reads:
  data/raw/program_summary.csv
  data/raw/programs_detailed_boostcamp_kaggle.csv

Writes:
  data/programs_clean.csv   (deduped programs with normalized text & search_text)
  data/program_week1.csv    (Week 1 schedules only for fast live chatbot lookup)
  data/eda_stats.json       (exact cleaning stats to paste into Report Section 2)
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)


def norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def pick_col(cols: list[str], candidates: list[str]) -> str | None:
    for cand in candidates:
        if cand in cols:
            return cand
    return None


def parse_list_cell(val: object) -> str:
    """Turn \"['Beginner', 'Novice']\" or plain text into 'Beginner, Novice'."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple, set)):
                s = ", ".join(str(x).strip() for x in parsed if str(x).strip())
        except (ValueError, SyntaxError):
            s = s.strip("[]").replace("'", "").replace('"', "")
    return re.sub(r"\s+", " ", s).strip()


def norm_title(val: object) -> str:
    if pd.isna(val):
        return ""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def format_reps(val: object) -> tuple[str, bool]:
    """Convert numeric reps: negative values = seconds (per Kaggle data dictionary)."""
    if pd.isna(val):
        return "N/A", False
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val).strip() or "N/A", False
    if math.isnan(num):
        return "N/A", False
    if num < 0:
        return f"{abs(int(round(num)))} sec", True
    if num == 0:
        return "N/A", False
    return f"{int(round(num))} reps", False


def main() -> None:
    summary_path = RAW_DIR / "program_summary.csv"
    detail_path = RAW_DIR / "programs_detailed_boostcamp_kaggle.csv"

    if not summary_path.exists() or not detail_path.exists():
        raise FileNotFoundError(
            "Missing raw files! Download both CSVs from Kaggle and place them in data/raw/:\n"
            f"  - {summary_path}\n  - {detail_path}"
        )

    # 1. Clean program_summary.csv
    prog = pd.read_csv(summary_path, low_memory=False)
    prog.columns = [norm_col(c) for c in prog.columns]
    print("program_summary.csv raw shape:", prog.shape)
    print("program_summary.csv columns:", list(prog.columns))

    p_title = pick_col(list(prog.columns), ["title", "program_name", "name"])
    p_desc = pick_col(list(prog.columns), ["description", "desc"])
    p_level = pick_col(list(prog.columns), ["level", "levels", "difficulty"])
    p_goal = pick_col(list(prog.columns), ["goal", "goals"])
    p_equip = pick_col(list(prog.columns), ["equipment", "equipments"])
    p_len = pick_col(list(prog.columns), ["program_length", "length", "weeks"])
    p_time = pick_col(list(prog.columns), ["time_per_workout", "duration", "workout_time"])
    p_total = pick_col(list(prog.columns), ["total_exercises", "number_of_exercises", "exercise_count"])

    if not p_title:
        raise ValueError(f"Could not find a title column in {list(prog.columns)}")

    raw_prog_count = len(prog)
    clean_prog = pd.DataFrame(
        {
            "title": prog[p_title].fillna("").astype(str).str.strip(),
            "description": prog[p_desc].fillna("").astype(str).str.strip() if p_desc else "",
            "level": prog[p_level].apply(parse_list_cell) if p_level else "",
            "goal": prog[p_goal].apply(parse_list_cell) if p_goal else "",
            "equipment": prog[p_equip].apply(parse_list_cell) if p_equip else "",
            "program_length": pd.to_numeric(prog[p_len], errors="coerce") if p_len else float("nan"),
            "time_per_workout": pd.to_numeric(prog[p_time], errors="coerce") if p_time else float("nan"),
            "total_exercises": pd.to_numeric(prog[p_total], errors="coerce") if p_total else float("nan"),
        }
    )

    clean_prog = clean_prog[clean_prog["title"] != ""].copy()
    clean_prog["title_norm"] = clean_prog["title"].apply(norm_title)
    clean_prog = clean_prog.drop_duplicates(
        subset=["title_norm", "level", "goal", "equipment"], keep="first"
    ).reset_index(drop=True)
    clean_prog.insert(0, "program_id", [f"PRG{i+1:04d}" for i in range(len(clean_prog))])

    clean_prog["search_text"] = (
        clean_prog["title"]
        + " | Level: " + clean_prog["level"]
        + " | Goal: " + clean_prog["goal"]
        + " | Equipment: " + clean_prog["equipment"]
        + " | " + clean_prog["description"].str.slice(0, 450)
    )

    title_to_pid = clean_prog.drop_duplicates("title_norm").set_index("title_norm")["program_id"].to_dict()

    # 2. Stream programs_detailed_boostcamp_kaggle.csv in chunks -> extract Week 1 schedules only
    header_cols = [norm_col(c) for c in pd.read_csv(detail_path, nrows=0).columns]
    print("\nprograms_detailed_boostcamp_kaggle.csv columns:", header_cols)

    d_title = pick_col(header_cols, ["title", "program_name", "name"])
    d_week = pick_col(header_cols, ["week"])
    d_day = pick_col(header_cols, ["day"])
    d_ex = pick_col(header_cols, ["exercise_name", "exercise"])
    d_sets = pick_col(header_cols, ["sets"])
    d_reps = pick_col(header_cols, ["reps"])
    d_int = pick_col(header_cols, ["intensity"])

    total_raw_exercises = 0
    neg_reps_converted = 0
    week1_chunks: list[pd.DataFrame] = []

    for chunk in pd.read_csv(detail_path, chunksize=100_000, low_memory=False):
        chunk.columns = [norm_col(c) for c in chunk.columns]
        total_raw_exercises += len(chunk)

        if not (d_title and d_ex):
            raise ValueError(f"Expected title and exercise_name columns; got {header_cols}")

        if d_week:
            wk_num = pd.to_numeric(chunk[d_week], errors="coerce")
            chunk = chunk[wk_num == 1].copy()
        else:
            chunk = chunk.copy()

        if chunk.empty:
            continue

        chunk["title_norm"] = chunk[d_title].apply(norm_title)
        chunk["program_id"] = chunk["title_norm"].map(title_to_pid)
        chunk = chunk[chunk["program_id"].notna()].copy()

        if chunk.empty:
            continue

        if d_reps:
            rep_results = chunk[d_reps].apply(format_reps)
            reps_disp = rep_results.apply(lambda t: t[0])
            neg_reps_converted += int(rep_results.apply(lambda t: t[1]).sum())
        else:
            reps_disp = "N/A"

        out_chunk = pd.DataFrame(
            {
                "program_id": chunk["program_id"].values,
                "week": 1,
                "day": pd.to_numeric(chunk[d_day], errors="coerce").fillna(0).astype(int) if d_day else 1,
                "exercise_name": chunk[d_ex].fillna("").astype(str).str.strip().values,
                "sets": pd.to_numeric(chunk[d_sets], errors="coerce").fillna(0).astype(int) if d_sets else 0,
                "reps_display": reps_disp.values if isinstance(reps_disp, pd.Series) else reps_disp,
                "intensity": chunk[d_int].fillna("").astype(str).str.strip().values if d_int else "",
            }
        )
        out_chunk = out_chunk[out_chunk["exercise_name"] != ""]
        week1_chunks.append(out_chunk)

    week1_df = pd.concat(week1_chunks, ignore_index=True) if week1_chunks else pd.DataFrame()
    if not week1_df.empty:
        week1_df = week1_df.sort_values(["program_id", "day"]).reset_index(drop=True)

    clean_prog.drop(columns=["title_norm"]).to_csv(OUT_DIR / "programs_clean.csv", index=False)
    week1_df.to_csv(OUT_DIR / "program_week1.csv", index=False)

    stats = {
        "raw_programs": raw_prog_count,
        "clean_programs": int(len(clean_prog)),
        "raw_exercise_rows_scanned": total_raw_exercises,
        "week1_schedule_rows_kept": int(len(week1_df)),
        "timed_negative_reps_converted_in_week1": neg_reps_converted,
        "missing_pct_programs": (
            clean_prog[["level", "goal", "equipment", "description"]]
            .eq("")
            .mean()
            .mul(100)
            .round(2)
            .to_dict()
        ),
        "top_levels": clean_prog["level"].value_counts().head(8).to_dict(),
        "top_goals": clean_prog["goal"].value_counts().head(8).to_dict(),
        "top_equipment": clean_prog["equipment"].value_counts().head(8).to_dict(),
    }
    (OUT_DIR / "eda_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== DONE ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()