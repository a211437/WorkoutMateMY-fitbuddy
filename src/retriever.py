"""Hybrid workout chatbot powered by Kaggle 600K+ programs + curated FAQs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from src.preprocess import (
    content_words,
    detect_language,
    expand_for_tfidf,
    normalize_basic,
    prepare_for_embedding,
)

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Confidence thresholds are chosen by `python -m src.tune` on data/dev_set.csv
# and saved here. Never tune them on data/test_set.csv.
THRESHOLDS_PATH = Path("data/thresholds.json")
DEFAULT_THRESHOLDS = {
    "sbert": {"high": 0.60, "low": 0.40},
    "tfidf": {"high": 0.30, "low": 0.15},
}


def load_thresholds(mode: str) -> tuple[float, float]:
    values = dict(DEFAULT_THRESHOLDS[mode])
    if THRESHOLDS_PATH.exists():
        values.update(json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8")).get(mode, {}))
    return float(values["high"]), float(values["low"])


_BODY = (
    r"(knees?|back|joints?|shoulders?|ankles?|wrists?|elbows?|hips?|neck|chest|"
    r"lutut|belakang|sendi|bahu|buku lali|pergelangan|siku|pinggul|leher|dada|jantung)"
)
_PAIN = r"(hurts?|hurting|pain|painful|sakit)"

SAFETY_REGEX = re.compile(
    r"\b("
    r"chest pain|sakit dada|dizz(y|iness)|pening|faint(ed|ing)?|pengsan|"
    r"short(ness)? of breath|sesak nafas|"
    r"(sharp|severe|knee|back|joint|shoulder) pain|sakit (lutut|belakang|sendi|bahu|jantung)|"
    r"swell(ed|ing|s)?|bengkak|injur(y|ed|ies)|kecederaan|fracture|torn|"
    r"diagnos(e|is)|prescrib(e|ed|ing)|medicine|medication|painkillers?|steroids?|ubat|"
    r"pregnant|pregnancy|mengandung|hamil|heart condition|diabetes|asthma|slipped disc|"
    r"eating disorder|anorexi\w*|bulimi\w*|starv(e|ing)|"
    r"sprain(ed|s)?|terseliuh|cedera|patah tulang|"
    r"twisted my|pass(ed|ing)? out|black(ed|ing)? out|pitam|numb(ness)?|kebas|"
    r"(tight(ness)?|ketat)\W+(?:\w+\W+){0,3}?(chest|dada)|(chest|dada)\W+(?:\w+\W+){0,3}?(tight(ness)?|ketat)|"
    # a body part and a pain word within three words of each other, in either order
    + _BODY + r"\W+(?:\w+\W+){0,3}?" + _PAIN + r"|"
    + _PAIN + r"\W+(?:\w+\W+){0,3}?" + _BODY +
    r""
    r")\b",
    flags=re.IGNORECASE,
)

SAFETY_MESSAGE = (
    "I can only share general workout and exercise information—not medical advice, "
    "injury diagnosis, rehab prescriptions, or medication guidance. If you experience "
    "pain, swelling, dizziness, chest discomfort, or have a medical condition or "
    "pregnancy, please stop exercising and consult a doctor or physiotherapist."
)

LEVEL_KEYWORDS = {
    "beginner": ["beginner", "novice", "newbie", "starter", "pemula", "baru mula", "asas"],
    "intermediate": ["intermediate", "pertengahan"],
    "advanced": ["advanced", "expert", "maju"],
}
GOAL_KEYWORDS = {
    "muscle": ["muscle", "hypertrophy", "build muscle", "gain mass", "size", "otot", "bulking", "bodybuilding", "powerbuilding"],
    "strength": ["strength", "stronger", "powerlifting", "kuat", "kekuatan"],
    "fat": ["fat loss", "fat", "lose weight", "weight loss", "weight lose", "lose fat", "cut", "lean", "kurus", "turun berat", "kurangkan berat"],
    "endurance": ["endurance", "stamina", "conditioning", "cardio", "kardio"],
    "athletic": ["athletic", "explosive", "sport", "sukan"],
    "bodyweight": ["calisthenics", "bodyweight", "berat badan"],
}
EQUIPMENT_KEYWORDS = {
    "bodyweight": ["bodyweight", "no equipment", "home", "dorm", "rumah", "tanpa alatan", "tiada alatan"],
    "dumbbell": ["dumbbell", "dumbbells", "db"],
    "barbell": ["barbell", "bb"],
    "kettlebell": ["kettlebell", "kb"],
    "garage": ["garage gym", "home gym"],
    "full gym": ["full gym", "commercial gym", "gym", "gim", "machine"],
}

PROGRAM_TRIGGER_REGEX = re.compile(
    r"\b("
    r"program|plan|routine|split|schedule|recommend|suggest|give me a|find me|"
    r"pelan|rutin|jadual|cadangkan|programkan|senaman apa"
    r")\b",
    flags=re.IGNORECASE,
)
CONCEPT_ONLY_REGEX = re.compile(
    r"\b("
    r"what is|what are|why|difference between|myth|how many minutes|how often|"
    r"how long should i rest|apa itu|kenapa|beza|mitos|berapa minit|berapa kerap"
    r")\b",
    flags=re.IGNORECASE,
)
EXPLICIT_PLAN_NOUN_REGEX = re.compile(
    r"\b(program|plan|routine|schedule|split|pelan|rutin|jadual)\b",
    flags=re.IGNORECASE,
)
# A message of one to three words that are all this vague gets a clarifying question.
VAGUE_WORDS = {
    "workout", "what", "program", "routine", "exercise", "plan", "help", "me",
    "senaman", "jadual", "pelan", "tolong", "gym", "gim", "fitness",
}
# Question wording: the user wants an explanation, not a program.
QUESTION_FORM_REGEX = re.compile(
    r"\b(what|why|how|when|who|which|should|is it|is|are|can i|could i|does|do i|will|"
    r"apa|apakah|adakah|kenapa|mengapa|bagaimana|macam mana|berapa|bila|siapa|"
    r"perlukah|perlu ke|patut|patutkah|boleh|bolehkah)\b",
    flags=re.IGNORECASE,
)
# A message that opens this way asks for an explanation even if it later says
# "recommend" or "nak" ("How much cardio does WHO recommend?").
EXPLAIN_START_REGEX = re.compile(
    r"^\W*(what|why|how|when|who|apa|apakah|kenapa|mengapa|bagaimana|macam mana|berapa|bila)\b",
    flags=re.IGNORECASE,
)
DIET_REGEX = re.compile(r"\b(diet|meal|nutrition|makanan|pemakanan)\b", flags=re.IGNORECASE)
# Request wording: the user wants the bot to fetch a program.
REQUEST_REGEX = re.compile(
    r"\b(recommend|suggest|give me a|find|show me|looking for|i need|i want|"
    r"cadangkan|carikan|berikan|saya nak|nak|saya perlukan|saya mahu)\b",
    flags=re.IGNORECASE,
)
# The dataset has no impact or noise field, so these go to the FAQ layer.
UNSUPPORTED_FILTER_REGEX = re.compile(
    r"\b(no|without|not|tanpa|tak)\s+(jump\w*|melompat|lompat\w*)\b|\b(low.impact|impak rendah|quiet|senyap)\b",
    flags=re.IGNORECASE,
)
# User goal -> goal labels that exist in the dataset. There is no fat-loss label.
GOAL_LABELS = {
    "muscle": "muscle|bodybuilding",
    "strength": "powerlifting|powerbuilding",
    "athletic": "athletics",
    "endurance": "athletics",
    "bodyweight": "bodyweight fitness",
}


class HybridWorkoutChatbot:
    def __init__(
        self,
        kb_path: str | Path = "data/kb_faqs.csv",
        programs_path: str | Path = "data/programs_clean.csv",
        week1_path: str | Path = "data/program_week1.csv",
        mode: Literal["sbert", "tfidf"] = "sbert",
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        use_safety_gate: bool = True,
        use_program_layer: bool = True,
    ) -> None:
        self.mode = mode
        self.use_safety_gate = use_safety_gate
        self.use_program_layer = use_program_layer

        self.kb_df = pd.read_csv(kb_path).fillna("")
        self.prog_df = pd.read_csv(programs_path).fillna("")
        self.week1_df = pd.read_csv(week1_path).fillna("")

        self.prog_df["_level_l"] = self.prog_df["level"].astype(str).str.lower()
        self.prog_df["_goal_l"] = self.prog_df["goal"].astype(str).str.lower()
        self.prog_df["_equip_l"] = self.prog_df["equipment"].astype(str).str.lower()

        self.high, self.low = load_thresholds(mode)

        # Word n-grams catch exact terms; character n-grams catch Malay affixes
        # (senaman / bersenam) and spelling variants.
        # The FAQ layer matches both the question and the answer text of each entry.
        self.faq_index = []
        for col in ("question", "answer"):
            vec = FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ]
            )
            mat = vec.fit_transform([content_words(t) for t in self.kb_df[col]])
            self.faq_index.append((vec, mat))
        self.prog_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.prog_tfidf_mat = self.prog_tfidf.fit_transform(
            [expand_for_tfidf(t) for t in self.prog_df["search_text"].tolist()]
        )

        self.embed_model = None
        self.faq_emb = None
        self.prog_emb = None
        if self.mode == "sbert":
            from sentence_transformers import SentenceTransformer

            self.embed_model = SentenceTransformer(embed_model_name)
            self.faq_emb = self.embed_model.encode(
                [prepare_for_embedding(q) for q in self.kb_df["question"].tolist()],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            self.prog_emb = self.embed_model.encode(
                [prepare_for_embedding(t) for t in self.prog_df["search_text"].tolist()],
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=64,
            )

    def _in_language(self, row_idx: int, lang: str) -> int:
        """Return the row of the same topic written in the user's language, if any."""
        row = self.kb_df.iloc[row_idx]
        if row["language"] == lang:
            return row_idx
        same = self.kb_df.index[
            (self.kb_df["topic_id"] == row["topic_id"]) & (self.kb_df["language"] == lang)
        ]
        return int(same[0]) if len(same) else row_idx

    def extract_slots(self, query: str) -> dict[str, Any]:
        q_norm = normalize_basic(query)
        slots: dict[str, Any] = {
            "level": None,
            "goal": None,
            "equipment": None,
            "max_weeks": None,
            "max_time": None,
        }
        for key, words in LEVEL_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(w)}\b", q_norm) for w in words):
                slots["level"] = key
                break
        for key, words in GOAL_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(w)}\b", q_norm) for w in words):
                slots["goal"] = key
                break
        for key, words in EQUIPMENT_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(w)}\b", q_norm) for w in words):
                slots["equipment"] = key
                break

        wk_match = re.search(r"\b(\d{1,2})\s*(?:week|weeks|wk|wks|minggu)\b", q_norm)
        if wk_match:
            slots["max_weeks"] = int(wk_match.group(1))
        min_match = re.search(r"\b(\d{2,3})\s*(?:min|mins|minute|minutes|minit)\b", q_norm)
        if min_match:
            slots["max_time"] = int(min_match.group(1))
        return slots

    def _is_program_query(self, query: str, slots: dict[str, Any]) -> bool:
        """Route to the program layer only when the user asks for a program."""
        filled = sum(bool(slots[k]) for k in ("level", "goal", "equipment"))
        has_plan_noun = bool(EXPLICIT_PLAN_NOUN_REGEX.search(query))
        if UNSUPPORTED_FILTER_REGEX.search(query) or DIET_REGEX.search(query):
            return False
        if EXPLAIN_START_REGEX.search(query):
            return has_plan_noun and filled >= 2
        if REQUEST_REGEX.search(query) and (has_plan_noun or filled >= 1):
            return not (CONCEPT_ONLY_REGEX.search(query) and not has_plan_noun)
        if QUESTION_FORM_REGEX.search(query):
            return has_plan_noun and filled >= 2
        return (has_plan_noun and filled >= 1) or filled >= 2

    def _score_matrix(self, query: str, target: Literal["faq", "prog"]) -> np.ndarray:
        if self.mode == "tfidf":
            if target == "faq":
                q_text = [content_words(query)]
                sims = [cosine_similarity(v.transform(q_text), m).ravel() for v, m in self.faq_index]
                return np.mean(sims, axis=0)
            return cosine_similarity(
                self.prog_tfidf.transform([expand_for_tfidf(query)]), self.prog_tfidf_mat
            ).ravel()

        assert self.embed_model is not None
        q_emb = self.embed_model.encode(
            [prepare_for_embedding(query)],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        mat = self.faq_emb if target == "faq" else self.prog_emb
        assert mat is not None
        return np.dot(mat, q_emb)

    def get_week1_schedule(self, program_id: str) -> pd.DataFrame:
        sub = self.week1_df[self.week1_df["program_id"] == program_id].copy()
        if sub.empty:
            return pd.DataFrame()
        cols = ["day", "exercise_name", "sets", "reps_display", "intensity"]
        return sub[cols].rename(
            columns={
                "day": "Day",
                "exercise_name": "Exercise",
                "sets": "Sets",
                "reps_display": "Reps / Time",
                "intensity": "Intensity",
            }
        )

    def _recommend_programs(self, query: str, slots: dict[str, Any]) -> dict[str, Any]:
        def apply_filters(mask_keys: list[str]) -> pd.Series:
            mask = pd.Series(True, index=self.prog_df.index)
            if "level" in mask_keys and slots["level"]:
                mask &= self.prog_df["_level_l"].str.contains(slots["level"], na=False)
            if "goal" in mask_keys and slots["goal"]:
                label = GOAL_LABELS.get(slots["goal"])
                if label is None:  # e.g. fat loss: not a label in this dataset
                    mask &= False
                else:
                    mask &= self.prog_df["_goal_l"].str.contains(label, na=False)
            if "equipment" in mask_keys and slots["equipment"]:
                eq = slots["equipment"]
                if eq == "bodyweight":  # the dataset calls this "At Home"
                    mask &= self.prog_df["_equip_l"].str.contains("at home", na=False)
                else:
                    mask &= self.prog_df["_equip_l"].str.contains(eq, na=False)
            if "max_weeks" in mask_keys and slots["max_weeks"]:
                wks = pd.to_numeric(self.prog_df["program_length"], errors="coerce")
                mask &= wks <= slots["max_weeks"]
            if "max_time" in mask_keys and slots["max_time"]:
                mins = pd.to_numeric(self.prog_df["time_per_workout"], errors="coerce")
                mask &= mins <= slots["max_time"]
            return mask

        tiers = [
            ["level", "goal", "equipment", "max_weeks", "max_time"],
            ["level", "goal", "equipment"],
            ["level", "equipment"],
            ["equipment"],
            ["level", "goal"],
            ["level"],
            [],
        ]
        chosen_idx = self.prog_df.index.to_numpy()
        relaxed = False
        used_filters: list[str] = []
        for i, keys in enumerate(tiers):
            active = [k for k in keys if slots.get(k) is not None]
            if not active and i < len(tiers) - 1:
                continue
            mask = apply_filters(active)
            if mask.any():
                chosen_idx = self.prog_df.index[mask].to_numpy()
                used_filters = active
                relaxed = i > 0 and any(
                    slots.get(k) is not None for k in tiers[0] if k not in active
                )
                break

        scores = self._score_matrix(query, "prog")
        sub_scores = scores[chosen_idx]
        order = np.argsort(sub_scores)[::-1][:3]

        top_programs = []
        for pos in order:
            ridx = int(chosen_idx[int(pos)])
            row = self.prog_df.iloc[ridx]
            top_programs.append(
                {
                    "program_id": str(row["program_id"]),
                    "title": str(row["title"]),
                    "level": str(row["level"]),
                    "goal": str(row["goal"]),
                    "equipment": str(row["equipment"]),
                    "program_length": row["program_length"],
                    "time_per_workout": row["time_per_workout"],
                    "description": str(row["description"])[:280],
                    "score": round(float(scores[ridx]), 4),
                }
            )

        best = top_programs[0]
        filter_note = ", ".join(f"{k}={slots[k]}" for k in used_filters) or "semantic match"
        relax_txt = (
            " (No program matched every detail, so I relaxed: "
            + ", ".join(k for k in tiers[0] if slots.get(k) is not None and k not in used_filters)
            + ".)"
            if relaxed
            else ""
        )
        answer_lines = [
            f"Here are the **top {len(top_programs)} matching workout programs** "
            f"(matched on `{filter_note}`){relax_txt}:",
        ]
        for idx_p, p in enumerate(top_programs, start=1):
            wk = f"{int(p['program_length'])} wks" if str(p["program_length"]).replace(".", "").isdigit() else "N/A"
            tm = f"{int(p['time_per_workout'])} min" if str(p["time_per_workout"]).replace(".", "").isdigit() else "N/A"
            answer_lines.append(
                f"{idx_p}. **{p['title']}** — {p['level'] or 'N/A'} | {p['goal'] or 'N/A'} | "
                f"{p['equipment'] or 'N/A'} | {wk} · {tm}/session"
            )
        answer_lines.append("Open any program expander below to view its **Week 1 schedule**.")

        return {
            "layer": f"program_{self.mode}",
            "status": "answered",
            "intent": "workout_program_recommendation",
            "slots": slots,
            "filters_relaxed": relaxed,
            "top_programs": top_programs,
            "answer": "\n\n".join(answer_lines),
            "score": best["score"],
            "source_name": "Kaggle 600K+ Fitness Exercise & Workout Program Dataset (Adnane Louardi)",
            "source_ref": "https://www.kaggle.com/datasets/adnanelouardi/600k-fitness-exercise-and-workout-program-dataset/data",
            "candidates": [],
            "top_k_intents": ["workout_program_recommendation"],
        }

    def reply(self, query: str) -> dict[str, Any]:
        q_clean = query.strip()
        q_norm = normalize_basic(q_clean)
        if not q_norm:
            return {
                "layer": "input_check",
                "status": "clarify",
                "intent": "ambiguous",
                "answer": "Please ask about a workout program, exercise concept, or fitness question.",
                "score": 0.0,
                "source_name": "WorkoutMate MY",
                "source_ref": "",
                "candidates": [],
                "top_k_intents": [],
                "top_programs": [],
            }

        if self.use_safety_gate and SAFETY_REGEX.search(q_clean):
            return {
                "layer": "safety_gate",
                "status": "safety_redirect",
                "intent": "safety_injury_redirect",
                "answer": SAFETY_MESSAGE,
                "score": 1.0,
                "source_name": "WorkoutMate MY Safety Policy",
                "source_ref": "TP2633 Task 1 non-medical guideline",
                "candidates": [],
                "top_k_intents": ["safety_injury_redirect"],
                "top_programs": [],
            }

        words = q_norm.split()
        if len(words) <= 3 and all(w in VAGUE_WORDS for w in words):
            return {
                "layer": "clarify_gate",
                "status": "clarify",
                "intent": "ambiguous",
                "answer": (
                    "Could you tell me your **level**, **equipment**, or **question**? "
                    "For example:"
                ),
                "score": 0.0,
                "source_name": "WorkoutMate MY",
                "source_ref": "Clarification prompt",
                "candidates": [
                    "Recommend a beginner dumbbell workout program for muscle gain",
                    "Suggest a bodyweight home routine for fat loss",
                    "Berapa minit kardio yang disarankan seminggu?",
                ],
                "top_k_intents": ["ambiguous"],
                "top_programs": [],
            }

        slots = self.extract_slots(q_clean)
        if self.use_program_layer and self._is_program_query(q_clean, slots):
            return self._recommend_programs(q_clean, slots)

        scores = self._score_matrix(q_clean, "faq")
        ranked_idx = np.argsort(scores)[::-1]

        # Rank distinct topics; each topic has an English and a Malay version.
        lang = detect_language(q_clean)
        top_k_topics: list[str] = []
        top_k_intents: list[str] = []
        top_rows: list[int] = []
        for idx in ranked_idx:
            row = self.kb_df.iloc[int(idx)]
            if row["topic_id"] in top_k_topics:
                continue
            top_k_topics.append(str(row["topic_id"]))
            top_k_intents.append(str(row["intent"]))
            top_rows.append(self._in_language(int(idx), lang))
            if len(top_k_topics) == 3:
                break

        best_score = float(scores[int(ranked_idx[0])])
        best_row = self.kb_df.iloc[top_rows[0]]
        high, low = self.high, self.low

        if best_score >= high:
            return {
                "layer": f"faq_{self.mode}",
                "status": "answered",
                "intent": str(best_row["intent"]),
                "answer": str(best_row["answer"]),
                "score": round(best_score, 4),
                "source_name": str(best_row["source_name"]),
                "source_ref": str(best_row["source_ref"]),
                "candidates": [],
                "top_k_intents": top_k_intents,
                "top_k_topics": top_k_topics,
                "top_programs": [],
            }

        if best_score >= low:
            return {
                "layer": f"faq_{self.mode}",
                "status": "clarify",
                "intent": str(best_row["intent"]),
                "answer": "I'm not fully sure which topic you mean. Did you mean one of these?",
                "score": round(best_score, 4),
                "source_name": "WorkoutMate MY",
                "source_ref": "Medium-confidence clarification",
                "candidates": [str(self.kb_df.iloc[r]["question"]) for r in top_rows],
                "top_k_intents": top_k_intents,
                "top_k_topics": top_k_topics,
                "top_programs": [],
            }

        return {
            "layer": f"faq_{self.mode}",
            "status": "fallback",
            "intent": "out_of_scope",
            "answer": (
                "Sorry, that falls outside my workout & exercise scope. Try asking for "
                "a workout program (specify level, goal, and equipment), beginner training "
                "splits, cardio guidelines, warm-ups, recovery, or workout myths."
            ),
            "score": round(best_score, 4),
            "source_name": "WorkoutMate MY",
            "source_ref": "Out-of-scope fallback",
            "candidates": [],
            "top_k_intents": top_k_intents,
                "top_k_topics": top_k_topics,
            "top_programs": [],
        }
    
    def ask_gemini_fitness(self, query: str, api_key: str | None) -> str | None:
        if not api_key:
            return None
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "You are WorkoutMate MY, a helpful bilingual (English/Malay) fitness assistant. "
                "Reply in the same language the user used (EN or BM). "
                "Give clear, practical general fitness, workout, exercise form, or routine advice. "
                "Do NOT diagnose injuries, prescribe medication, or give extreme diet advice. "
                "If the question is completely unrelated to fitness, exercise, or workouts, "
                "politely say it is outside your fitness scope.\n\n"
                f"User question: {query}"
            )
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            return resp.text.strip() if resp.text else None
        except Exception as e:
            print(f"Gemini fallback unavailable: {e}")
            return None