"""WorkoutMate MY — TP2633 Streamlit Hybrid Workout Chatbot."""

from __future__ import annotations

import streamlit as st

from src.retriever import HybridWorkoutChatbot

st.set_page_config(
    page_title="WorkoutMate MY — Workout Program & Fitness Chatbot",
    page_icon="🏋️",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading workout programs & NLP model...")
def load_bot(mode: str) -> HybridWorkoutChatbot:
    return HybridWorkoutChatbot(mode=mode)  # type: ignore[arg-type]


def get_api_key() -> str | None:
    """The app also runs without a secrets file; Gemini is then switched off."""
    try:
        return st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        return None


st.title("WorkoutMate MY")
st.caption(
    "Bilingual workout program finder & exercise FAQ chatbot (EN / BM) — "
    "powered by Kaggle 600K+ Fitness Exercise & Workout Program Dataset"
)

with st.sidebar:
    st.header("Settings")
    model_choice = st.radio(
        "Retrieval Engine",
        options=["sbert", "tfidf"],
        format_func=lambda x: (
            "Sentence-BERT (Multilingual Primary)" if x == "sbert" else "TF-IDF (Lexical Baseline)"
        ),
    )

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.pending_query = None
        st.rerun()

    st.divider()
    with st.expander("WHO Weekly Activity Self-Check (not logged)"):
        st.caption("Adults 18–64 target: 150–300 min moderate cardio + ≥2 strength days/week.")
        cardio_min = st.slider("Moderate cardio minutes/week", 0, 400, 90, step=10)
        strength_days = st.slider("Strength training days/week", 0, 7, 2)
        if cardio_min >= 150 and strength_days >= 2:
            st.success("Meets WHO weekly general activity targets.")
        else:
            st.info(f"Cardio gap: {max(0, 150 - cardio_min)} min | Strength gap: {max(0, 2 - strength_days)} day(s)")

    st.divider()
    st.warning(
        "**Disclaimer:** General workout literacy only — not medical advice, injury "
        "diagnosis, or rehab prescriptions. Do not enter personal health records or IDs."
    )

bot = load_bot(model_choice)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

if not st.session_state.messages:
    st.info(
        "Ask for a **workout program** (include level, goal, and equipment) or any "
        "**general workout question** in English or Malay."
    )
    cols = st.columns(3)
    starters = [
        "Recommend a beginner dumbbell workout program for muscle gain",
        "Suggest a bodyweight home routine for fat loss",
        "Berapa minit kardio yang disarankan seminggu?",
    ]
    for col, txt in zip(cols, starters):
        if col.button(txt):
            st.session_state.pending_query = txt
            st.rerun()

for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            meta = msg.get("meta", {})
            top_programs = meta.get("top_programs", [])
            if top_programs:
                for p in top_programs:
                    with st.expander(f"Week 1 Schedule — {p['title']} (score: {p['score']})"):
                        if p.get("description"):
                            st.caption(p["description"])
                        sched = bot.get_week1_schedule(p["program_id"])
                        if not sched.empty:
                            st.dataframe(sched, hide_index=True)
                        else:
                            st.write("No Week 1 rows linked for this program.")

            caption_parts = [
                f"Engine: `{meta.get('layer', '')}`",
                f"Intent: `{meta.get('intent', '')}`",
                f"Score: `{meta.get('score', 0)}`",
            ]
            if meta.get("source_name"):
                caption_parts.append(f"Source: {meta['source_name']}")
            st.caption(" · ".join(caption_parts))

            candidates = meta.get("candidates", [])
            if candidates and msg_idx == len(st.session_state.messages) - 1:
                st.write("**Quick options:**")
                for c_idx, cand in enumerate(candidates):
                    if st.button(cand, key=f"clarify_{msg_idx}_{c_idx}"):
                        st.session_state.pending_query = cand
                        st.rerun()

user_input = st.chat_input("Ask for a workout plan or fitness question (EN / BM)...")
active_query = st.session_state.pending_query or user_input
if active_query:
    st.session_state.pending_query = None
    st.session_state.messages.append({"role": "user", "content": active_query})
    result = bot.reply(active_query)
    # Gemini answers only what the local layers could not. Curated answers are never replaced.
    if result["status"] == "fallback":
        api_key = get_api_key()
        llm_answer = bot.ask_gemini_fitness(active_query, api_key) if api_key else None
        if llm_answer:
            result["answer"] = llm_answer
            result["layer"] = "gemini_fallback"
            result["source_name"] = "Gemini API (AI-generated, not from the curated FAQ)"
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "meta": result}
    )
    st.rerun()
