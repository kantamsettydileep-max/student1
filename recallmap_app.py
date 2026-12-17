import streamlit as st
import pandas as pd
from datetime import date, timedelta

st.set_page_config(
    page_title="RecallMap | Study Coach",
    page_icon="🧠",
    layout="wide"
)

# ---------- STYLE ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

.stApp {
    background: #f5f7f2;
    color: #172524;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5eae3;
}
h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #172524 !important;
}
.hero {
    background: #176b58;
    color: white;
    padding: 30px;
    border-radius: 22px;
    margin-bottom: 20px;
}
.hero h1 {
    color: white !important;
}
.card {
    background: white;
    border: 1px solid #e5eae3;
    border-radius: 16px;
    padding: 18px;
    margin: 8px 0;
}
.tag {
    display: inline-block;
    background: #e5f3ed;
    color: #176b58;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
}
div.stButton > button {
    border-radius: 10px;
    font-weight: 700;
}
div.stButton > button[kind="primary"] {
    background: #176b58;
    color: white;
    border: 0;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5eae3;
    border-radius: 14px;
    padding: 14px;
}
</style>
""", unsafe_allow_html=True)


# ---------- SAMPLE QUESTIONS ----------
QUESTIONS = {
    "Linear equations": [
        {
            "question": "Solve for x: 3x + 5 = 20",
            "choices": ["x = 5", "x = 8", "x = 15", "x = 25"],
            "answer": "x = 5",
            "explanation": "Subtract 5 from both sides to get 3x = 15. Divide by 3, so x = 5."
        },
        {
            "question": "Solve for x: 2(x - 4) = 10",
            "choices": ["x = 1", "x = 9", "x = 12", "x = 18"],
            "answer": "x = 9",
            "explanation": "Divide by 2 to get x - 4 = 5. Add 4, so x = 9."
        }
    ],
    "Factoring": [
        {
            "question": "Factor x² + 5x + 6",
            "choices": [
                "(x + 2)(x + 3)",
                "(x + 1)(x + 6)",
                "(x - 2)(x - 3)",
                "(x + 5)(x + 1)"
            ],
            "answer": "(x + 2)(x + 3)",
            "explanation": "2 and 3 multiply to 6 and add to 5."
        },
        {
            "question": "Factor x² - 9",
            "choices": [
                "(x - 3)²",
                "(x - 9)(x + 1)",
                "(x - 3)(x + 3)",
                "Cannot be factored"
            ],
            "answer": "(x - 3)(x + 3)",
            "explanation": "This is a difference of squares: a² - b² = (a - b)(a + b)."
        }
    ],
    "Functions & graphs": [
        {
            "question": "For f(x) = 2x + 1, what is f(3)?",
            "choices": ["5", "6", "7", "8"],
            "answer": "7",
            "explanation": "Replace x with 3: 2 × 3 + 1 = 7."
        }
    ],
    "Fractions & ratios": [
        {
            "question": "What is 3/4 + 1/8?",
            "choices": ["4/12", "5/8", "7/8", "1"],
            "answer": "7/8",
            "explanation": "Convert 3/4 to 6/8. Then 6/8 + 1/8 = 7/8."
        }
    ],
    "Exponents": [
        {
            "question": "Simplify x³ × x²",
            "choices": ["x⁵", "x⁶", "2x⁵", "x"],
            "answer": "x⁵",
            "explanation": "When multiplying powers with the same base, add the exponents: 3 + 2 = 5."
        }
    ]
}


# ---------- SESSION DATA ----------
if "page" not in st.session_state:
    st.session_state.page = "Today"

if "mastery" not in st.session_state:
    st.session_state.mastery = {
        topic: 55 for topic in QUESTIONS
    }

if "last_practiced" not in st.session_state:
    st.session_state.last_practiced = {
        topic: date.today() - timedelta(days=i + 1)
        for i, topic in enumerate(QUESTIONS)
    }

if "history" not in st.session_state:
    st.session_state.history = []

if "practice_topic" not in st.session_state:
    st.session_state.practice_topic = None

if "question_index" not in st.session_state:
    st.session_state.question_index = 0

if "answer_checked" not in st.session_state:
    st.session_state.answer_checked = False

if "answer_correct" not in st.session_state:
    st.session_state.answer_correct = False


# ---------- HELPERS ----------
def recall_score(topic):
    """Estimate recall from mastery and days since last practice."""
    days_ago = (date.today() - st.session_state.last_practiced[topic]).days
    mastery = st.session_state.mastery[topic] / 100

    # Simple decay estimate for this first version.
    recall = mastery * (0.92 ** days_ago)
    return max(0, min(1, recall))


def start_practice(topic):
    st.session_state.practice_topic = topic
    st.session_state.question_index = 0
    st.session_state.answer_checked = False
    st.session_state.page = "Practice"


# ---------- LEFT NAVIGATION ----------
with st.sidebar:
    st.markdown("## 🧠 RecallMap")
    st.caption("YOUR PERSONAL STUDY COACH")
    st.divider()

    selected_page = st.radio(
        "Navigate",
        [
            "Today",
            "Practice",
            "Review plan",
            "My progress",
            "Topics & settings"
        ],
        index=[
            "Today",
            "Practice",
            "Review plan",
            "My progress",
            "Topics & settings"
        ].index(st.session_state.page),
        label_visibility="collapsed"
    )

    st.session_state.page = selected_page

    st.divider()
    average_mastery = sum(st.session_state.mastery.values()) / len(QUESTIONS)
    st.caption("OVERALL MASTERY")
    st.progress(average_mastery / 100)
    st.caption(f"{average_mastery:.0f}% across {len(QUESTIONS)} topics")


# ---------- TODAY PAGE ----------
if st.session_state.page == "Today":
    topics_by_recall = sorted(QUESTIONS, key=recall_score)
    next_topic = topics_by_recall[0]

    st.markdown("""
    <div class="hero">
        <span>YOUR STUDY SPACE</span>
        <h1>Small reviews. Stronger memory.</h1>
        <p>Pick up where you left off and build lasting recall, one topic at a time.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Topics", len(QUESTIONS))
    col2.metric("Questions answered", len(st.session_state.history))
    col3.metric("Average mastery", f"{average_mastery:.0f}%")

    st.markdown("### Suggested for you")

    days_ago = (
        date.today() - st.session_state.last_practiced[next_topic]
    ).days

    st.markdown(f"""
    <div class="card">
        <span class="tag">RECOMMENDED REVIEW</span>
        <h3>{next_topic}</h3>
        <p>Estimated recall: {recall_score(next_topic) * 100:.0f}%</p>
        <p>Last practiced {days_ago} day(s) ago.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Start this review →", type="primary"):
        start_practice(next_topic)
        st.rerun()

    st.markdown("### Your topics")

    for topic, mastery in st.session_state.mastery.items():
        st.markdown(f"""
        <div class="card">
            <strong>{topic}</strong>
            <span style="float:right">{mastery}% mastery</span>
        </div>
        """, unsafe_allow_html=True)


# ---------- PRACTICE PAGE ----------
elif st.session_state.page == "Practice":
    st.title("Practice")

    if st.session_state.practice_topic is None:
        chosen_topic = st.selectbox("Choose a topic", list(QUESTIONS))

        if st.button("Begin practice", type="primary"):
            start_practice(chosen_topic)
            st.rerun()

    else:
        topic = st.session_state.practice_topic
        topic_questions = QUESTIONS[topic]
        index = st.session_state.question_index

        if index >= len(topic_questions):
            st.success(f"You finished the {topic} practice session!")

            if st.button("Choose another topic"):
                st.session_state.practice_topic = None
                st.session_state.page = "Practice"
                st.rerun()

        else:
            current_question = topic_questions[index]

            st.caption(f"{topic.upper()} · QUESTION {index + 1} OF {len(topic_questions)}")
            st.progress((index + 1) / len(topic_questions))

            st.markdown(f"""
            <div class="card">
                <span class="tag">THINK IT THROUGH</span>
                <h2>{current_question["question"]}</h2>
            </div>
            """, unsafe_allow_html=True)

            selected_answer = st.radio(
                "Choose your answer",
                current_question["choices"],
                key=f"answer_{topic}_{index}",
                disabled=st.session_state.answer_checked
            )

            confidence = st.select_slider(
                "How sure are you?",
                options=["Guessing", "Somewhat sure", "Very sure"],
                key=f"confidence_{topic}_{index}",
                disabled=st.session_state.answer_checked
            )

            if not st.session_state.answer_checked:
                if st.button("Check answer", type="primary"):
                    correct = selected_answer == current_question["answer"]
                    st.session_state.answer_correct = correct

                    st.session_state.history.append({
                        "date": date.today().isoformat(),
                        "topic": topic,
                        "correct": correct,
                        "confidence": confidence
                    })

                    if correct:
                        st.session_state.mastery[topic] = min(
                            100, st.session_state.mastery[topic] + 7
                        )
                    else:
                        st.session_state.mastery[topic] = max(
                            0, st.session_state.mastery[topic] - 4
                        )

                    st.session_state.last_practiced[topic] = date.today()
                    st.session_state.answer_checked = True
                    st.rerun()

            if st.session_state.answer_checked:
                if st.session_state.answer_correct:
                    st.success("Correct! " + current_question["explanation"])
                else:
                    st.warning(
                        f"Not quite. The answer is **{current_question['answer']}**. "
                        + current_question["explanation"]
                    )

                if st.button("Next question →", type="primary"):
                    st.session_state.question_index += 1
                    st.session_state.answer_checked = False
                    st.rerun()

            if st.button("End practice"):
                st.session_state.practice_topic = None
                st.session_state.answer_checked = False
                st.rerun()


# ---------- REVIEW PLAN PAGE ----------
elif st.session_state.page == "Review plan":
    st.title("Your review plan")
    st.write("Start with topics where your estimated recall may be fading.")

    ranked_topics = sorted(QUESTIONS, key=recall_score)

    for topic in ranked_topics:
        score = recall_score(topic)
        days_ago = (date.today() - st.session_state.last_practiced[topic]).days

        st.markdown(f"""
        <div class="card">
            <span class="tag">{'REVIEW TODAY' if score < 0.5 else 'COMING UP'}</span>
            <h3>{topic}</h3>
            <p>Estimated recall: {score * 100:.0f}% · Last practiced {days_ago} day(s) ago</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(f"Practice {topic}", key=f"review_{topic}"):
            start_practice(topic)
            st.rerun()

    with st.expander("How are reviews recommended?"):
        st.write(
            "Recall is estimated from your current topic mastery and how many days "
            "have passed since practice. It is a learning aid, not a formal assessment."
        )


# ---------- PROGRESS PAGE ----------
elif st.session_state.page == "My progress":
    st.title("My progress")

    total_questions = len(st.session_state.history)

    if total_questions:
        correct_count = sum(item["correct"] for item in st.session_state.history)
        accuracy = correct_count / total_questions * 100
    else:
        accuracy = 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Questions answered", total_questions)
    col2.metric("Accuracy", f"{accuracy:.0f}%" if total_questions else "—")
    col3.metric(
        "Topics practiced",
        len(set(item["topic"] for item in st.session_state.history))
    )

    st.markdown("### Mastery by topic")
    mastery_df = pd.DataFrame({
        "Topic": list(st.session_state.mastery.keys()),
        "Mastery": list(st.session_state.mastery.values())
    }).set_index("Topic")

    st.bar_chart(mastery_df)

    st.markdown("### Recent answers")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(history_df, use_container_width=True, hide_index=True)
    else:
        st.info("Answer a practice question to start seeing your progress.")


# ---------- TOPICS PAGE ----------
elif st.session_state.page == "Topics & settings":
    st.title("Topics & settings")
    st.write("Choose any topic to practice.")

    for topic, questions in QUESTIONS.items():
        with st.expander(f"{topic} · {len(questions)} sample question(s)"):
            st.progress(st.session_state.mastery[topic] / 100)
            st.caption(f"Estimated mastery: {st.session_state.mastery[topic]}%")

            if st.button(f"Practice {topic}", key=f"topic_{topic}"):
                start_practice(topic)
                st.rerun()

    st.divider()
    st.caption(
        "This prototype uses sample algebra questions. Your practice data is saved "
        "for the current Streamlit session."
    )

    if st.button("Reset demo progress"):
        for key in [
            "history", "mastery", "last_practiced", "practice_topic",
            "question_index", "answer_checked", "answer_correct"
        ]:
            st.session_state.pop(key, None)

        st.rerun()