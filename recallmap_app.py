from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="RecallMap | Tech Study Coach",
    page_icon="🧠",
    layout="wide"
)

# ---------------- PROFESSIONAL HIGH-CONTRAST STYLE ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --page: #F4F7FB;
    --white: #FFFFFF;
    --ink: #172B4D;
    --muted: #526277;
    --teal: #087E8B;
    --teal-dark: #066672;
    --line: #D5DEE8;
}

.stApp {
    background: var(--page);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(244, 247, 251, 0.96);
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] * {
    color: var(--ink);
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
}

p, label {
    color: var(--ink);
}

.hero {
    background: linear-gradient(120deg, #14243A 0%, #087E8B 100%);
    color: #FFFFFF;
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 22px;
    box-shadow: 0 8px 24px rgba(20, 36, 58, 0.12);
}

.hero h1, .hero p, .hero span {
    color: #FFFFFF !important;
}

.card {
    background: #FFFFFF;
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 20px;
    margin: 10px 0;
    box-shadow: 0 3px 12px rgba(20, 36, 58, 0.05);
}

.card h2, .card h3, .card p, .card strong {
    color: var(--ink) !important;
}

.tag {
    display: inline-block;
    background: #E6F3F4;
    color: #075E68 !important;
    padding: 5px 11px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

/* Standard buttons */
div.stButton > button {
    background: #FFFFFF;
    color: var(--ink) !important;
    border: 1px solid #AAB8C7;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1rem;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    background: #EAF0F5;
    color: var(--ink) !important;
    border-color: #71849A;
}

/* Main action buttons */
div.stButton > button[kind="primary"] {
    background: var(--teal);
    color: #FFFFFF !important;
    border: 1px solid var(--teal);
}

div.stButton > button[kind="primary"]:hover {
    background: var(--teal-dark);
    color: #FFFFFF !important;
    border-color: var(--teal-dark);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 3px 12px rgba(20, 36, 58, 0.05);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    color: #075E68 !important;
    font-weight: 700;
}

/* Answer feedback: readable dark text */
[data-testid="stAlert"] {
    background: #FFFFFF;
    border-radius: 12px;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: var(--ink) !important;
}

/* Dropdowns, inputs, and text areas */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #FFFFFF;
    color: var(--ink);
    border-color: #AAB8C7;
    border-radius: 9px;
}

[data-baseweb="popover"] * {
    color: var(--ink);
}

/* Expandable sections */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 12px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: var(--ink) !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF;
}

div[data-testid="stProgress"] > div > div {
    background: var(--teal);
}

hr {
    border-color: var(--line);
}
</style>
""", unsafe_allow_html=True)


# Keep the CSV beside recallmap_app.py in your GitHub repository.
DATA_PATH = Path(__file__).parent / "study_coach_training_data.csv"


# ---------------- TRAIN THE ML MODEL ----------------
@st.cache_resource
def train_model(csv_path):
    data = pd.read_csv(csv_path)

    feature_columns = [
        "topic",
        "days_since_review",
        "previous_accuracy",
        "prior_attempts",
        "confidence",
        "response_seconds",
    ]

    target_column = "recalled_correctly"
    required_columns = feature_columns + [target_column]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    data = data.dropna(subset=required_columns).copy()
    data[target_column] = data[target_column].astype(int)

    X = data[feature_columns]
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["topic", "confidence"]
            ),
            (
                "numeric",
                StandardScaler(),
                [
                    "days_since_review",
                    "previous_accuracy",
                    "prior_attempts",
                    "response_seconds"
                ]
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, predictions)

    return model, data, test_accuracy


if not DATA_PATH.exists():
    st.error(
        "Dataset not found. Add "
        "`study_coach_training_data.csv` beside `recallmap_app.py`."
    )
    st.stop()

try:
    model, training_data, test_accuracy = train_model(str(DATA_PATH))
except Exception as error:
    st.error(f"Could not load or train the model: {error}")
    st.stop()


# ---------------- SAMPLE COMPUTER TOPIC QUESTIONS ----------------
QUESTIONS = {
    "Python": [
        {
            "question": "What does len([10, 20, 30]) return?",
            "choices": ["2", "3", "30", "None"],
            "answer": "3",
            "explanation": "len() returns the number of items in the list."
        },
        {
            "question": "Which keyword defines a function in Python?",
            "choices": ["func", "define", "def", "function"],
            "answer": "def",
            "explanation": "Python function definitions start with def."
        },
        {
            "question": "What is the result of 7 // 2?",
            "choices": ["3", "3.5", "4", "1"],
            "answer": "3",
            "explanation": "// is floor division, so the fractional part is discarded."
        },
    ],

    "Machine Learning": [
        {
            "question": "What is the purpose of a test set?",
            "choices": [
                "Train the model",
                "Estimate performance on unseen data",
                "Clean the data",
                "Choose column names"
            ],
            "answer": "Estimate performance on unseen data",
            "explanation": "A held-out test set checks how well a trained model generalizes."
        },
        {
            "question": "Which task predicts a category such as spam or not spam?",
            "choices": ["Regression", "Classification", "Clustering", "Scaling"],
            "answer": "Classification",
            "explanation": "Classification predicts a discrete class label."
        },
        {
            "question": "What does overfitting mean?",
            "choices": [
                "The model is too simple",
                "The model memorizes training patterns and generalizes poorly",
                "The dataset has no labels",
                "The model has no features"
            ],
            "answer": "The model memorizes training patterns and generalizes poorly",
            "explanation": "An overfit model performs well on training data but poorly on new data."
        },
    ],

    "Deep Learning": [
        {
            "question": "What is a common building block of a neural network?",
            "choices": ["Neuron", "Database row", "Router", "Spreadsheet"],
            "answer": "Neuron",
            "explanation": "Neural networks combine connected units often called neurons."
        },
        {
            "question": "What does an activation function add to a neural network?",
            "choices": [
                "Non-linearity",
                "More training labels",
                "A database",
                "A test set"
            ],
            "answer": "Non-linearity",
            "explanation": "Activation functions let networks learn non-linear relationships."
        },
        {
            "question": "Which method is commonly used to update neural network weights?",
            "choices": [
                "Backpropagation with gradient descent",
                "Sorting",
                "Web scraping",
                "One-hot decoding"
            ],
            "answer": "Backpropagation with gradient descent",
            "explanation": "Backpropagation computes gradients, which an optimizer uses to update weights."
        },
    ],

    "NLP": [
        {
            "question": "What is tokenization in NLP?",
            "choices": [
                "Splitting text into units",
                "Encrypting a model",
                "Removing all labels",
                "Sorting documents by date"
            ],
            "answer": "Splitting text into units",
            "explanation": "Tokenization breaks text into words, subwords, or other units."
        },
        {
            "question": "What does sentiment analysis identify?",
            "choices": [
                "Opinion or emotional tone in text",
                "Image dimensions",
                "Database keys",
                "Audio volume"
            ],
            "answer": "Opinion or emotional tone in text",
            "explanation": "Sentiment analysis classifies text as positive, negative, neutral, or similar."
        },
        {
            "question": "What is an embedding?",
            "choices": [
                "A numeric vector representing content",
                "A text file extension",
                "A database password",
                "A chart title"
            ],
            "answer": "A numeric vector representing content",
            "explanation": "Embeddings represent text or other items as vectors for machine learning."
        },
    ],

    "RAG": [
        {
            "question": "What does RAG stand for?",
            "choices": [
                "Retrieval-Augmented Generation",
                "Random Answer Generator",
                "Ranked Agent Graph",
                "Retrieved AI Gateway"
            ],
            "answer": "Retrieval-Augmented Generation",
            "explanation": "RAG retrieves relevant information and provides it to a generative model."
        },
        {
            "question": "What is the retriever's role in a RAG system?",
            "choices": [
                "Find relevant source passages",
                "Write the final answer by itself",
                "Train the language model",
                "Format the user interface"
            ],
            "answer": "Find relevant source passages",
            "explanation": "The retriever searches a knowledge collection for relevant context."
        },
        {
            "question": "Why include retrieved context in the prompt?",
            "choices": [
                "Ground the response in relevant information",
                "Increase image resolution",
                "Remove the need for a question",
                "Change Python syntax"
            ],
            "answer": "Ground the response in relevant information",
            "explanation": "Relevant context can help the model answer using supplied sources."
        },
    ],
}


# ---------------- SESSION STATE ----------------
defaults = {
    "page": "Today",
    "history": [],
    "practice_topic": None,
    "question_index": 0,
    "answer_checked": False,
    "answer_correct": False,
    "mastery": {topic: 55 for topic in QUESTIONS},
    "last_practiced": {
        topic: date.today() - timedelta(days=index + 1)
        for index, topic in enumerate(QUESTIONS)
    },
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- MODEL PREDICTION ----------------
def predict_recall(topic):
    days_since_review = (
        date.today() - st.session_state.last_practiced[topic]
    ).days

    topic_history = [
        row for row in st.session_state.history
        if row["topic"] == topic
    ]

    if topic_history:
        previous_accuracy = (
            sum(row["correct"] for row in topic_history)
            / len(topic_history)
        )
    else:
        previous_accuracy = st.session_state.mastery[topic] / 100

    features = pd.DataFrame([{
        "topic": topic,
        "days_since_review": days_since_review,
        "previous_accuracy": previous_accuracy,
        "prior_attempts": max(1, len(topic_history)),
        "confidence": "medium",
        "response_seconds": 20.0,
    }])

    return float(model.predict_proba(features)[0][1])


def start_practice(topic):
    st.session_state.practice_topic = topic
    st.session_state.question_index = 0
    st.session_state.answer_checked = False
    st.session_state.page = "Practice"


# ---------------- LEFT NAVIGATION ----------------
pages = [
    "Today",
    "Practice",
    "Review plan",
    "My progress",
    "Topics & settings",
]

with st.sidebar:
    st.markdown("## 🧠 RecallMap")
    st.caption("YOUR PERSONAL TECH STUDY COACH")

    selected_page = st.radio(
        "Navigate",
        pages,
        index=pages.index(st.session_state.page),
        label_visibility="collapsed"
    )
    st.session_state.page = selected_page

    st.divider()
    st.caption("MODEL STATUS")
    st.success("Logistic Regression trained")

    st.metric("Held-out test accuracy", f"{test_accuracy:.1%}")
    st.caption(f"Training examples: {len(training_data):,}")

    average_mastery = (
        sum(st.session_state.mastery.values()) / len(QUESTIONS)
    )
    st.divider()
    st.caption("YOUR TOPIC MASTERY")
    st.progress(average_mastery / 100)
    st.caption(f"{average_mastery:.0f}% average")


# ---------------- TODAY PAGE ----------------
if st.session_state.page == "Today":
    next_topic = min(QUESTIONS, key=predict_recall)

    st.markdown("""
    <div class="hero">
        <span>YOUR TECH STUDY SPACE</span>
        <h1>Learn a little. Build real skills.</h1>
        <p>Practice Python, machine learning, deep learning, NLP, and RAG.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Topics", len(QUESTIONS))
    col2.metric("Questions answered", len(st.session_state.history))
    col3.metric("Model test accuracy", f"{test_accuracy:.1%}")

    st.markdown("### Suggested next topic")

    days_ago = (
        date.today() - st.session_state.last_practiced[next_topic]
    ).days

    st.markdown(f"""
    <div class="card">
        <span class="tag">ML RECOMMENDATION</span>
        <h3>{next_topic}</h3>
        <p>Estimated chance of a correct answer: {predict_recall(next_topic):.0%}</p>
        <p>Last practiced {days_ago} day(s) ago.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Start this review →", type="primary"):
        start_practice(next_topic)
        st.rerun()

    st.markdown("### All learning topics")
    for topic, mastery in st.session_state.mastery.items():
        st.markdown(f"""
        <div class="card">
            <strong>{topic}</strong>
            <span style="float:right">{mastery}% mastery</span>
        </div>
        """, unsafe_allow_html=True)


# ---------------- PRACTICE PAGE ----------------
elif st.session_state.page == "Practice":
    st.title("Practice")

    if st.session_state.practice_topic is None:
        chosen_topic = st.selectbox(
            "Choose a computer science topic",
            list(QUESTIONS)
        )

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
                st.rerun()

        else:
            current_question = topic_questions[index]

            st.caption(
                f"{topic.upper()} · QUESTION "
                f"{index + 1} OF {len(topic_questions)}"
            )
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
                options=["low", "medium", "high"],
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
                        "correct": int(correct),
                        "confidence": confidence
                    })

                    if correct:
                        st.session_state.mastery[topic] = min(
                            100,
                            st.session_state.mastery[topic] + 7
                        )
                    else:
                        st.session_state.mastery[topic] = max(
                            0,
                            st.session_state.mastery[topic] - 4
                        )

                    st.session_state.last_practiced[topic] = date.today()
                    st.session_state.answer_checked = True
                    st.rerun()

            if st.session_state.answer_checked:
                if st.session_state.answer_correct:
                    st.success(
                        "Correct! " + current_question["explanation"]
                    )
                else:
                    st.warning(
                        f'Not quite. The answer is '
                        f'**{current_question["answer"]}**. '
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


# ---------------- REVIEW PLAN PAGE ----------------
elif st.session_state.page == "Review plan":
    st.title("Your review plan")
    st.write(
        "The trained model ranks topics by estimated chance "
        "of answering correctly."
    )

    for topic in sorted(QUESTIONS, key=predict_recall):
        probability = predict_recall(topic)
        days_ago = (
            date.today() - st.session_state.last_practiced[topic]
        ).days
        label = "REVIEW SOON" if probability < 0.55 else "COMING UP"

        st.markdown(f"""
        <div class="card">
            <span class="tag">{label}</span>
            <h3>{topic}</h3>
            <p>
                Estimated recall: {probability:.0%}
                · Last practiced {days_ago} day(s) ago
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(f"Practice {topic}", key=f"review_{topic}"):
            start_practice(topic)
            st.rerun()

    with st.expander("How does the model work?"):
        st.write(
            "Logistic regression is trained from the CSV labels. "
            "It uses topic, time since review, previous accuracy, "
            "attempt count, confidence, and response time to estimate recall."
        )


# ---------------- PROGRESS PAGE ----------------
elif st.session_state.page == "My progress":
    st.title("My progress")

    total_questions = len(st.session_state.history)

    if total_questions:
        correct_count = sum(
            row["correct"] for row in st.session_state.history
        )
        accuracy = correct_count / total_questions * 100
    else:
        accuracy = 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Questions answered", total_questions)
    col2.metric(
        "Practice accuracy",
        f"{accuracy:.0f}%" if total_questions else "—"
    )
    col3.metric("Training dataset rows", f"{len(training_data):,}")

    st.markdown("### Mastery by topic")

    mastery_df = pd.DataFrame({
        "Topic": list(st.session_state.mastery.keys()),
        "Mastery": list(st.session_state.mastery.values())
    }).set_index("Topic")

    st.bar_chart(mastery_df)

    st.markdown("### Recent answers")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Answer a practice question to see your progress here.")


# ---------------- TOPICS AND SETTINGS PAGE ----------------
elif st.session_state.page == "Topics & settings":
    st.title("Topics & settings")

    for topic, questions in QUESTIONS.items():
        with st.expander(
            f"{topic} · {len(questions)} sample questions"
        ):
            st.progress(st.session_state.mastery[topic] / 100)
            st.caption(
                f"App mastery estimate: "
                f"{st.session_state.mastery[topic]}%"
            )
            st.caption(
                f"ML recall estimate: {predict_recall(topic):.0%}"
            )

            if st.button(f"Practice {topic}", key=f"topic_{topic}"):
                start_practice(topic)
                st.rerun()

    st.divider()
    st.caption(
        "This prototype uses sample concept questions and synthetic "
        "practice-history training data."
    )

    if st.button("Reset demo progress"):
        keys_to_reset = [
            "history",
            "mastery",
            "last_practiced",
            "practice_topic",
            "question_index",
            "answer_checked",
            "answer_correct"
        ]

        for key in keys_to_reset:
            st.session_state.pop(key, None)

        st.rerun()
