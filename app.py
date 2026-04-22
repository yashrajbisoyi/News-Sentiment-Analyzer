from pathlib import Path
import re
import warnings

import joblib
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = BASE_DIR / "label_encoder.pkl"
DATA_PATH = BASE_DIR / "all-data.csv"

st.set_page_config(
    page_title="News Sentiment Analyzer",
    page_icon=":bar_chart:",
    layout="wide",
)


def clean_text(text: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9\s]", " ", str(text).lower())
    tokens = [word for word in normalized.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def train_model_from_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset file 'all-data.csv' is missing, so the model cannot be rebuilt."
        )

    dataset = pd.read_csv(DATA_PATH, encoding="latin1", header=None)
    dataset.columns = ["sentiment", "news_text"]
    dataset["cleaned_text"] = dataset["news_text"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2))
    features = vectorizer.fit_transform(dataset["cleaned_text"])

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(dataset["sentiment"])

    X_train, _, y_train, _ = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = SVC(kernel="linear", probability=True)
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder, True


@st.cache_resource(show_spinner=False)
def load_resources():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            label_encoder = joblib.load(LABEL_ENCODER_PATH)
        return model, vectorizer, label_encoder, False, None
    except FileNotFoundError as exc:
        model, vectorizer, label_encoder, rebuilt = train_model_from_dataset()
        return model, vectorizer, label_encoder, rebuilt, str(exc)
    except Exception as exc:
        model, vectorizer, label_encoder, rebuilt = train_model_from_dataset()
        return model, vectorizer, label_encoder, rebuilt, str(exc)


def predict_sentiment(text: str, model, vectorizer, label_encoder) -> str:
    cleaned_text = clean_text(text)
    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_tfidf)
    return label_encoder.inverse_transform(prediction)[0]


model, vectorizer, label_encoder, rebuilt_model, load_warning = load_resources()

st.markdown(
    """
    <style>
    :root {
        --brand-blue: #1a73e8;
        --brand-blue-dark: #1557b0;
        --panel-bg: #f7fbff;
        --panel-border: #d7e6fb;
        --text-muted: #4a5568;
    }
    .title {
        font-size: 2.5rem;
        color: var(--brand-blue);
        text-align: center;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin-bottom: 0.25rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: var(--text-muted);
        text-align: center;
        margin-bottom: 1.75rem;
    }
    .stButton > button {
        background-color: var(--brand-blue);
        color: white;
        border-radius: 12px;
        border: 0;
        font-size: 1rem;
        padding: 0.65rem 1.1rem;
    }
    .stButton > button:hover {
        background-color: var(--brand-blue-dark);
    }
    .stTextArea textarea {
        border: 2px solid var(--panel-border);
        border-radius: 12px;
        font-size: 1rem;
        padding: 0.75rem;
        background-color: #ffffff;
        color: #111827;
    }
    .example-card {
        background: linear-gradient(180deg, #ffffff 0%, var(--panel-bg) 100%);
        border: 1px solid var(--panel-border);
        border-radius: 16px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if rebuilt_model:
    st.info(
        "The saved model files were missing or incompatible with your current "
        "environment, so the app rebuilt them from the dataset automatically."
    )
elif load_warning:
    st.warning(f"Model files loaded with recovery path: {load_warning}")

st.sidebar.title("About")
st.sidebar.markdown(
    """
    This app analyzes the sentiment of financial news headlines and short articles.

    - Accuracy: about 75% on the original project split
    - Classes: Positive, Negative, Neutral
    - Positive: optimistic or favorable news
    - Negative: concerning or unfavorable news
    - Neutral: factual or balanced news

    Built by:
    - Rishi Prasad Karan
    - Deepanshu Kumar Behera
    - Yashraj Bisoyi
    - Sarthak Dhal
    - Aryan Pattanayak
    - Sidharth Kiran Behera
    """
)
st.sidebar.markdown("### Features")
st.sidebar.markdown(
    """
    - Real-time sentiment analysis
    - Automatic model recovery from the dataset
    - Interactive sample predictions
    """
)

st.markdown('<h1 class="title">News Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Check whether a news snippet feels positive, negative, or neutral.</p>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Enter Your News Text")
    user_input = st.text_area(
        "News input",
        label_visibility="collapsed",
        placeholder="Type your news headline or article here...",
        height=220,
    )

    if st.button("Analyze Sentiment", use_container_width=True):
        if user_input.strip():
            sentiment = predict_sentiment(user_input, model, vectorizer, label_encoder)
            st.markdown("### Predicted Sentiment")
            if sentiment.lower() == "positive":
                st.success(f"{sentiment.capitalize()} - Great news!")
            elif sentiment.lower() == "negative":
                st.error(f"{sentiment.capitalize()} - This looks unfavorable.")
            else:
                st.info(f"{sentiment.capitalize()} - Balanced or factual tone.")
        else:
            st.warning("Please enter some text to analyze.")

with col2:
    st.markdown("### Try Examples")
    st.markdown('<div class="example-card">', unsafe_allow_html=True)
    examples = [
        "The company reported a significant increase in revenue this quarter.",
        "Economic downturns have negatively impacted the stock market.",
        "Sales in Finland decreased by 2.0%, and international sales decreased by 9.3% in euros.",
    ]
    for index, example in enumerate(examples):
        if st.button(f"Use Example {index + 1}", key=f"example-{index}", use_container_width=True):
            sentiment = predict_sentiment(example, model, vectorizer, label_encoder)
            st.write(example)
            st.write(f"Sentiment: {sentiment.capitalize()}")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#555; font-size:14px;">Powered by Streamlit | '
    "Model Accuracy: about 75% | (c) 2026 Team Project</p>",
    unsafe_allow_html=True,
)
