# ===================== IMPORTS =====================
import streamlit as st
import pandas as pd
import numpy as np
import re

import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Stress vs Burnout Predictor",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Stress vs Burnout Detection")
st.caption("NLP + Machine Learning using TF-IDF & Logistic Regression")

# ===================== NLTK SETUP =====================
try:
    stopwords_set = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stopwords_set = set(stopwords.words("english"))

# ===================== TEXT CLEANING =====================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in stopwords_set and len(w) > 2]
    return " ".join(words)

# ===================== TARGET MAPPING =====================
def map_to_burnout_class(x):
    x = str(x).strip().lower()
    if x in {"work stress", "financial", "relationship"}:
        return "Stress"
    elif x in {"loneliness", "dv"}:
        return "Burnout"
    return "Stress"

# ===================== MODEL TRAINING =====================
@st.cache_resource
def train_model(csv_path):
    df = pd.read_csv("data\LD TS 1.csv")

    df["final_text"] = (
        df["title"].fillna("").astype(str) +
        " " +
        df["selftext"].fillna("").astype(str)
    )

    df["target"] = df["CAT 1"].apply(map_to_burnout_class)
    df["clean_text"] = df["final_text"].apply(clean_text)

    X = df["clean_text"]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="saga",
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    acc = accuracy_score(y_test, model.predict(X_test_tfidf))

    return tfidf, model, acc

# ===================== SIDEBAR =====================
st.sidebar.header("⚙️ Model Settings")

csv_path = st.sidebar.text_input(
    "Path to CSV file",
    value="data\LD TS 1.csv"
)

train_button = st.sidebar.button("🚀 Train / Load Model")

# ===================== TRAIN MODEL =====================
if train_button:
    with st.spinner("Training model..."):
        tfidf, model, accuracy = train_model(csv_path)

    st.sidebar.success(f"✅ Model ready (Accuracy: {accuracy:.2%})")
    st.session_state["tfidf"] = tfidf
    st.session_state["model"] = model

# ===================== PREDICTION UI =====================
st.divider()
st.subheader("✍️ Enter Text for Prediction")

user_input = st.text_area(
    "Paste text (post, thought, message):",
    height=180
)

if st.button("🔍 Predict"):
    if "model" not in st.session_state:
        st.warning("⚠️ Please train/load the model first.")
    elif not user_input.strip():
        st.warning("⚠️ Please enter some text.")
    else:
        clean = clean_text(user_input)
        vec = st.session_state["tfidf"].transform([clean])
        prediction = st.session_state["model"].predict(vec)[0]
        probs = st.session_state["model"].predict_proba(vec)[0]

        st.subheader("🧾 Prediction Result")

        if prediction == "Burnout":
            st.error("🔥 Burnout detected")
        else:
            st.success("💼 Stress detected")

        st.write("### Confidence")
        for label, prob in zip(st.session_state["model"].classes_, probs):
            st.write(f"**{label}**: {prob:.2%}")
