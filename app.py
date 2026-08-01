import streamlit as st
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Download NLTK Resources
# -----------------------------
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# -----------------------------
# Load Model and Vectorizer
# -----------------------------
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -----------------------------
# Preprocessing
# -----------------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    text = text.translate(str.maketrans('', '', string.digits))

    # Tokenize
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Stemming
    words = [stemmer.stem(word) for word in words]

    return " ".join(words)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="Movie Review Sentiment",
    page_icon="🎬"
)

st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below to predict whether it is **Positive** or **Negative**."
)

review = st.text_area(
    "Movie Review",
    height=200,
    placeholder="Example: This movie was amazing!"
)

if st.button("Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        # Preprocess review
        clean_review = preprocess(review)

        # Vectorize
        vector = vectorizer.transform([clean_review])

        # Predict
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        
        st.subheader("Prediction")

        if prediction == 1:
            st.success("😊 Positive Review")
            st.write(f"**Confidence:** {probability[1]*100:.2f}%")
        else:
            st.error("😞 Negative Review")
            st.write(f"**Confidence:** {probability[0]*100:.2f}%")

        