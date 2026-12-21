import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Load pre-trained models
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_artifacts()
except Exception as e:
    st.error(f"Error loading model or vectorizer: {e}. Please ensure 'model.joblib' and 'tfidf.joblib' are present.")

# Preprocessing logic
def preprocess_review(review):
    review = BeautifulSoup(review, "html.parser").get_text(" ")
    review = review.lower().strip()
    review = re.sub(r'[^a-zA-Z0-9\s]', '', review)
    return review

# Streamlit app UI
st.set_page_config(page_title="Movie Sentiment Classifier", layout="centered")
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Determine whether your movie review has a positive or negative sentiment.")

user_input = st.text_area("Enter your movie review here:", height=150)

if st.button("Predict Sentiment"):
    if user_input.strip() != "":
        cleaned_text = preprocess_review(user_input)
        review_vector = tfidf.transform([cleaned_text])
        
        # Predict probability and classes
        probabilities = model.predict_proba(review_vector)[0]
        prediction = model.predict(review_vector)[0]
        
        st.subheader("Prediction Result:")
        if prediction == 1:
            st.success(f"✨ **Positive Sentiment** (Confidence: {probabilities[1]:.2%})")
        else:
            st.error(f"🚨 **Negative Sentiment** (Confidence: {probabilities[0]:.2%})")
            
        # Optional confidence details
        st.write("**Sentiment Probabilities:**")
        col1, col2 = st.columns(2)
        col1.metric("Positive Probability", f"{probabilities[1]:.2%}")
        col2.metric("Negative Probability", f"{probabilities[0]:.2%}")
    else:
        st.warning("Please write something before clicking predict.")
