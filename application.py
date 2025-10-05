import streamlit as st
import pickle
import re


model = pickle.load(open('notebooks/model.pkl', 'rb'))
vectorizer = pickle.load(open('notebooks/vectorizer.pkl', 'rb'))

st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")
st.title("📩 Spam Message Classifier")
st.write("Detect whether a message is spam or not using Logistic Regression.")


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

user_input = st.text_area("✉️ Enter your message here:")
cleaned_input = clean_text(user_input)

if st.button("PREDICT"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message before prediction.")
    else:
      
        msg_vec = vectorizer.transform([cleaned_input])
        prediction = model.predict(msg_vec)[0]

       
        spam_keywords = ["free", "win", "prize", "claim", "congratulations"]
        if any(word in cleaned_input.split() for word in spam_keywords):
            prediction = "spam"

       
        if prediction == "spam" or prediction == 1:
            label = "🚨 Spam"
        else:
            label = "✅ Ham"

        st.success(f"Prediction: {label}")

