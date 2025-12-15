import re
import joblib
import streamlit as st

# ---------- Helpers ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def integrate(sent_pred, sarc_pred):
    if sarc_pred == 1:
        return "negative" if sent_pred == "positive" else "positive"
    return sent_pred

# ---------- Load models ----------
tfidf_sent = joblib.load("tfidf_sent.pkl")
sent_lr    = joblib.load("sent_lr.pkl")

tfidf_sarc = joblib.load("tfidf_sarc.pkl")
sarc_lr    = joblib.load("sarc_lr.pkl")

# ---------- UI ----------
st.set_page_config(page_title="Sentiment + Sarcasm", page_icon="💬", layout="centered")
st.title("💬 Sentiment + Sarcasm Detection")
st.write("Enter a text to detect **sentiment**, **sarcasm**, and the **adjusted sentiment** after integration.")

text = st.text_area("Text", height=140, placeholder="Type something...")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        clean = clean_text(text)

        sent_vec = tfidf_sent.transform([clean])
        sent_pred = sent_lr.predict(sent_vec)[0]

        sarc_vec = tfidf_sarc.transform([clean])
        sarc_pred = int(sarc_lr.predict(sarc_vec)[0])

        adjusted = integrate(sent_pred, sarc_pred)

        col1, col2, col3 = st.columns(3)
        col1.metric("Sentiment", sent_pred)
        col2.metric("Sarcasm", str(sarc_pred))
        col3.metric("Adjusted", adjusted)

        st.caption("Sarcasm: 0 = Not sarcastic, 1 = Sarcastic")
