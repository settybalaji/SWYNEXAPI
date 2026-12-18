"""Streamlit web UI. Run: streamlit run app.py"""
import streamlit as st
from analyzer import MessageAnalyzer

st.set_page_config(page_title="AI Message Analyzer", page_icon="🛡️")
st.title("🛡️ AI Message Analyzer")
st.caption("Spam detection + sentiment analysis using Hugging Face models (runs locally)")


@st.cache_resource
def load():
    return MessageAnalyzer()


analyzer = load()
text = st.text_area("Enter a message", height=120,
                    placeholder="Congratulations! You won a free iPhone. Click here to claim.")

if st.button("Analyze", type="primary") and text.strip():
    r = analyzer.analyze(text)
    c1, c2 = st.columns(2)
    c1.metric("Spam check", r["spam_label"], f"{r['spam_confidence']:.1%} confidence", delta_color="off")
    c2.metric("Sentiment", r["sentiment"], f"{r['sentiment_confidence']:.1%} confidence", delta_color="off")
    st.json(r)
