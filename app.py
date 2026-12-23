import streamlit as st
import joblib

st.set_page_config(page_title="Fake News Detector")

@st.cache_resource
def load_model():
    return joblib.load("model_v2.pkl")

model = load_model()

st.title("Fake News Detector")
st.caption("A learning demo. It looks at writing style, not at whether the news is true. "
           "What you type may be saved as feedback, so don't enter personal information.")

title = st.text_area("Post or headline (English)")

if st.button("Check") and title.strip():
    fake = model.predict_proba([title])[0][1] * 100
    if fake >= 75:
        st.error(f"Likely FAKE (fake score: {fake:.1f}%)")
    elif fake <= 40:
        st.success(f"Likely REAL (fake score: {fake:.1f}%)")
    else:
        st.warning(f"UNSURE - please check yourself (fake score: {fake:.1f}%)")
