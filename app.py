import requests
import streamlit as st
import joblib

st.set_page_config(page_title="Fake News Detector")

FORM_URL = ("https://docs.google.com/forms/d/e/"
            "1FAIpQLSeyLwbR45DLPvnZEumDaujkQx2Yb2IY6xP_JcLtbao4x6D7TQ/formResponse")
ENTRY_HEADLINE = "entry.216021784"
ENTRY_RESULT = "entry.214564010"
ENTRY_LABEL = "entry.2110530912"


@st.cache_resource
def load_model():
    return joblib.load("model_v2.pkl")


model = load_model()
tfidf = model.steps[0][1]
clf = model.steps[-1][1]
words = tfidf.get_feature_names_out()


def explain(title, n=3):
    vec = tfidf.transform([title])
    idx = vec.nonzero()[1]
    contrib = {words[i]: vec[0, i] * clf.coef_[0][i] for i in idx}
    fake_words = [w for w, c in sorted(contrib.items(), key=lambda x: -x[1]) if c > 0][:n]
    real_words = [w for w, c in sorted(contrib.items(), key=lambda x: x[1]) if c < 0][:n]
    return fake_words, real_words


def send_feedback(headline, result, label):
    try:
        r = requests.post(
            FORM_URL,
            data={ENTRY_HEADLINE: headline[:500], ENTRY_RESULT: result, ENTRY_LABEL: label},
            timeout=10,
        )
        return r.status_code == 200
    except requests.RequestException:
        return False


st.title("Fake News Detector")
st.caption("A learning demo. It looks at writing style, not at whether the news is true. "
           "If you use the feedback buttons, your text is saved so I can improve the model. "
           "Don't enter personal information.")

if "res" not in st.session_state:
    st.session_state.res = None

title = st.text_area("Post or headline (English)")

if st.button("Check") and title.strip():
    fake = model.predict_proba([title])[0][1] * 100
    if fake >= 75:
        verdict = "Likely FAKE"
    elif fake <= 40:
        verdict = "Likely REAL"
    else:
        verdict = "UNSURE"
    fw, rw = explain(title)
    st.session_state.res = {"title": title, "fake": fake, "verdict": verdict,
                            "fw": fw, "rw": rw, "sent": False}

res = st.session_state.res
if res:
    msg = f"{res['verdict']} (fake score: {res['fake']:.1f}%)"
    if res["verdict"] == "Likely FAKE":
        st.error(msg)
    elif res["verdict"] == "Likely REAL":
        st.success(msg)
    else:
        st.warning(msg + " - please check yourself")

    st.write("**Words pushing toward FAKE:**", ", ".join(res["fw"]) or "none")
    st.write("**Words pushing toward REAL:**", ", ".join(res["rw"]) or "none")
    st.caption("These are the words the model weighed most. They show how it decided, "
               "not whether the claim is true.")

    st.divider()
    if res["sent"]:
        st.success("Thank you! Your feedback was saved.")
    else:
        st.write("**Do you know what this really is? Help improve the model:**")
        c1, c2 = st.columns(2)
        label = None
        if c1.button("It is REAL"):
            label = "REAL"
        if c2.button("It is FAKE"):
            label = "FAKE"
        if label:
            if send_feedback(res["title"], res["verdict"], label):
                st.session_state.res["sent"] = True
                st.rerun()
            else:
                st.error("Could not save feedback right now. Please try again later.")
