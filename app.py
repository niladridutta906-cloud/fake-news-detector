import gradio as gr
import joblib

model = joblib.load("model_v2.pkl")

def check(title):
    if not title.strip():
        return ""
    fake = model.predict_proba([title])[0][1] * 100
    if fake >= 75:
        result = "Likely FAKE"
    elif fake <= 40:
        result = "Likely REAL"
    else:
        result = "UNSURE - please check yourself"
    return f"{result} (fake score: {fake:.1f}%)"

gr.Interface(
    fn=check,
    inputs=gr.Textbox(label="Post or headline (English)"),
    outputs="text",
    title="Fake News Detector",
    description="A learning demo. It looks at writing style, not at whether the news is true. "
                "What you type may be saved as feedback, so don't enter personal information.",
    flagging_options=["It is REAL", "It is FAKE"],
).launch()