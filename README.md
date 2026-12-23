# Fake News Detector

A machine learning web app that estimates whether a social media post or news headline is written in the style of fake news.

**Live demo:** https://fake-news-detector-ac5yq3dgspzcg843hmf4xw.streamlit.app

> This is a learning project, not a fact-checker. It looks at **how** a headline is written, not at **whether the claim is true**. Don't use it to decide what to believe.

## What it does

You paste a post or headline in English, and the app returns:

- **Likely FAKE** if the fake score is 75% or higher
- **Likely REAL** if the fake score is 40% or lower
- **UNSURE** in between, so the user checks the news themselves

## How it works

1. **Data:** the [WELFake dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) (about 60,000 labeled news items). I trained on the **titles only**, because they are short like social media posts.
2. **Features:** TF-IDF on single words and word pairs (up to 50,000 features).
3. **Model:** Logistic Regression (scikit-learn).
4. **Split:** 80% training, 20% testing.
5. **App:** built with Streamlit and hosted on Streamlit Community Cloud.

## Results

| Model | Accuracy (test set) |
|---|---|
| v1 (first model) | 0.90 |
| v2 (bias reduced, used in the app) | 0.87 |

v2 scores lower on purpose. When I looked at which words the v1 model relied on, it was using news site names like "breitbart" and "york times", and topic words like "hillary", as shortcuts. I removed these words in v2. The accuracy dropped, but the model now depends more on writing style such as `shocking`, `bombshell`, `watch`, `breaking` and `video`.

## Limitations

- It detects **writing style, not truth**. A calmly written false claim can pass as real, and a true story written in dramatic style can be flagged as fake.
- The dataset is mostly **US news from 2016-2017**, so the model has topic bias and does not know recent events.
- Satire and jokes can confuse it.
- It works in **English only**.
- The thresholds (75% and 40%) were picked by hand and are not tuned.

## Run it locally

```bash
git clone https://github.com/niladridutta906-cloud/fake-news-detector.git
cd fake-news-detector
pip install -r requirements.txt
streamlit run app.py
```

The model was trained with scikit-learn 1.6.1. Use the same version, or the model file may not load.

## Files

- `app.py` is the Streamlit web app
- `model_v2.pkl` is the trained model
- `requirements.txt` lists the dependencies

## Roadmap

- [ ] Let users mark a result as right or wrong, and use that feedback (after checking it myself) to retrain
- [ ] Add newer and more varied data, including Indian news
- [ ] Try a transformer model such as DistilBERT
- [ ] Support Hindi and Bengali
- [ ] Add a fact-check lookup so the app can check claims, not just style
