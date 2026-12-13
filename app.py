"""Streamlit demo:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.train import train

TEXT = {
    "English": {
        "title": "Fake news detector",
        "warning": "Educational project. It judges writing style and does not check facts.",
        "input": "Paste a full English news article",
        "button": "Check",
        "FAKE": "The writing looks like the fake articles in the training data.",
        "REAL": "The writing looks like the real articles in the training data.",
        "short": "Paste at least 50 words.",
        "quality": "How good is the model on unseen articles?",
    },
    "العربية": {
        "title": "كاشف الأخبار المزيفة",
        "warning": "مشروع تعليمي. يحكم على أسلوب الكتابة ولا يتحقق من صحة المعلومات.",
        "input": "الصق خبرًا كاملًا بالإنجليزية",
        "button": "افحص",
        "FAKE": "أسلوب الكتابة يشبه الأخبار المزيفة في بيانات التدريب.",
        "REAL": "أسلوب الكتابة يشبه الأخبار الحقيقية في بيانات التدريب.",
        "short": "الصق 50 كلمة على الأقل.",
        "quality": "ما مدى جودة الموديل على أخبار لم يرها؟",
    },
}


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


st.set_page_config(page_title="Fake news detector", page_icon="📰")
lang = st.sidebar.radio("Language / اللغة", list(TEXT))
t = TEXT[lang]
if lang == "العربية":
    st.markdown("<style>.stMain{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)

model, report = get_model()
st.title(t["title"])
st.warning(t["warning"])

with st.form("article"):
    article = st.text_area(t["input"], height=250)
    submitted = st.form_submit_button(t["button"])

if submitted:
    if len(article.split()) < 50:
        st.info(t["short"])
    else:
        label = model.predict([article])[0]
        (st.error if label == "FAKE" else st.success)(t[label])

with st.expander(t["quality"]):
    st.write(report["best_model"])
    st.table(pd.DataFrame(report["test"], index=["test"]).T.round(3))
