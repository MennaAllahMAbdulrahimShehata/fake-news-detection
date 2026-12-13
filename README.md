# Fake News Detection | كشف الأخبار المزيفة

Classifies English news articles as FAKE or REAL with TF-IDF and a Linear SVM, with a bilingual Streamlit demo.

## Data
[fake_or_real_news.csv](https://github.com/lutzhamel/fake-news): 6,335 articles (title, text, label), mostly US politics around the 2016 election. 6,059 remain after removing empty and repeated ones, about half FAKE and half REAL.

## Results on unseen articles (1,212)

| Metric | Value |
|---|---|
| Accuracy | 0.94 (baseline 0.51) |
| Precision (FAKE) | 0.93 |
| Recall (FAKE) | 0.96 |
| F1 (FAKE) | 0.95 |

Chosen by 5-fold cross-validation over Logistic Regression and Naive Bayes.

## Run it
```bash
pip install -r requirements.txt
python -m src.train
streamlit run app.py
jupyter notebook notebooks/fake_news_detection.ipynb
```

## Limitations
The model learns writing style, sources and dates, not truth. It does not fact-check, and accuracy on newer or different news will be much lower.

---

<div dir="rtl">

## بالعربي
**الداتا:** 6,335 خبر بالإنجليزي، كل واحد فيه عنوان ونص وتصنيف (مزيف أو حقيقي)، أغلبهم عن السياسة الأمريكية وقت انتخابات 2016. بعد حذف الفاضي والمكرر فضل 6,059، حوالي نصهم مزيف ونصهم حقيقي.

**النتيجة:** دقة 94% على أخبار لم يرها الموديل.

**القيود:** الموديل بيتعلم أسلوب الكتابة والمصدر والتاريخ، مش الحقيقة. ما بيتحققش من المعلومات، ودقته هتقل كتير على أخبار أحدث أو من مصادر تانية.

</div>
