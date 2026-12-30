"""Streamlit page in Arabic:  streamlit run UI.py  (start app.py first)"""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:5000/predict"
# Any other answer means that the text is a fact, not an opinion.
RESULT_BOXES = {"ايجابي": st.success, "سلبي": st.error}

st.set_page_config(page_title="تحليل المراجعات")
st.markdown(
    """<style>
    .stApp, .stApp h1, .stApp p, .stApp textarea { direction: rtl; text-align: right !important; }
    </style>""",
    unsafe_allow_html=True,
)
st.title("تحليل المراجعات")
st.write("اكتب مراجعة بالعربية لمعرفة هل هي إيجابية أم سلبية.")

review = st.text_area("المراجعة", max_chars=5000)

if st.button("تحليل", type="primary"):
    if not review.strip():
        st.warning("اكتب مراجعة أولا.")
    else:
        try:
            with st.spinner("جار التحليل..."):
                response = requests.post(API_URL, json={"review": review}, timeout=120)
        except requests.RequestException:
            st.error("الخادم لا يعمل. شغل app.py أولا ثم حاول مرة أخرى.")
        else:
            if response.ok:
                prediction = response.json()["prediction"]
                RESULT_BOXES.get(prediction, st.info)(prediction)
            elif response.status_code == 400:
                st.warning("اكتب مراجعة تحتوي على نص عربي.")
            else:
                st.error("حدث خطأ أثناء التحليل. راجع سجل الخادم.")
