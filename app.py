import joblib
import pandas as pd
import streamlit as st

from sentimen import FILE_MODEL, LABEL, prediksi

simpanan = joblib.load(FILE_MODEL)
model, laporan = simpanan["model"], simpanan["laporan"]

st.title("Analisis Sentimen Ulasan Wisata")

teks = st.text_area("Tulis ulasan")
if st.button("Prediksi"):
    if teks.strip():
        st.subheader(prediksi(model, [teks])[0])
    else:
        st.warning("Ulasan masih kosong.")

st.header("Evaluasi model (data uji)")
a, b = st.columns(2)
a.metric("Accuracy", f"{laporan['accuracy']:.2%}")
b.metric("Macro F1", f"{laporan['macro avg']['f1-score']:.2%}")
st.dataframe(pd.DataFrame({k: laporan[k] for k in LABEL}).T)

st.subheader("Confusion matrix (baris = asli, kolom = prediksi)")
st.dataframe(pd.DataFrame(simpanan["cm"], index=LABEL, columns=LABEL))

st.subheader("Distribusi label setelah cleaning")
st.bar_chart(simpanan["distribusi"])