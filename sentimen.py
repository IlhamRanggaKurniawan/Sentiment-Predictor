import re
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
import sys

import pandas as pd

BASE = Path(__file__).parent
DATA = BASE / "sentimen_wisata_wonosobo.csv"
FILE_MODEL = BASE / "model.joblib"
LABEL = ["negative", "neutral", "positive"]
SLANG = {"sy": "saya", "aku": "saya", "tdk": "tidak", "nggak": "tidak", "gak": "tidak",
         "ga": "tidak", "yg": "yang", "bgt": "banget", "dgn": "dengan", "tp": "tapi", "krn": "karena"}

def bersihkan(teks) :
    teks = re.sub(r"[^a-z\s]", " ", str(teks).lower())
    return " ".join(SLANG.get(k, k) for k in teks.split())

def muat_data():
    df = pd.read_csv(DATA)
    print("Jumlah baris awal:", len(df))
    print("Missing:\n", df.isna().sum())
    print("Label mentah:\n", df.sentimen.value_counts(dropna=False))
    print("Review duplikat (mentah):", df.review.dropna().duplicated().sum())

    df = df.dropna(subset=["review", "sentimen"])
    print("Setelah buang kosong:", len(df))
    df["sentimen"] = df.sentimen.str.strip().str.lower()
    df = df[df.sentimen.isin(LABEL)]
    print("Setelah buang label tidak valid:", len(df))
    df = df.assign(teks=df.review.map(bersihkan))
    df = df[df.teks != ""].drop_duplicates(subset="teks")
    print("Setelah buang duplikat:", len(df))
    print("Distribusi akhir:\n", df.sentimen.value_counts())
    return df

def latih():
    df = muat_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df.teks, df.sentimen, test_size=0.2, random_state=42, stratify=df.sentimen)

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    X_latih, y_latih = list(X_train), list(y_train)
    for label, contoh in TAMBAHAN.items():
        X_latih += contoh
        y_latih += [label] * len(contoh)
    model.fit(X_latih, y_latih)
    pred = model.predict(X_test)

    print("\nData latih:", len(X_train), "| data uji:", len(X_test))
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print(classification_report(y_test, pred, digits=4))
    cm = confusion_matrix(y_test, pred, labels=LABEL)
    print(cm)

    joblib.dump({
        "model": model, "cm": cm, "distribusi": df.sentimen.value_counts(),
        "laporan": classification_report(y_test, pred, output_dict=True),
    }, FILE_MODEL)
    print("Model disimpan:", FILE_MODEL.name)

def prediksi(model, daftar_review):
    teks = [bersihkan(r) for r in daftar_review]
    hasil = model.predict(teks)
    return [h if t else "neutral" for t, h in zip(teks, hasil)]


def prediksi_batch(masuk, keluar):
    df = pd.read_csv(masuk)
    model = joblib.load(FILE_MODEL)["model"]
    df["sentimen"] = prediksi(model, df.review.fillna(""))
    df[["id", "sentimen"]].to_csv(keluar, index=False)
    print("Tersimpan:", keluar)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        prediksi_batch(sys.argv[1], sys.argv[2])
    else:
        latih()