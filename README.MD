# Project B - Klasifikasi sentimen

## Persiapan
    pip install -r requirements.txt

## Cara menjalankan
Untuk melatih ulang, letakkan `sentimen_wisata_wonosobo.csv` di folder ini.

    python sentimen.py                        # latih + evaluasi, simpan model.joblib
    python sentimen.py masuk.csv keluar.csv   # prediksi batch (kolom id, review)
    streamlit run app_sentimen.py             # GUI

Model: TF-IDF (unigram + bigram) + Logistic Regression.

### Cleaning
1500 baris -> 1455 (buang review/label kosong) -> 1440 (buang label `unknown`)
-> 1274 (buang duplikat teks setelah dinormalisasi).
Teks: huruf kecil, buang tanda baca dan angka, normalisasi kata informal. Negasi dipertahankan.

Label akhir: positive 527, negative 399, neutral 348.

### Evaluasi
Split stratified 80:20, random_state=42 (1019 latih, 255 uji).
Accuracy, precision, recall, dan macro F1 = 1.00.

24 contoh kalimat/kata pendek buatan sendiri ditambahkan HANYA ke data latih (total 1043),
karena kata umum seperti "jelek" tidak ada di dataset dan "bagus" hanya muncul di ulasan negatif.

### Keterbatasan
- Skor 1.00 tidak mencerminkan kemampuan pada ulasan asli: data sintetis berpola berulang,
  sehingga data uji sangat mirip data latih.
- Kata yang tidak ada di data latih tidak dikenali.
- Negasi masih bisa salah, contoh "saya tidak kecewa" ditebak negative.
- Review kosong dianggap neutral.