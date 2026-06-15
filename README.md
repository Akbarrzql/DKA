# Tugas Besar Credit Default Risk

Proyek ini menerapkan **Fuzzy Mamdani**, **Fuzzy Sugeno**, dan **Random Forest**
untuk menilai risiko default nasabah kartu kredit. Dataset yang digunakan adalah
[Default of Credit Card Clients dari UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

## Struktur Proyek

```text
.
├── app.py                 # Aplikasi Streamlit
├── download_data.py       # Pengunduh dataset UCI
├── eda.py                 # EDA dan feature engineering
├── train.py               # Pelatihan model Random Forest
├── requirements.txt
├── data/                  # Dataset mentah/hasil feature engineering
├── models/                # Model dan metrik hasil training
├── notebooks/
│   └── analisis_fuzzy_credit_default.ipynb
├── outputs/eda/           # Grafik EDA
└── src/
    ├── data.py            # Loader, cleaning, feature engineering
    ├── fuzzy.py           # Mamdani dan Sugeno
    └── model.py           # Pipeline Random Forest
```

## Cara Menjalankan

Gunakan Python 3.10-3.12 bila memungkinkan.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python eda.py
python train.py
streamlit run app.py
```

Notebook dapat dibuka dengan:

```bash
jupyter notebook notebooks/analisis_fuzzy_credit_default.ipynb
```

Jalankan semua sel secara berurutan agar tabel dan grafik evaluasi tersimpan di
notebook sebelum dikumpulkan.

## Metodologi

Input fuzzy terdiri atas rata-rata keterlambatan, utilisasi kredit, dan rasio
pembayaran. Mamdani menggunakan implikasi MIN, agregasi MAX, serta centroid.
Sugeno menggunakan firing strength yang sama dengan konsekuen linear dan weighted
average. Random Forest dilatih pada fitur demografi dan fitur agregat enam bulan.

Skor fuzzy dan probabilitas ML disajikan pada skala 0-100. Kategori risiko:

- Rendah: skor di bawah 35
- Sedang: skor 35 sampai di bawah 65
- Tinggi: skor 65 atau lebih

## Urutan Penyelesaian Tugas

1. Isi identitas, rumusan masalah, dan batasan penelitian pada notebook.
2. Jalankan `eda.py`, lalu jelaskan distribusi target dan korelasi fitur.
3. Jalankan semua sel notebook dan catat hasil evaluasi aktual.
4. Lengkapi bagian pembahasan dan kesimpulan berdasarkan hasil, bukan contoh.
5. Uji minimal tiga skenario di Streamlit: risiko rendah, sedang, dan tinggi.
6. Ambil tangkapan layar antarmuka dan hasil pengujian untuk laporan/presentasi.
7. Jelaskan alasan pemilihan membership function dan aturan saat presentasi.
8. Kumpulkan source code, notebook yang sudah dijalankan, laporan, dan petunjuk
   instalasi.

## Catatan Akademik

Dataset memiliki ketidakseimbangan kelas. Karena itu jangan hanya membahas
accuracy; utamakan juga recall kelas default, F1-score, ROC-AUC, dan confusion
matrix. Sistem ini merupakan prototipe akademik dan tidak layak digunakan sebagai
keputusan kredit nyata tanpa validasi, audit fairness, dan tata kelola model.

## Sitasi Dataset

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C55S3H
