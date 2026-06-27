# SentiGili – Gili Trawangan Sentiment Analysis Dashboard

SentiGili adalah aplikasi dasbor analisis sentimen pariwisata Gili Trawangan berbasis web yang dirancang secara profesional dan siap pakai (*commercial-grade*). Dasbor ini mengolah ulasan wisatawan menggunakan kombinasi **Flask** untuk backend dan model **Support Vector Machine (SVM) Pipeline** untuk klasifikasi sentimen berkinerja tinggi.

<img width="1901" height="912" alt="image" src="https://github.com/user-attachments/assets/b1ad70bd-ee08-45cc-908b-1647e22861c2" />

---

##  Fitur Utama

1. **Overview Dashboard (Analitik Interaktif)**:
   - **Metrik Utama (KPIs)**: Total Ulasan, % Sentimen Positif, Netral, Negatif, dan Rata-rata Keyakinan Model.
   - **Chart.js**: Grafik proporsi sentimen berbentuk Doughnut dan visualisasi Tren Sentimen Historis berbentuk Line Chart yang interaktif.
   - **Top Keywords**: Ekstraksi 10 kata kunci terpopuler dinamis untuk masing-masing kelas sentimen.
   - **Interactive Word Clouds**: Beralih visualisasi awan kata secara dinamis (*All*, *Positive*, *Neutral*, *Negative*) dengan tab kontrol.

2. **Review Explorer**:
   - Menampilkan seluruh 1.028 ulasan dalam tabel interaktif.
   - Pencarian instan seiring mengetik (*as-you-type search*), penyaringan sentimen, dan paginasi berkecepatan tinggi di sisi klien.
   - Modal detail ulasan lengkap yang menyajikan teks ulasan asli, teks bersih hasil prapemrosesan NLP (stemming & stopwords), tingkat keyakinan model, dan topik ulasan.

3. **Single Predictor (Penguji Ulasan Tunggal)**:
   - Masukkan ulasan secara manual untuk menganalisis sentimen secara real-time.
   - Menyertakan bilah kemajuan (*progress bar*) tingkat keyakinan dan rincian persentase probabilitas untuk semua kelas sentimen (Positif, Netral, Negatif).
   - Tombol demo cepat dengan kalimat contoh ulasan.

4. **Batch Sentiment Analyzer (Analisis Masal CSV)**:
   - Fitur unggah file ulasan massal (format `.csv`) melalui dropzone seret-lepas (*drag & drop*).
   - Deteksi otomatis kolom teks ulasan.
   - Bilah progres pemrosesan dan tabel pratinjau hasil (5 baris pertama).
   - Ekspor file CSV yang teranalisis secara instan dengan penambahan kolom baru `Predicted Sentiment` dan `Confidence Score`.

5. **Developer API Hub & Sandbox**:
   - Dokumentasi lengkap API endpoint `/api/predict` (POST).
   - Konsol uji coba langsung (*live sandbox*) untuk menguji API request & inspect JSON response dari browser.
   - Potongan kode siap pakai dalam bahasa **cURL**, **Python (Requests)**, dan **JavaScript (Fetch)**.

6. **Model Performance Details**:
   - Menampilkan metrik utama evaluasi model (Accuracy, Precision, Recall, F1-Score).
   - Heatmap matriks kebingungan (*Confusion Matrix*) interaktif yang digambar menggunakan CSS grid.

---

##  Tech Stack

- **Backend**: Python 3, Flask, Scikit-learn (SVM Pipeline), Pandas, Joblib.
- **Frontend**: Bootstrap 5, Bootstrap Icons, Chart.js.
- **Design Style**: Tropical Glassmorphism.

---

##  Struktur Proyek

```
flask-sentiment-analysis/
│
├── app.py                      # Backend utama, API, dan logika kalkulasi statistik
├── requirements.txt            # Daftar pustaka dependensi proyek
├── svm_sentiment_pipeline.pkl  # Pipeline model SVM (TF-IDF + LinearSVC)
├── fingili.csv                 # Dataset ulasan pariwisata Gili Trawangan
│
├── static/
│   ├── icon.png                # Logo & favicon aplikasi
│   ├── bg.gif                  # Gambar animasi latar belakang dasbor
│   ├── css/
│   │   └── style.css           # Desain sistem Glassmorphism & layout responsif
│   └── images/
│       └── wc_*.png            # Gambar wordcloud statis per kategori sentimen
│
└── templates/
    ├── base.html               # Layout induk aplikasi (sidebar & cdns)
    ├── dashboard.html          # Dasbor grafik & ringkasan statistik
    ├── explorer.html           # Penjelajah tabel data ulasan
    ├── predict.html            # Antarmuka klasifikasi teks tunggal
    ├── batch.html              # Antarmuka unggah & analisis file CSV massal
    ├── model.html              # Detail performa model & confusion matrix
    └── developer.html          # Dokumentasi API & sandbox playground
```

---

##  Cara Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/letmekyx/sentigili.git
cd sentigili
```

### 2. Buat Virtual Environment

```bash
python -m venv venv
```

### 3. Aktifkan Virtual Environment

**Windows (PowerShell)**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD)**

```cmd
venv\Scripts\activate
```

### 4. Instal Dependensi

```bash
pip install -r requirements.txt
```

### 5. Jalankan Server

```bash
python app.py
```

### 6. Akses Dasbor

Buka browser dan akses:

```text
http://127.0.0.1:5000/
```

### 7. Menonaktifkan Virtual Environment

Setelah selesai menggunakan aplikasi:

```bash
deactivate
```
