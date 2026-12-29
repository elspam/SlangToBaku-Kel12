<!-- Draf dokumentasi tutorial lengkap (opsional jika laporan di Word/PDF) -->

# Tutorial & Laporan Proyek: Slang-to-Baku Local LLM

## 1. Pendahuluan

<!-- Jelaskan latar belakang masalah normalisasi teks slang Indonesia ke bahasa baku -->

## 2. Arsitektur Sistem

<!-- Masukkan diagram/penjelasan arsitektur dari docs/assets/ -->

## 3. Persiapan Dataset

<!-- Langkah-langkah pengolahan dataset STIF-Indonesia -->

## Persiapan & Preprocessing Dataset

### 1. Pemilihan & Pengunduhan Dataset

Proyek ini menggunakan dataset _open-source_ **STIF-Indonesia** (`haryoaw/stif-indonesia`) dari Hugging Face yang berisi pasangan kalimat bahasa Indonesia informal (slang/gaul) dan formal (baku). Dataset diunduh langsung melalui library `datasets` di Google Colab pada notebook `notebooks/01_data_preparation.ipynb` dengan jumlah awal **2.499 baris** yang terbagi menjadi `train` (1.922 baris), `dev` (214 baris), dan `test` (363 baris).

### 2. Exploratory Data Analysis (EDA)

Pengecekan awal terhadap seluruh _split_ menunjukkan:

- **Kelengkapan Data:** Tidak ditemukan nilai kosong (_null_ = 0) maupun duplikat mentah (0 baris) pada seluruh _split_.
- **Temuan Noise:** Ditemukan pola spasi sebelum tanda baca (misal `"orderan , food lg ."`) serta **8 jenis _placeholder_ anonimisasi** (`xxxnumberxxx`, `xxxuserxxx`, `xxxdatexxx`, `xxxmoneyxxx`, `xxxemailxxx`, `xxxtimexxx`, `xxxpercentxxx`, `xxxphonexxx`) pada **31,3%–36,3% baris**.
- **Distribusi Panjang Kalimat:** Rata-rata panjang kalimat pada _split_ `train` bersih adalah **13,3 kata** (informal) dan **13,1 kata** (formal), dengan batas maksimal **35 kata**. Panjang teks yang ringkas ini memungkinkan penggunaan `max_seq_length` kecil (256–512 token) sehingga proses fine-tuning QLoRA efisien dan minim risiko _Out of Memory_ (OOM).

### 3. Tahapan Cleaning & Filtering

Untuk menjaga volume data sekaligus memastikan output model natural, diterapkan tahapan pembersihan berikut:

1. **Substitusi _Placeholder_ Konsisten:** Mengganti 8 token `xxx...xxx` dengan entitas realistis yang identik pada kolom `informal` dan `formal` (contoh: `xxxnumberxxx` $\rightarrow$ `3`, `xxxuserxxx` $\rightarrow$ `@user`, `xxxmoneyxxx` $\rightarrow$ `Rp50.000`) agar sepertiga dataset tidak terbuang dan model tidak menghasilkan token `xxx...xxx` saat inferensi.
2. **Normalisasi Spasi & Tanda Baca:** Menghapus spasi ganda serta spasi yang menempel sebelum tanda baca.
3. **Kapitalisasi Target Formal:** Mengubah huruf pertama pada kolom `formal` menjadi huruf kapital sesuai kaidah bahasa baku.
4. **Filtering Baris Identik & Terlalu Pendek:** Membuang baris dengan panjang `< 3` karakter, pasangan yang teks `informal` dan `formal`-nya identik setelah normalisasi (selain perbedaan kapitalisasi awal), serta duplikat baru pasca-_cleaning_.

| Split Dataset      | Jumlah Awal | Dibuang (Cleaning) | Dibuang (Leakage) | Jumlah Bersih Final | File Output                  |
| :----------------- | :---------: | :----------------: | :---------------: | :-----------------: | :--------------------------- |
| Train              |    1.922    |         29         |         0         |      **1.893**      | `data/processed/train.jsonl` |
| Validation (`dev`) |     214     |         3          |         0         |       **211**       | `data/processed/val.jsonl`   |
| Test               |     363     |         2          |         2         |       **359**       | `data/processed/test.jsonl`  |
| **Total**          |  **2.499**  |       **34**       |       **2**       |      **2.463**      | —                            |

_(Sisipkan gambar `docs/assets/eda_cleaning_comparison.png` di sini)_

**Contoh Sebelum vs Sesudah Cleaning:**

- **Before (informal):** `alhamdulillah stlh libur xxxnumberxxx hari onbid lgsg dikasih orderan , food lg . thanks xxxuserxxx cc`
- **After (informal):** `alhamdulillah stlh libur 3 hari onbid lgsg dikasih orderan, food lg. thanks @user cc`
- **Before (formal):** `alhamdulillah setelah libur xxxnumberxxx hari onbid langsung diberi order , makanan lagi . terima kasih xxxuserxxx cc .`
- **After (formal):** `Alhamdulillah setelah libur 3 hari onbid langsung diberi order, makanan lagi. terima kasih @user cc.`

### 4. Konversi Format Instruction Tuning (JSONL)

Seluruh pasangan teks bersih dikonversi ke format percakapan JSON Lines (`.jsonl`) dengan tiga peran (`system`, `user`, `assistant`) menggunakan _system prompt_ berikut:

> _"Kamu adalah asisten penerjemah bahasa Indonesia. Ubah kalimat bahasa gaul atau tidak baku dari pengguna menjadi bahasa Indonesia yang baku dan formal tanpa mengubah makna aslinya."_

### 5. Validasi & Error Handling (Pencegahan Data Leakage)

- **Kendala yang Ditemukan:** Saat pengecekan _overlap_ antar-_split_ pasca-konversi JSONL, ditemukan **2 kalimat input** pada `test.jsonl` yang identik dengan data pada `train.jsonl` (_data leakage_). Hal ini terjadi karena dua kalimat kuis media sosial yang awalnya memiliki angka/mention berbeda menjadi sama persis setelah substitusi _placeholder_.
- **Solusi:** Kedua baris tersebut dihapus dari `test.jsonl` (menjadi 359 baris) dan divalidasi ulang hingga seluruh file JSONL lolos pemeriksaan sintaks serta memiliki nilai _overlap_ antar-_split_ sebesar **0**.

## 4. Proses Fine-Tuning (QLoRA)

<!-- Detail hyperparameter, lingkungan Colab/GPU, dan grafik training loss -->

## 5. Evaluasi (Before vs After)

<!-- Ringkasan hasil perbandingan base model vs fine-tuned model -->

## 6. Deployment Lokal (Ollama & Web UI)

<!-- Cara menjalankan Modelfile dan app.py secara lokal -->
