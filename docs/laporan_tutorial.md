# Tutorial & Laporan Proyek: Slang-to-Baku Local LLM

## 1. Pendahuluan

### 1.1 Latar Belakang

Komunikasi digital di Indonesia—seperti pesan instan, ulasan pelanggan, dan media sosial—didominasi oleh bahasa tidak baku (_slang_), singkatan ekstrem (`blm`, `pdhl`, `kmrn`, `bgt`), serta variasi ejaan non-standar. Di sisi lain, banyak kebutuhan hilir seperti penyusunan laporan formal, layanan pelanggan (_customer service_), dokumentasi bisnis, maupun prapemrosesan NLP membutuhkan teks dalam bahasa Indonesia yang baku dan formal.

Mengandalkan layanan Large Language Model (LLM) berbasis _cloud_ API untuk tugas normalisasi teks menimbulkan ketergantungan koneksi internet, biaya per token yang terus berjalan, serta kekhawatiran privasi apabila teks yang diproses mengandung data sensitif pengguna. Sebaliknya, menjalankan _base model_ berukuran kecil secara lokal tanpa adaptasi khusus sering menghasilkan keluaran yang kurang konsisten, gagal memahami kosakata gaul lokal, atau memicu penolakan berlebih (_over-refusal_).

### 1.2 Tujuan Proyek

Proyek ini bertujuan membangun dan mendokumentasikan alur _end-to-end_ **Local LLM Fine-Tuning** menggunakan metode **QLoRA** pada model ringan **`Qwen 2.5 1.5B Instruct`** agar mampu menerjemahkan kalimat bahasa gaul/tidak baku Indonesia menjadi bahasa Indonesia baku secara akurat, cepat, dan 100% lokal (offline) menggunakan **Ollama** dan **Streamlit** pada perangkat laptop standar (CPU, RAM 8 GB).

---

## 2. Arsitektur Sistem

Alur kerja sistem dari tahap persiapan data hingga inferensi lokal dan evaluasi digambarkan pada diagram berikut:

```mermaid
flowchart LR
    A["Dataset STIF-Indonesia<br/>(haryoaw/stif-indonesia)"] --> B["01 Data Preparation<br/>EDA, Cleaning & Split JSONL"]
    B --> C["02 QLoRA Fine-Tuning<br/>Qwen 2.5 1.5B (Unsloth, Colab T4)"]
    C --> D["Merge & Kuantisasi GGUF<br/>Q4_K_M (~986 MB) ke HF Hub"]
    D --> E["Ollama Inference Server<br/>(slang-to-baku, localhost:11434)"]
    E --> F["Streamlit Web UI<br/>(deployment/app.py, localhost:8501)"]
    E --> G["03 Evaluation<br/>359 Data Uji (Base vs Fine-Tuned)"]
```

Penjelasan tiap komponen utama:

1. **Data Preparation (`notebooks/01_data_preparation.ipynb`):** Mengunduh dataset `stif-indonesia`, melakukan EDA, substitusi _placeholder_ anonimisasi, normalisasi spasi/tanda baca, penghapusan duplikat & _data leakage_, lalu mengekspor `train.jsonl`, `val.jsonl`, dan `test.jsonl` dengan _system prompt_ seragam.
2. **QLoRA Fine-Tuning (`notebooks/02_finetuning_qlora.ipynb`):** Memuat `Qwen 2.5 1.5B Instruct` 4-bit melalui Unsloth di GPU T4 Google Colab, melatih adapter LoRA dengan `SFTTrainer` dan `train_on_responses_only`, serta menyimpan grafik _loss_ dan konfigurasi di `results/training_logs/`.
3. **Ekspor & Distribusi GGUF:** Menggabungkan adapter LoRA dengan bobot _base model_, mengonversi ke format GGUF terkuantisasi `Q4_K_M` (~986 MB), dan mengunggahnya ke Hugging Face Hub (`Nastraa/qwen2.5-1.5b-slang-baku-gguf`).
4. **Local Inference Server (`deployment/Modelfile`):** Mendaftarkan model GGUF ke Ollama dengan nama `slang-to-baku` menggunakan `SYSTEM` prompt dan parameter dekoding (`temperature 0.1`, `top_p 0.9`) yang identik dengan konfigurasi _training_.
5. **Web UI & Evaluasi (`deployment/app.py` & `notebooks/03_evaluation.ipynb`):** Antarmuka Streamlit mengirim permintaan ke API lokal Ollama (`http://localhost:11434/api/chat`) untuk demo interaktif, sementara notebook evaluasi membandingkan performa _base model_ vs _fine-tuned model_ pada seluruh 359 data uji.

---

## 3. Persiapan Dataset

### 3.1 Pemilihan & Pengunduhan Dataset

Proyek ini menggunakan dataset _open-source_ **STIF-Indonesia** (`haryoaw/stif-indonesia`) dari Hugging Face yang berisi pasangan kalimat bahasa Indonesia informal (slang/gaul) dan formal (baku). Dataset diunduh langsung melalui library `datasets` di Google Colab pada notebook `notebooks/01_data_preparation.ipynb` dengan jumlah awal **2.499 baris** yang terbagi menjadi `train` (1.922 baris), `dev` (214 baris), dan `test` (363 baris).

### 3.2 Exploratory Data Analysis (EDA)

Pengecekan awal terhadap seluruh _split_ menunjukkan:

- **Kelengkapan Data:** Tidak ditemukan nilai kosong (_null_ = 0) maupun duplikat mentah (0 baris) pada seluruh _split_.
- **Temuan Noise:** Ditemukan pola spasi sebelum tanda baca (misal `"orderan , food lg ."`) serta **8 jenis _placeholder_ anonimisasi** (`xxxnumberxxx`, `xxxuserxxx`, `xxxdatexxx`, `xxxmoneyxxx`, `xxxemailxxx`, `xxxtimexxx`, `xxxpercentxxx`, `xxxphonexxx`) pada **31,3%–36,3% baris**.
- **Distribusi Panjang Kalimat:** Rata-rata panjang kalimat pada _split_ `train` bersih adalah **13,3 kata** (informal) dan **13,1 kata** (formal), dengan batas maksimal **35 kata**. Panjang teks yang ringkas ini memungkinkan penggunaan `max_seq_length` kecil (256–512 token) sehingga proses fine-tuning QLoRA efisien dan minim risiko _Out of Memory_ (OOM).

### 3.3 Tahapan Cleaning & Filtering

Untuk menjaga volume data sekaligus memastikan output model natural, diterapkan tahapan pembersihan berikut:

1. **Substitusi _Placeholder_ Konsisten:** Mengganti 8 token `xxx...xxx` dengan entitas realistis yang identik pada kolom `informal` dan `formal` (contoh: `xxxnumberxxx` → `3`, `xxxuserxxx` → `@user`, `xxxmoneyxxx` → `Rp50.000`) agar sepertiga dataset tidak terbuang dan model tidak menghasilkan token `xxx...xxx` saat inferensi.
2. **Normalisasi Spasi & Tanda Baca:** Menghapus spasi ganda serta spasi yang menempel sebelum tanda baca.
3. **Kapitalisasi Target Formal:** Mengubah huruf pertama pada kolom `formal` menjadi huruf kapital sesuai kaidah bahasa baku.
4. **Filtering Baris Identik & Terlalu Pendek:** Membuang baris dengan panjang `< 3` karakter, pasangan yang teks `informal` dan `formal`-nya identik setelah normalisasi (selain perbedaan kapitalisasi awal), serta duplikat baru pasca-_cleaning_.

| Split Dataset      | Jumlah Awal | Dibuang (Cleaning) | Dibuang (Leakage) | Jumlah Bersih Final | File Output                  |
| :----------------- | :---------: | :----------------: | :---------------: | :-----------------: | :--------------------------- |
| Train              |    1.922    |         29         |         0         |      **1.893**      | `data/processed/train.jsonl` |
| Validation (`dev`) |     214     |         3          |         0         |       **211**       | `data/processed/val.jsonl`   |
| Test               |     363     |         2          |         2         |       **359**       | `data/processed/test.jsonl`  |
| **Total**          |  **2.499**  |       **34**       |       **2**       |      **2.463**      | —                            |

![Perbandingan EDA dan Cleaning](assets/eda_cleaning_comparison.png)

**Contoh Sebelum vs Sesudah Cleaning:**

- **Before (informal):** `alhamdulillah stlh libur xxxnumberxxx hari onbid lgsg dikasih orderan , food lg . thanks xxxuserxxx cc`
- **After (informal):** `alhamdulillah stlh libur 3 hari onbid lgsg dikasih orderan, food lg. thanks @user cc`
- **Before (formal):** `alhamdulillah setelah libur xxxnumberxxx hari onbid langsung diberi order , makanan lagi . terima kasih xxxuserxxx cc .`
- **After (formal):** `Alhamdulillah setelah libur 3 hari onbid langsung diberi order, makanan lagi. terima kasih @user cc.`

### 3.4 Konversi Format Instruction Tuning (JSONL)

Seluruh pasangan teks bersih dikonversi ke format percakapan JSON Lines (`.jsonl`) dengan tiga peran (`system`, `user`, `assistant`) menggunakan _system prompt_ berikut:

> _"Kamu adalah asisten penerjemah bahasa Indonesia. Ubah kalimat bahasa gaul atau tidak baku dari pengguna menjadi bahasa Indonesia yang baku dan formal tanpa mengubah makna aslinya."_

### 3.5 Validasi & Error Handling (Pencegahan Data Leakage)

- **Kendala yang Ditemukan:** Saat pengecekan _overlap_ antar-_split_ pasca-konversi JSONL, ditemukan **2 kalimat input** pada `test.jsonl` yang identik dengan data pada `train.jsonl` (_data leakage_). Hal ini terjadi karena dua kalimat kuis media sosial yang awalnya memiliki angka/mention berbeda menjadi sama persis setelah substitusi _placeholder_.
- **Solusi:** Kedua baris tersebut dihapus dari `test.jsonl` (menjadi 359 baris) dan divalidasi ulang hingga seluruh file JSONL lolos pemeriksaan sintaks serta memiliki nilai _overlap_ antar-_split_ sebesar **0**.

## 4. Proses Fine-Tuning (QLoRA)

### 4.1 Lingkungan Komputasi & Pemilihan Base Model

Proses _fine-tuning_ dijalankan pada **Google Colab (Free Tier)** menggunakan GPU **NVIDIA Tesla T4** (kapasitas VRAM 14,56 GB) dengan _framework_ **Unsloth** dan **Hugging Face TRL (`SFTTrainer`)**.

Base model yang dipilih adalah **`Qwen 2.5 1.5B Instruct`** (4-bit quantized) dengan pertimbangan:

1. **Kemampuan bahasa Indonesia yang kuat** pada skala parameter kecil dibanding model sekelasnya (seperti Llama 3.2 1B) berkat cakupan data _pre-training_ multibahasa Asia yang luas.
2. **Efisiensi memori dan ukuran deployment**, cukup ringan dilatih pada GPU T4 gratis (puncak penggunaan VRAM hanya **6,24 GB**) sekaligus ringan dijalankan secara lokal melalui Ollama (~1 GB setelah kuantisasi).
3. **Lisensi terbuka (Apache 2.0)** tanpa memerlukan persetujuan akses khusus (_gated repository_).

Dataset yang digunakan berasal dari `data/processed/` (STIF-Indonesia) yang terdiri atas **1.893 data latih** dan **211 data validasi** berformat percakapan ChatML.

---

### 4.2 Konfigurasi Hyperparameter (Final)

| Parameter                     | Nilai                                                                       | Keterangan                                                                 |
| :---------------------------- | :-------------------------------------------------------------------------- | :------------------------------------------------------------------------- |
| **Metode Fine-Tuning**        | QLoRA (4-bit)                                                               | Hanya melatih **18.464.768** parameter (~1,18% dari 1,56B parameter penuh; 2,04% pada representasi 4-bit) |
| **LoRA Rank (`r`)**           | `16`                                                                        | Kapasitas adaptasi cukup untuk tugas normalisasi teks tanpa membebani VRAM |
| **LoRA Alpha (`lora_alpha`)** | `16`                                                                        | Skala pembaruan bobot seimbang (`alpha/r = 1`)                             |
| **Target Modules**            | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Mencakup seluruh proyeksi _attention_ dan MLP                              |
| **Strategi Loss**             | `train_on_responses_only`                                                   | Perhitungan _loss_ difokuskan 100% pada token jawaban `assistant`          |
| **Effective Batch Size**      | `16`                                                                        | `per_device_train_batch_size = 4` × `gradient_accumulation_steps = 4`      |
| **Learning Rate**             | `2e-4`                                                                      | Laju belajar standar optimal untuk QLoRA (`linear` scheduler, `warmup_steps = 15`) |
| **Jumlah Epoch / Steps**      | `2 epoch` (`238 steps`)                                                     | Dihentikan di titik _validation loss_ terendah (_early stopping_)          |
| **Durasi Training**           | `5,53 menit` (`331,87 detik`)                                               | Total waktu pelatihan model final di Colab T4                              |
| **Peak VRAM**                 | `6,24 GB / 14,56 GB`                                                        | Aman di bawah batas VRAM GPU gratis Colab                                  |

---

### 4.3 Iterasi Eksperimen & Grafik Training Loss

Untuk memperoleh kualitas terjemahan terbaik tanpa _overfitting_, dilakukan 3 iterasi eksperimen dengan pemantauan _training loss_ dan _validation loss_ setiap 30 langkah:

| Eksperimen              | Konfigurasi                            | Total Step |    Durasi    |   Min Val Loss    |   Last Val Loss   | Temuan Utama                                                                                                         |
| :---------------------- | :------------------------------------- | :--------: | :----------: | :---------------: | :---------------: | :------------------------------------------------------------------------------------------------------------------- |
| **Percobaan 1**         | 3 Epoch, _Full Sequence Loss_          |    357     |   8,57 mnt   |      0,9255       |      0,9260       | _Loss_ masih tinggi; sempat terjadi pergeseran makna (_semantic drift_, mis. `kmrn` → `sekarang`).                   |
| **Percobaan 2**         | 3 Epoch, `train_on_responses_only`     |    357     |   8,44 mnt   | 0,5565 (step 240) | 0,5854 (step 357) | Akurasi makna meningkat tajam, tetapi _validation loss_ berbalik naik di epoch ke-3 (indikasi _overfitting_ ringan). |
| **Percobaan 3 (Final)** | **2 Epoch, `train_on_responses_only`** |  **238**   | **5,53 mnt** |    **0,5506**     |    **0,5506**     | **Konvergen bersih tanpa _overfitting_; _over-refusal_ pada _base model_ hilang sepenuhnya.**                        |

Pada **Percobaan 3 (Final)**, _validation loss_ menurun konsisten dari `0,7190` (step 30) hingga mencapai titik terendah **`0,5506`** di step terakhir (step 238), dengan _training loss_ turun dari `0,8599` ke `0,4143` (rata-rata akhir `0,6084`).

![Kurva Training dan Validation Loss](../results/training_logs/loss_curve.png)

_(Detail log konfigurasi dan metrik lengkap tersimpan di `results/training_logs/training_config.json`, dan seluruh kode pelatihan terdokumentasi di `notebooks/02_finetuning_qlora.ipynb`.)_

---

### 4.4 Ekspor Model (GGUF) & Distribusi

Adapter LoRA hasil pelatihan final digabungkan (_merge_) kembali dengan _base model_ 16-bit (3,09 GB), dikonversi ke format **GGUF**, lalu dikuantisasi menggunakan metode **`Q4_K_M`** sehingga ukurannya menyusut menjadi **986 MB** agar ringan dijalankan secara lokal melalui Ollama.

- **Repositori Hugging Face:** [`https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf`](https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf)
- **Nama File GGUF:** `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf`

## 5. Evaluasi (Before vs After)

Evaluasi dilakukan terhadap seluruh **359 sampel data uji** (`data/processed/test.jsonl`) yang tidak pernah digunakan selama proses _training_. Pengujian membandingkan performa **Base Model (`qwen2.5:1.5b`)** dan **Fine-Tuned Model (`slang-to-baku`, GGUF `Q4_K_M`)** menggunakan _engine_ Ollama, _system prompt_, dan parameter dekoding yang identik (`temperature=0.1`, `top_p=0.9`, `num_predict=128`). Proses _benchmarking_ dijalankan di Google Colab (GPU T4) melalui `notebooks/03_evaluation.ipynb`, dan hasil lengkapnya tersimpan di `results/evaluation_comparison.csv`.

### 5.1 Evaluasi Kuantitatif

Seluruh 359 kalimat berhasil diproses tanpa error (`Base: 0 | Fine-Tuned: 0`). Ringkasan skor empat metrik evaluasi otomatis (`BLEU`, `chrF`, `ROUGE-L`, dan `BERTScore` F1 untuk `lang="id"`) terhadap _ground truth_ ditunjukkan pada tabel berikut:

| Model                          |      BLEU |      chrF |   ROUGE-L | BERTScore | Avg Latency GPU (s) |
| :----------------------------- | --------: | --------: | --------: | --------: | ------------------: |
| Qwen 2.5 1.5B (Base)           |     10.28 |     40.42 |     37.31 |     75.50 |               0.292 |
| **slang-to-baku (Fine-Tuned)** | **43.99** | **70.68** | **72.52** | **88.95** |           **0.301** |

**Temuan Utama:**

- **Peningkatan kualitas yang signifikan:** Skor **BLEU** naik lebih dari **4× lipat** (+33,71 poin), diikuti kenaikan **chrF** (+30,26 poin), **ROUGE-L** (+35,21 poin), dan **BERTScore** (+13,45 poin). Ini menunjukkan _fine-tuning_ QLoRA berhasil mengadaptasi model 1.5B agar jauh lebih patuh pada gaya bahasa baku Indonesia.
- **Kesesuaian makna tetap tinggi:** Skor **BERTScore** yang mencapai **88,95** menandakan bahwa secara semantik output model sangat dekat dengan _ground truth_, meskipun skor BLEU lebih moderat akibat variasi diksi yang sah (_one-to-many_).
- **Efisiensi terjaga:** Rata-rata latensi pada GPU T4 hampir identik (`0,292s` vs `0,301s`), menunjukkan proses _fine-tuning_ tidak menambah beban komputasi inferensi.

### 5.2 Evaluasi Kualitatif

Berikut 5 contoh perbandingan langsung antara output _base model_ dan _fine-tuned model_ dari `results/evaluation_comparison.csv`:

| No  | Input Slang                                         | Ground Truth (Baku)                                  | Output Base Model                                   | Output Fine-Tuned (`slang-to-baku`)                  |
| :-: | :-------------------------------------------------- | :--------------------------------------------------- | :-------------------------------------------------- | :--------------------------------------------------- |
|  1  | `belum ada konfirmasi lagi kah min?`                | Belum ada konfirmasi lagikah, admin?                 | Tidak ada konfirmasi lagi, kan?                     | Apakah belum ada konfirmasi lagi admin?              |
|  2  | `matiin notif yg itu. kmrn jg sampah bgt notif ...` | Matikan notifikasi yang itu. kemarin juga sampah...  | Maaf, saya tidak bisa mengubah kalimat tersebut...  | Matikan notifikasi yang itu, kemarin juga sangat...  |
|  3  | `kak, untuk keluhan telkomsel silahkan konfirma...` | Kak, untuk keluhan telkomsel, silahkan konfirmasi... | Kak, untuk keluhan Telkomsel, silakan konfirmasi... | Kak, untuk keluhan telkomsel, silahkan konfirmasi... |
|  4  | `another attempted fraud. potensi penipuan atas...` | Percobaan penipuan lainnya. potensi penipuan atas... | Anda mencoba melakukan penipuan dengan meminta...   | Antrian penipuan yang dilakukan oleh pengemudi...    |
|  5  | `tolong dong udah 3 3 x kayagini. kenapa ya?`       | Tolong! sudah seperti ini, kenapa?                   | kenapa kamu belum 3 3 x kayak gini?                 | Tolong, sudah dua kali kembali ini. kenapa?          |

### 5.3 Error Analysis & Batasan

Berdasarkan tabel perbandingan di atas, terdapat empat faktor utama yang menjelaskan sisa kesalahan dan batas skor metrik:

1. **Limitasi metrik berbasis pencocokan kata (_one-to-many_):** Pada contoh #1, hasil model (_"Apakah belum ada konfirmasi lagi admin?"_) sudah baku dan mempertahankan makna asli, namun tetap terkena penalti BLEU karena pilihan katanya berbeda dari _ground truth_.
2. **Penolakan (_over-refusal_) pada _base model_ teratasi:** Pada contoh #2, _base model_ menolak menerjemahkan kalimat yang mengandung kata bernada negatif (_"sampah"_), sedangkan model _fine-tuned_ berhasil memprosesnya.
3. **Noise pada _ground truth_ dataset:** Beberapa referensi di dataset masih mengandung ketidakkonsistenan ejaan atau kapitalisasi (misalnya penggunaan _"silahkan"_ alih-alih _"silakan"_ pada contoh #3, atau huruf kecil setelah tanda titik).
4. **Keterbatasan kapasitas model 1.5B (4-bit) pada _code-switching_ dan angka:** Pada kalimat campuran Inggris–Indonesia (contoh #4, _"another attempted fraud"_) dan pengulangan angka tidak standar (contoh #5, _"3 3 x"_), model masih rentan mengalami pergeseran makna (_"Antrian penipuan..."_ dan _"dua kali"_).

## 6. Deployment Lokal (Ollama & Streamlit)

Pada tahap ini, model fine-tuned berformat GGUF (`Q4_K_M`, ukuran ~986 MB) dijalankan secara 100% lokal tanpa ketergantungan API eksternal menggunakan **Ollama** sebagai _inference server_ dan **Streamlit** sebagai antarmuka web.

### 6.1 Konfigurasi Model di Ollama

1. Unduh model GGUF hasil kuantisasi dari Hugging Face:
   ```bash
   ollama pull hf.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf:Q4_K_M
   ```
2. Daftarkan model lokal bernama `slang-to-baku` menggunakan `deployment/Modelfile` yang menyematkan _system prompt_ dan parameter `temperature 0.1` identik dengan konfigurasi _fine-tuning_:
   ```bash
   cd deployment
   ollama create slang-to-baku -f Modelfile
   ```
3. Verifikasi inferensi via terminal:
   ```bash
   ollama run slang-to-baku "blm dibales jg sm adminnya, pdhl udh dr kmrn chat"
   ```
   Output: _"Belum dibalas juga dengan adminnya, padahal sudah dari kemarin chat."_

### 6.2 Menjalankan Antarmuka Web (Streamlit)

1. Pasang dependensi Python (`streamlit` dan `requests`):
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi web lokal:
   ```bash
   streamlit run app.py
   ```
3. Akses antarmuka melalui `http://localhost:8501`. Aplikasi berkomunikasi langsung dengan endpoint lokal Ollama (`http://localhost:11434/api/chat`) dengan rata-rata waktu inferensi lokal sekitar **~3 detik** pada CPU laptop standar (RAM 8 GB).

![Tampilan Web UI Streamlit Slang-to-Baku](assets/ui_demo.png)

### 6.3 Troubleshooting & Error Handling

Berikut beberapa kendala utama yang ditemui selama pengerjaan proyek beserta solusinya:

| Tahap | Kendala / Error | Penyebab | Solusi |
| :---- | :-------------- | :------- | :----- |
| **Data Prep** | Terdeteksi 2 kalimat _overlap_ antara `test.jsonl` dan `train.jsonl` (_data leakage_) | Substitusi _placeholder_ `xxx...xxx` membuat dua kalimat kuis yang berbeda angka/mention menjadi identik | Hapus 2 baris _overlap_ dari `test.jsonl` dan lakukan validasi ulang hingga _overlap_ = 0 |
| **Fine-Tuning** | _Semantic drift_ & _validation loss_ tinggi pada Percobaan 1 (`0,9260`) | Perhitungan _loss_ mencakup seluruh prompt (_full sequence loss_), sehingga bobot terbagi ke token instruksi | Aktifkan `train_on_responses_only` agar _loss_ 100% difokuskan pada token jawaban `assistant` |
| **Fine-Tuning** | _Validation loss_ berbalik naik di epoch ke-3 pada Percobaan 2 (`0,5565 → 0,5854`) | Indikasi _overfitting_ ringan pada dataset berukuran ~1.893 baris | Hentikan pelatihan pada **2 epoch** (`238 steps`), menghasilkan `min_val_loss = 0,5506` tanpa _overfitting_ |
| **Deployment** | `ConnectionError` saat menekan tombol **Terjemahkan** di Streamlit | Layanan background Ollama belum aktif pada `localhost:11434` | Jalankan aplikasi Ollama atau perintah `ollama serve` sebelum menjalankan `streamlit run app.py` |
| **Deployment** | `HTTPError` / model `slang-to-baku` tidak ditemukan | Model belum didaftarkan ke Ollama lokal dari `Modelfile` | Jalankan `ollama pull hf.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf:Q4_K_M` lalu `ollama create slang-to-baku -f Modelfile` |
| **Deployment** | Output model melenceng atau terlalu kreatif saat inferensi lokal | Perbedaan `SYSTEM` prompt atau nilai `temperature` tinggi | Pastikan `deployment/Modelfile` menggunakan `SYSTEM` prompt dan `PARAMETER temperature 0.1` yang identik dengan saat _training_ |

## 7. Kesimpulan & Pengembangan Selanjutnya

### 7.1 Kesimpulan

Proyek **Slang-to-Baku Local LLM** berhasil mengimplementasikan alur _end-to-end_ mulai dari pembersihan dataset (`stif-indonesia`), _fine-tuning_ QLoRA pada **Qwen 2.5 1.5B**, kuantisasi ke format GGUF (`Q4_K_M`, ~986 MB), hingga _deployment_ penuh secara lokal menggunakan **Ollama** dan **Streamlit**. Evaluasi pada seluruh 359 data uji menunjukkan peningkatan performa yang konsisten dibanding _base model_ (**BLEU 10.28 → 43.99**, **chrF 40.42 → 70.68**, **ROUGE-L 37.31 → 72.52**, **BERTScore 75.50 → 88.95**) dengan latensi inferensi yang tetap ringan (~0,3 detik di GPU T4 dan ~3 detik di CPU laptop RAM 8 GB).

### 7.2 Pengembangan Selanjutnya (Future Work)

1. **Pembersihan & Augmentasi Dataset:** Merapikan inkonsistensi ejaan pada _ground truth_ (seperti kapitalisasi setelah tanda titik dan kata tidak baku `silahkan` → `silakan`) serta menambah variasi kalimat _code-switching_ (Inggris–Indonesia) dan penulisan angka.
2. **Eksperimen Skala Model & Kuantisasi:** Menguji model yang sedikit lebih besar (seperti **Qwen 2.5 3B**) atau presisi kuantisasi lebih tinggi (`Q5_K_M` / `Q8_0`) untuk mengurangi pergeseran makna pada kalimat kompleks.
3. **Evaluasi Kualitatif Skala Besar:** Melengkapi evaluasi otomatis dengan **LLM-as-a-Judge** atau penilaian manusia (_human evaluation_) guna mengukur aspek keluwesan dan kepatuhan PUEBI/KBBI yang belum sepenuhnya tertangkap oleh metrik otomatis.
