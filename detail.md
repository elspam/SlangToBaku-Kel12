# Penerjemah Bahasa Gaul/Slang ke Bahasa Indonesia Baku (Local LLM Fine-Tuning)

Proyek kelompok **Fine-Tuning Local LLM** untuk kasus _Text-to-Text Domain Khusus_: menerjemahkan kalimat berbahasa gaul/slang Indonesia menjadi bahasa Indonesia yang baku dan formal. Proyek ini mencakup persiapan dataset kustom, _fine-tuning_ menggunakan QLoRA, konversi ke format GGUF, _deployment_ lokal menggunakan Ollama + Web UI (Streamlit), evaluasi kuantitatif & kualitatif, serta dokumentasi tutorial _step-by-step_.

- **Dataset Utama:** [haryoaw/stif-indonesia](https://huggingface.co/datasets/haryoaw/stif-indonesia)
- **Base Model:** `Qwen 2.5 1.5B Instruct` (via Unsloth 4-bit; `qwen2.5:1.5b` pada Ollama)
- **Link Model Hasil Fine-Tuning (GGUF):** [`Nastraa/qwen2.5-1.5b-slang-baku-gguf`](https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf) (`Q4_K_M`, ~986 MB)

---

## Struktur Folder & Tugas Tiap File

Setiap file di repositori ini memiliki peran dan penanggung jawab masing-masing. Pastikan mengerjakan dan melakukan _commit_ hanya pada file sesuai peran agar riwayat kontribusi tim di Git tercatat rapi.

| Path File / Folder                    | Isi & Aktivitas yang Harus Dikerjakan                                                                                                                                                                             | Penanggung Jawab          |
| :------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------ |
| `data/raw/`                           | Tempat opsional menyimpan salinan CSV mentah dari Hugging Face _(diabaikan oleh `.gitignore` agar repo tetap ringan)_.                                                                                            | Data Engineer             |
| `data/processed/`                     | Menyimpan dataset hasil _cleaning_ yang sudah diformat ke instruksi JSONL (`train.jsonl`, `val.jsonl`, `test.jsonl`).                                                                                             | Data Engineer             |
| `notebooks/01_data_preparation.ipynb` | Notebook Colab untuk mengunduh dataset `stif-indonesia`, EDA singkat (jumlah baris, panjang karakter/token, cek duplikat & _noise_), _cleaning_, dan ekspor JSONL.                                                | Data Engineer             |
| `notebooks/02_finetuning_qlora.ipynb` | Notebook Colab untuk memuat dataset JSONL, mengatur _hyperparameter_ QLoRA (`r`, `lora_alpha`, `lr`, `epoch`), menjalankan training, memantau kurva _loss_, menyimpan adapter, dan konversi ke `.gguf`.           | ML / Fine-Tuning Engineer |
| `results/training_logs/`              | Menyimpan bukti visual kurva _training/validation loss_ (`loss_curve.png`) dan file ringkasan _hyperparameter_ (`training_config.json`) untuk dilampirkan di laporan.                                             | ML / Fine-Tuning Engineer |
| `deployment/Modelfile`                | File konfigurasi untuk mendaftarkan model `.gguf` ke Ollama (berisi sumber model, `SYSTEM` prompt, dan parameter inferensi seperti `temperature 0.1`).                                                            | Deployment Specialist     |
| `deployment/app.py`                   | Kode antarmuka Web UI lokal menggunakan **Streamlit** yang terhubung ke API lokal Ollama (`http://localhost:11434/api/chat`) untuk demo langsung.                                                                 | Deployment Specialist     |
| `deployment/requirements.txt`         | Daftar seluruh library Python (`streamlit`, `requests`, dll.) beserta versinya yang dibutuhkan untuk menjalankan `app.py` di perangkat lokal.                                                                     | Deployment Specialist     |
| `notebooks/03_evaluation.ipynb`       | Skrip pengujian perbandingan _before vs after_ (_base model_ vs _fine-tuned model_) pada seluruh 359 data uji (`test.jsonl`) beserta perhitungan metrik (`BLEU`, `chrF`, `ROUGE-L`, `BERTScore`) dan latensi GPU. | Technical Writer & QA     |
| `results/evaluation_comparison.csv`   | Tabel hasil uji perbandingan 359 sampel berisi input slang, _ground truth_ baku, output _base model_, output _fine-tuned model_, dan latensi inferensi GPU kedua model.                                           | Technical Writer & QA     |
| `docs/assets/`                        | Menyimpan seluruh gambar untuk laporan: diagram arsitektur sistem (`architecture_diagram.png`), grafik EDA (`eda_cleaning_comparison.png`), dan tangkapan layar demo CLI/UI (`ui_demo.png`).                      | Technical Writer & QA     |
| `docs/laporan_tutorial.md`            | Draf laporan utama berbentuk tutorial replikasi _step-by-step_ (dapat juga menjadi sumber sebelum dipindah ke Word/PDF).                                                                                          | Technical Writer & QA     |
| `.gitignore`                          | Daftar pola file yang dilarang masuk Git (bobot model `.gguf`/`.safetensors`, _checkpoint_, cache Python, `data/raw/`).                                                                                           | Semua Anggota             |
| `README.md`                           | Panduan utama repositori, pembagian peran, instruksi kerja tim, dan cara replikasi proyek.                                                                                                                        | Technical Writer & QA     |

---

## Pembagian Peran & Instruksi Kerja (Role-Based)

### 1. Data Engineer & Prep Specialist

- **Nama Anggota:** Nurendra Bagaskara | **NIM:** `103012300108`
- **Fokus:** Memastikan dataset bersih, bebas duplikat/_noise_, dan siap langsung digunakan dalam proses _training_.

**Checklist Tugas:**

- [x] Buka Google Colab dan unduh `haryoaw/stif-indonesia` menggunakan library `datasets`.
- [x] Lakukan analisis data singkat (EDA): catat jumlah data per _split_, distribusi panjang kalimat, dan temuan _noise_ (duplikat, spasi berlebih sebelum tanda baca, atau _placeholder_ khusus).
- [x] Bersihkan teks informal dan formal tanpa merusak makna kalimat.
- [x] Konversi seluruh data ke format _instruction tuning_ (JSONL) dengan instruksi/_system prompt_ yang seragam.
- [x] Simpan hasil akhir ke `data/processed/train.jsonl`, `val.jsonl`, dan `test.jsonl`.
- [x] Rapikan notebook di `notebooks/01_data_preparation.ipynb`, _push_ ke GitHub, dan serahkan catatan hasil EDA ke Technical Writer.

---

### 2. ML / Fine-Tuning Engineer

- **Nama Anggota:** Luhung Setyo Pambudi | **NIM:** `103012330045`
- **Fokus:** Melatih model dengan QLoRA hingga _loss_ menurun wajar dan mengekspor model agar dapat dijalankan secara lokal.

**Checklist Tugas:**

- [x] Tentukan _base model_ yang efisien untuk GPU gratis Colab (`Qwen 2.5 1.5B Instruct` via Unsloth 4-bit).
- [x] Bangun pipeline _fine-tuning_ QLoRA di `notebooks/02_finetuning_qlora.ipynb` (menggunakan Unsloth & Hugging Face TRL `SFTTrainer`) dengan input dari `data/processed/`.
- [x] Dokumentasikan pemilihan _hyperparameter_ (LoRA `r`, `lora_alpha`, `target_modules`, `learning_rate`, `batch_size`, `epochs`).
- [x] Pantau proses _training_, pastikan _training loss_ dan _validation loss_ menurun wajar (melalui 3 iterasi hingga titik optimal 2 _epoch_ tanpa _overfitting_).
- [x] Simpan grafik kurva _loss_ dan log _training_ ke `results/training_logs/` (`loss_curve.png` dan `training_config.json`).
- [x] Lakukan kuantisasi/ekspor model ke format `.gguf` (`Q4_K_M`, ~986 MB) dan unggah ke **Hugging Face Hub**: [`Nastraa/qwen2.5-1.5b-slang-baku-gguf`](https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf).
- [x] Bagikan tautan file `.gguf` beserta _system prompt_ resmi ke Deployment Specialist dan QA Engineer.

---

### 3. Deployment & Integration Specialist

- **Nama Anggota:** Bimantara Ardi Winata | **NIM:** `103012300282`
- **Fokus:** Membuat model hasil _fine-tuning_ dapat dijalankan secara lokal dan responsif melalui antarmuka demo.

**Checklist Tugas:**

- [x] Unduh/tarik model `.gguf` dari Hugging Face Hub (`ollama pull hf.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf:Q4_K_M`).
- [x] Buat `deployment/Modelfile` dengan _system prompt_ dan parameter (`temperature 0.1`) yang **sama persis** dengan konfigurasi saat _fine-tuning_.
- [x] Daftarkan model ke Ollama (`ollama create slang-to-baku -f deployment/Modelfile` dari root, atau `-f Modelfile` dari folder `deployment/`) dan uji via CLI (`ollama run slang-to-baku`).
- [x] Bangun Web UI sederhana di `deployment/app.py` menggunakan **Streamlit** yang terhubung ke API lokal Ollama (`http://localhost:11434/api/chat`).
- [x] Catat seluruh dependensi di `deployment/requirements.txt` (`streamlit`, `requests`, dll.) dan pastikan aplikasi dapat dijalankan ulang dari lingkungan bersih tanpa _error_.
- [x] Pastikan tangkapan layar tampilan CLI dan Web UI (`docs/assets/ui_demo.png`) tersimpan lengkap di `docs/assets/`.

---

### 4. Technical Writer & QA Engineer

- **Nama Anggota:** Ajenk Aurellia Kriswantoro Putri | **NIM:** `103012300003`
- **Fokus:** Membuktikan peningkatan performa _before vs after_ dan menyusun laporan tutorial yang mudah direplikasi.

**Checklist Tugas:**

- [x] Siapkan data uji slang dari `data/processed/test.jsonl` (seluruh **359 sampel**, melampaui target awal minimal 15–20 kalimat).
- [x] Buat `notebooks/03_evaluation.ipynb` untuk menguji data yang sama pada **Base Model (`qwen2.5:1.5b`)** dan **Fine-Tuned Model (`slang-to-baku`)** menggunakan metrik `BLEU`, `chrF`, `ROUGE-L`, `BERTScore`, serta latensi inferensi GPU.
- [x] Simpan hasil perbandingan 359 sampel ke `results/evaluation_comparison.csv` (0 _error_ inferensi; skor meningkat: `BLEU 10.28 → 43.99`, `chrF 40.42 → 70.68`, `ROUGE-L 37.31 → 72.52`, `BERTScore 75.50 → 88.95`).
- [ ] Susun diagram arsitektur sistem _end-to-end_ dan lengkapi seluruh tangkapan layar pendukung di `docs/assets/`.
- [x] Finalisasi laporan tutorial _step-by-step_ di `docs/laporan_tutorial.md` (termasuk bagian **Troubleshooting / Error Handling** untuk kendala yang ditemui tim selama pengerjaan).
- [x] Pastikan `README.md` diperbarui dengan tautan model, panduan instalasi final, dan nama seluruh anggota tim.

---

## Alur Kerja Tim (Urutan Pengerjaan)

Agar tidak saling menunggu terlalu lama, gunakan alur kerja berikut:

1. **Tahap 1 (Paralel Awal):**
   - **Data Engineer** mengerjakan `01_data_preparation.ipynb` hingga `train/val/test.jsonl` siap.
   - **ML Engineer** menyiapkan template skrip QLoRA di Colab dan memilih _base model_.
   - **Deployment Specialist** menginstal Ollama dan membuat kerangka awal `deployment/app.py` menggunakan _base model_.
   - **Technical Writer & QA** menyiapkan kerangka laporan tutorial dan rancangan skenario evaluasi.
2. **Tahap 2 (Training):**
   - **ML Engineer** melatih model menggunakan dataset final dari Data Engineer, lalu mengunggah `.gguf` ke Hugging Face Hub.
3. **Tahap 3 (Integrasi & Evaluasi):**
   - **Deployment Specialist** memperbarui `deployment/Modelfile` dengan model `.gguf` hasil _fine-tuning_ dari Hugging Face Hub.
   - **Technical Writer & QA** menjalankan evaluasi _before vs after_ pada 359 data uji di Colab, mengekspor CSV, dan melengkapi laporan akhir.

---

## Aturan Git & Kolaborasi

1. **Dilarang keras _push_ file > 100 MB** (`.gguf`, `.safetensors`, `.bin`, folder _checkpoint_). Pastikan file `.gitignore` sudah ada sebelum melakukan `git add`.
2. **Gunakan branch per peran** agar tidak terjadi konflik file:
   - `feat/data-prep` (Data Engineer)
   - `feat/finetuning` (ML Engineer)
   - `feat/deployment` (Deployment Specialist)
   - `feat/evaluation` (Technical Writer & QA)
3. **Format pesan _commit_ yang jelas** (menggunakan konvensi seperti `feat:`, `docs:`, `data:`, `train:`, `deploy:`), contoh:
   - `data: clean stif-indonesia and export jsonl splits`
   - `train: add qlora training notebook and loss curve`
   - `deploy: add ollama modelfile and streamlit ui`
   - `feat: add BERTScore metric to evaluation notebook`
   - `docs: update evaluation metrics with BERTScore (Bab 5) and finalize Bab 7`
