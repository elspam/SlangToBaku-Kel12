# Penerjemah Bahasa Gaul/Slang ke Bahasa Indonesia Baku (Local LLM Fine-Tuning)

Proyek kelompok **Fine-Tuning Local LLM** untuk kasus _Text-to-Text Domain Khusus_: menerjemahkan kalimat berbahasa gaul/slang Indonesia menjadi bahasa Indonesia yang baku dan formal. Proyek ini mencakup persiapan dataset kustom, fine-tuning menggunakan QLoRA, konversi ke format GGUF, deployment lokal menggunakan Ollama + Web UI, serta dokumentasi tutorial _step-by-step_.

- **Dataset Utama:** [haryoaw/stif-indonesia](https://huggingface.co/datasets/haryoaw/stif-indonesia)
- **Base Model:** `[Isi setelah diputuskan, misal: Qwen2.5-1.5B-Instruct / Llama-3.2-3B-Instruct]`
- **Link Model Hasil Fine-Tuning (GGUF/Adapter):** `[Isi link Hugging Face Hub setelah training selesai]`

---

## Struktur Folder & Tugas Tiap File

Setiap file di repositori ini memiliki peran dan penanggung jawab masing-masing. Pastikan mengerjakan dan melakukan _commit_ hanya pada file sesuai peran agar riwayat kontribusi tim di Git tercatat rapi.

| Path File / Folder                    | Isi & Aktivitas yang Harus Dikerjakan                                                                                                                                                                   | Penanggung Jawab          |
| :------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------ |
| `data/raw/`                           | Tempat opsional menyimpan salinan CSV mentah dari Hugging Face _(diabaikan oleh `.gitignore` agar repo tetap ringan)_.                                                                                  | Data Engineer             |
| `data/processed/`                     | Menyimpan dataset hasil _cleaning_ yang sudah diformat ke instruksi JSONL (`train.jsonl`, `val.jsonl`, `test.jsonl`).                                                                                   | Data Engineer             |
| `notebooks/01_data_preparation.ipynb` | Notebook Colab untuk mengunduh dataset `stif-indonesia`, EDA singkat (jumlah baris, panjang karakter/token, cek duplikat & _noise_), _cleaning_, dan ekspor JSONL.                                      | Data Engineer             |
| `notebooks/02_finetuning_qlora.ipynb` | Notebook Colab untuk memuat dataset JSONL, mengatur _hyperparameter_ QLoRA (`r`, `lora_alpha`, `lr`, `epoch`), menjalankan training, memantau kurva _loss_, menyimpan adapter, dan konversi ke `.gguf`. | ML / Fine-Tuning Engineer |
| `results/training_logs/`              | Menyimpan bukti visual kurva _training/validation loss_ (`.png`) dan file ringkasan _hyperparameter_ (`.json`/`.csv`) untuk dilampirkan di laporan.                                                     | ML / Fine-Tuning Engineer |
| `deployment/Modelfile`                | File konfigurasi untuk mendaftarkan model `.gguf` ke Ollama (berisi path file model, `SYSTEM` prompt, dan parameter inferensi seperti `temperature`).                                                   | Deployment Specialist     |
| `deployment/app.py`                   | Kode antarmuka Web UI lokal sederhana (Streamlit atau Gradio) yang terhubung ke API lokal Ollama untuk demo langsung.                                                                                   | Deployment Specialist     |
| `deployment/requirements.txt`         | Daftar seluruh library Python beserta versinya yang dibutuhkan untuk menjalankan `app.py` di perangkat lokal.                                                                                           | Deployment Specialist     |
| `notebooks/03_evaluation.ipynb`       | Skrip pengujian perbandingan _before vs after_ (respons _base model_ vs _fine-tuned model_) menggunakan data uji (`test.jsonl`) yang tidak dipakai saat training.                                       | Technical Writer & QA     |
| `results/evaluation_comparison.csv`   | Tabel hasil uji perbandingan input slang, output _base model_, output _fine-tuned model_, dan catatan evaluasi kualitas terjemahan.                                                                     | Technical Writer & QA     |
| `docs/assets/`                        | Menyimpan seluruh gambar untuk laporan: diagram arsitektur sistem, tangkapan layar Colab, kurva _loss_, dan tangkapan layar demo UI.                                                                    | Technical Writer & QA     |
| `docs/laporan_tutorial.md`            | Draf laporan utama berbentuk tutorial replikasi _step-by-step_ (bisa juga jadi sumber sebelum dipindah ke Word/PDF).                                                                                    | Technical Writer & QA     |
| `.gitignore`                          | Daftar pola file yang dilarang masuk Git (bobot model `.gguf`/`.safetensors`, _checkpoint_, cache Python).                                                                                              | Semua Anggota             |
| `README.md`                           | Panduan utama repositori, pembagian peran, instruksi kerja tim, dan cara replikasi proyek.                                                                                                              | Technical Writer & QA     |

---

## Pembagian Peran & Instruksi Kerja (Role-Based)

### 1. Data Engineer & Prep Specialist

- **Nama Anggota:** `[Isi Nama]` | **NIM:** `[Isi NIM]`
- **Fokus:** Memastikan dataset bersih, bebas duplikat/noise, dan siap langsung dilahap oleh proses training.

**Checklist Tugas:**

- [x] Buka Google Colab dan unduh `haryoaw/stif-indonesia` menggunakan library `datasets`.
- [x] Lakukan analisis data singkat (EDA): catat jumlah data per _split_, distribusi panjang kalimat, dan temuan _noise_ (misalnya duplikat, spasi berlebih sebelum tanda baca, atau _placeholder_ khusus).
- [x] Bersihkan teks informal dan formal tanpa merusak makna kalimat.
- [x] Konversi seluruh data ke format _instruction tuning_ (JSONL) dengan instruksi/system prompt yang seragam (contoh: _"Ubah kalimat bahasa gaul berikut menjadi bahasa Indonesia yang baku dan formal."_).
- [x] Simpan hasil akhir ke `data/processed/train.jsonl`, `val.jsonl`, dan `test.jsonl`.
- [x] Rapikan notebook di `notebooks/01_data_preparation.ipynb` lalu _push_ ke GitHub, dan serahkan catatan hasil EDA ke Technical Writer.

---

### 2. ML / Fine-Tuning Engineer

- **Nama Anggota:** Luhung Setyo Pambudi | **NIM:** `[Isi NIM]`
- **Fokus:** Melatih model dengan QLoRA hingga _loss_ menurun logis dan mengekspor model agar bisa dijalankan secara lokal.

**Checklist Tugas:**

- [x] Tentukan _base model_ yang efisien untuk GPU gratis Colab (`Qwen 2.5 1.5B Instruct` via Unsloth 4-bit).
- [x] Bangun pipeline fine-tuning QLoRA di `notebooks/02_finetuning_qlora.ipynb` (menggunakan Unsloth & Hugging Face TRL `SFTTrainer`) dengan input dari `data/processed/`.
- [x] Dokumentasikan pemilihan _hyperparameter_ (LoRA `r`, `lora_alpha`, `target_modules`, `learning_rate`, `batch_size`, `epochs`).
- [x] Pantau proses training, pastikan _training loss_ dan _validation loss_ menurun wajar (melalui 3 iterasi hingga titik optimal 2 epoch tanpa _overfitting_).
- [x] Simpan grafik kurva _loss_ dan log training ke `results/training_logs/` (`loss_curve.png` dan `training_config.json`).
- [x] Lakukan kuantisasi/ekspor model ke format `.gguf` (`Q4_K_M`, 986 MB) dan unggah ke **Hugging Face Hub**: [`Nastraa/qwen2.5-1.5b-slang-baku-gguf`](https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf).
- [x] Bagikan link file `.gguf` beserta _system prompt_ resmi ke Deployment Specialist dan QA Engineer.

### 3. Deployment & Integration Specialist

- **Nama Anggota:** `[Isi Nama]` | **NIM:** `[Isi NIM]`
- **Fokus:** Membuat model hasil fine-tuning dapat dijalankan secara lokal dan responsif melalui antarmuka demo.

**Checklist Tugas:**

- [ ] Unduh file `.gguf` dari Hugging Face Hub yang disediakan oleh ML Engineer.
- [ ] Buat `deployment/Modelfile` dengan _system prompt_ yang **sama persis** dengan yang digunakan saat fine-tuning.
- [ ] Daftarkan model ke Ollama (`ollama create slang-to-baku -f deployment/Modelfile`) dan uji via CLI.
- [ ] Bangun Web UI sederhana di `deployment/app.py` (menggunakan Streamlit atau Gradio) agar pengguna bisa mengetik kalimat slang dan melihat terjemahan bakunya secara langsung.
- [ ] Catat semua dependensi di `deployment/requirements.txt` dan pastikan aplikasi bisa dijalankan ulang dari awal tanpa eror.
- [ ] Ambil tangkapan layar tampilan CLI dan Web UI untuk diserahkan ke `docs/assets/`.

---

### 4. Technical Writer & QA Engineer

- **Nama Anggota:** `[Isi Nama]` | **NIM:** `[Isi NIM]`
- **Fokus:** Membuktikan peningkatan performa _before vs after_ dan menyusun laporan tutorial yang mudah direplikasi.

**Checklist Tugas:**

- [ ] Siapkan daftar minimal 15–20 kalimat uji slang yang bervariasi (diambil dari `test.jsonl` dan kasus nyata sehari-hari).
- [ ] Buat `notebooks/03_evaluation.ipynb` untuk menguji kalimat yang sama pada **Base Model (sebelum fine-tuning)** dan **Fine-Tuned Model (sesudah fine-tuning)**.
- [ ] Simpan hasil perbandingan ke `results/evaluation_comparison.csv` beserta analisis singkat peningkatannya.
- [ ] Susun diagram arsitektur sistem end-to-end dan simpan seluruh tangkapan layar di `docs/assets/`.
- [ ] Tulis laporan tutorial _step-by-step_ (dari instalasi, persiapan data, fine-tuning, deployment, hingga pengujian) lengkap dengan bagian **Troubleshooting / Error Handling** untuk eror yang ditemui tim selama pengerjaan.
- [ ] Pastikan `README.md` ter-update dengan link model, cara instalasi final, dan nama seluruh anggota tim.

---

## Alur Kerja Tim (Urutan Pengerjaan)

Agar tidak saling menunggu terlalu lama, gunakan alur kerja berikut:

1. **Tahap 1 (Paralel Awal):**
   - **Data Engineer** langsung mengerjakan `01_data_preparation.ipynb` hingga `train/val/test.jsonl` siap.
   - **ML Engineer** menyiapkan template skrip QLoRA di Colab dan memilih _base model_.
   - **Deployment Specialist** menginstal Ollama dan membuat kerangka awal `app.py` menggunakan _base model_ dulu.
   - **Technical Writer & QA** menyiapkan kerangka laporan tutorial dan daftar kalimat uji _before_ pada _base model_.
2. **Tahap 2 (Training):**
   - **ML Engineer** melatih model menggunakan dataset final dari Data Engineer, lalu mengunggah `.gguf` ke Hugging Face Hub.
3. **Tahap 3 (Integrasi & Evaluasi):**
   - **Deployment Specialist** mengganti _base model_ di `Modelfile` dengan model `.gguf` hasil fine-tuning.
   - **Technical Writer & QA** menjalankan pengujian _after_ pada model hasil fine-tuning dan melengkapi laporan akhir.

---

## Aturan Git & Kolaborasi

1. **Dilarang keras push file > 100 MB** (`.gguf`, `.safetensors`, `.bin`, folder checkpoint). Pastikan file `.gitignore` sudah ada sebelum melakukan `git add`.
2. **Gunakan branch per peran** agar tidak terjadi konflik file:
   - `feat/data-prep` (Data Engineer)
   - `feat/finetuning` (ML Engineer)
   - `feat/deployment` (Deployment Specialist)
   - `docs/qa-report` (Technical Writer & QA)
3. **Format pesan commit yang jelas**, contoh:
   - `data: clean stif-indonesia and export jsonl splits`
   - `train: add qlora training notebook and loss curve`
   - `deploy: add ollama modelfile and streamlit ui`
   - `docs: add before-after evaluation table and tutorial`
