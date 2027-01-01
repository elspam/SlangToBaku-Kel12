# Slang-to-Baku Local LLM

Proyek _fine-tuning_ Large Language Model (LLM) lokal menggunakan **QLoRA** untuk menerjemahkan kalimat bahasa Indonesia tidak baku/gaul (_slang_) menjadi bahasa Indonesia baku dan formal. Seluruh alur berjalan dari persiapan dataset, _fine-tuning_ di Google Colab, kuantisasi ke format GGUF, evaluasi kuantitatif & kualitatif, hingga _deployment_ penuh secara lokal menggunakan **Ollama** dan **Streamlit** tanpa ketergantungan API eksternal.

---

## Gambaran Proyek

- **Tujuan:** Membangun model penerjemah _text-to-text_ berukuran ringan (~986 MB setelah kuantisasi `Q4_K_M`) yang dapat dijalankan pada perangkat laptop standar (CPU, RAM 8 GB) untuk mengubah teks informal media sosial/percakapan menjadi bahasa Indonesia baku.
- **Dataset:** [`haryoaw/stif-indonesia`](https://huggingface.co/datasets/haryoaw/stif-indonesia) yang telah dibersihkan dan diformat ke skema _instruction tuning_ (JSONL) pada `train.jsonl`, `val.jsonl`, dan `test.jsonl` (359 sampel data uji).
- **Base Model:** `Qwen 2.5 1.5B Instruct` (dimuat 4-bit melalui Unsloth saat _training_; `qwen2.5:1.5b` via Ollama saat evaluasi _baseline_).
- **Metode Fine-Tuning:** QLoRA menggunakan Unsloth dan Hugging Face TRL `SFTTrainer` (melalui 3 iterasi hingga titik optimal 2 _epoch_ tanpa _overfitting_).

---

## Arsitektur

```mermaid
flowchart LR
    A["Dataset STIF-Indonesia<br/>(haryoaw/stif-indonesia)"] --> B["01 Data Preparation<br/>Cleaning & Split JSONL"]
    B --> C["02 QLoRA Fine-Tuning<br/>Qwen 2.5 1.5B (Unsloth)"]
    C --> D["Ekspor & Upload GGUF<br/>Q4_K_M (~986 MB)"]
    D --> E["Ollama Inference Server<br/>(slang-to-baku)"]
    E --> F["Streamlit Web UI<br/>(localhost:8501)"]
    E --> G["03 Evaluation<br/>359 Data Uji (Base vs Fine-Tuned)"]
```

1. **Data Preparation:** Mengunduh `stif-indonesia`, EDA, pembersihan teks (_noise_, duplikat, spasi tanda baca), dan ekspor JSONL dengan _system prompt_ seragam.
2. **QLoRA Fine-Tuning:** Melatih adapter LoRA pada `Qwen 2.5 1.5B Instruct` di GPU T4 Google Colab, memantau kurva _training/validation loss_, lalu menyimpan log di `results/training_logs/`.
3. **GGUF Export:** Mengonversi model ke format `.gguf` (`Q4_K_M`, ~986 MB) dan mengunggahnya ke Hugging Face Hub.
4. **Ollama & Streamlit Deployment:** Mendaftarkan model ke server lokal Ollama (`http://localhost:11434/api/chat`) dengan konfigurasi _system prompt_ identik, lalu menghubungkannya ke antarmuka web Streamlit (`http://localhost:8501`).

---

## Hasil Evaluasi (Before vs After)

Pengujian dilakukan pada seluruh **359 sampel** `data/processed/test.jsonl` di Google Colab (GPU T4) dengan parameter dekoding identik (`temperature=0.1`, `top_p=0.9`, `num_predict=128`) dan **0 error inferensi**:

| Model                          |      BLEU |      chrF |   ROUGE-L | BERTScore | Avg Latency GPU (s) |
| :----------------------------- | --------: | --------: | --------: | --------: | ------------------: |
| Qwen 2.5 1.5B (Base)           |     10.28 |     40.42 |     37.31 |     75.50 |               0.292 |
| **slang-to-baku (Fine-Tuned)** | **43.99** | **70.68** | **72.52** | **88.95** |           **0.301** |

- Skor **BLEU** meningkat lebih dari 4× lipat (+33,71 poin), diikuti **chrF** (+30,26), **ROUGE-L** (+35,21), dan **BERTScore** (+13,45).
- Latensi GPU T4 hampir identik (`0,292s` vs `0,301s`), sedangkan inferensi lokal pada CPU laptop (RAM 8 GB) berada di kisaran **~3 detik per kalimat**.
- Rincian per kalimat tersimpan di `results/evaluation_comparison.csv`, serta analisis kualitatif dan _error analysis_ terdokumentasi di `docs/laporan_tutorial.md`.

---

## Struktur Folder

- `data/raw/` — Dataset mentah STIF-Indonesia (opsional, diabaikan oleh `.gitignore`).
- `data/processed/` — Dataset bersih siap latih dalam format JSONL (`train.jsonl`, `val.jsonl`, `test.jsonl`).
- `notebooks/01_data_preparation.ipynb` — Unduh dataset, EDA, _cleaning_, dan ekspor JSONL.
- `notebooks/02_finetuning_qlora.ipynb` — _Training_ QLoRA (Unsloth & TRL `SFTTrainer`), logging _loss_, dan ekspor GGUF.
- `notebooks/03_evaluation.ipynb` — Pengujian _before vs after_ pada 359 data uji (`BLEU`, `chrF`, `ROUGE-L`, `BERTScore`, latensi GPU).
- `deployment/Modelfile` — Konfigurasi Ollama (sumber model GGUF, `SYSTEM` prompt, `temperature 0.1`).
- `deployment/app.py` — Antarmuka Web UI lokal menggunakan **Streamlit**.
- `deployment/requirements.txt` — Daftar dependensi Python untuk menjalankan `app.py` secara lokal.
- `results/training_logs/` — Kurva _training/validation loss_ (`loss_curve.png`) dan konfigurasi _hyperparameter_ (`training_config.json`).
- `results/evaluation_comparison.csv` — Hasil perbandingan lengkap 359 sampel antara _base model_ dan _fine-tuned model_.
- `docs/assets/` — Diagram arsitektur, tangkapan layar Colab, dan tangkapan layar demo CLI/UI (`ui_demo.png`).
- `docs/laporan_tutorial.md` — Dokumentasi tutorial lengkap, evaluasi, _deployment_, hingga kesimpulan & _future work_.

---

## Cara Replikasi

### A. Cara Cepat (Menjalankan Model Jadi Secara Lokal)

Pastikan [Ollama](https://ollama.com/) dan Python sudah terpasang di perangkat lokal.

1. _Clone_ repositori:
   ```bash
   git clone https://github.com/elspam/SlangToBaku-Kel12.git
   cd SlangToBaku-Kel12
   ```
2. Unduh model GGUF dari Hugging Face melalui Ollama:
   ```bash
   ollama pull hf.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf:Q4_K_M
   ```
3. Daftarkan model `slang-to-baku` menggunakan `Modelfile`:
   ```bash
   cd deployment
   ollama create slang-to-baku -f Modelfile
   ```
4. Uji cepat via CLI:
   ```bash
   ollama run slang-to-baku "blm dibales jg sm adminnya, pdhl udh dr kmrn chat"
   ```
   Contoh output: _"Belum dibalas juga dengan adminnya, padahal sudah dari kemarin chat."_
5. Pasang dependensi Python dan jalankan Web UI Streamlit:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
   Buka `http://localhost:8501` di browser.

### B. Replikasi Penuh dari Awal (Pipeline Notebook)

1. Jalankan `notebooks/01_data_preparation.ipynb` di Google Colab untuk mengunduh, membersihkan, dan menghasilkan `train.jsonl`, `val.jsonl`, dan `test.jsonl`.
2. Jalankan `notebooks/02_finetuning_qlora.ipynb` di Google Colab (GPU T4) untuk melatih model dengan QLoRA, menyimpan kurva _loss_, dan mengekspor bobot `.gguf`.
3. Jalankan `notebooks/03_evaluation.ipynb` di Google Colab (GPU T4) untuk menjalankan evaluasi _before vs after_ terhadap 359 data uji dan mengekspor `results/evaluation_comparison.csv`.
4. Lanjutkan ke langkah 3–5 pada bagian **Cara Cepat** di atas untuk menjalankan Ollama dan Streamlit secara lokal.

---

## Demo Antarmuka

![Tampilan Web UI Streamlit Slang-to-Baku](docs/assets/ui_demo.png)

---

## Link Model & Dataset

- **Model GGUF (Hugging Face Hub):** [`Nastraa/qwen2.5-1.5b-slang-baku-gguf`](https://huggingface.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf) (`Q4_K_M`, ~986 MB)
- **Ollama Pull Tag:** `hf.co/Nastraa/qwen2.5-1.5b-slang-baku-gguf:Q4_K_M`
- **Dataset Utama:** [`haryoaw/stif-indonesia`](https://huggingface.co/datasets/haryoaw/stif-indonesia)

---

## Pembagian Tim (Kelompok 12)

| Peran                                   | Nama                             | NIM          | Fokus & Deliverable Utama                                                                                           |
| :-------------------------------------- | :------------------------------- | :----------- | :------------------------------------------------------------------------------------------------------------------ |
| **Data Engineer & Prep Specialist**     | Nurendra Bagaskara               | 103012300108 | `01_data_preparation.ipynb`, `data/processed/*.jsonl`                                                               |
| **ML / Fine-Tuning Engineer**           | Luhung Setyo Pambudi             | 103012330045 | `02_finetuning_qlora.ipynb`, `results/training_logs/`, ekspor GGUF ke Hugging Face                                  |
| **Deployment & Integration Specialist** | Bimantara Ardi Winata            | 103012300282 | `deployment/Modelfile`, `deployment/app.py`, `deployment/requirements.txt`, screenshot CLI/UI                       |
| **Technical Writer & QA Engineer**      | Ajenk Aurellia Kriswantoro Putri | 103012300003 | `03_evaluation.ipynb`, `results/evaluation_comparison.csv`, `docs/assets/`, `docs/laporan_tutorial.md`, `README.md` |
