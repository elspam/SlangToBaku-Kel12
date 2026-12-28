<!-- Gambaran proyek, arsitektur, cara replikasi, link model, & pembagian tim -->

# Slang-to-Baku Local LLM

Proyek fine-tuning Large Language Model (LLM) lokal menggunakan QLoRA untuk mengubah kalimat bahasa Indonesia non-baku / slang menjadi bahasa Indonesia baku.

## Gambaran Proyek
<!-- Deskripsi singkat tujuan proyek dan dataset STIF-Indonesia yang digunakan -->

## Arsitektur
<!-- Penjelasan alur: Data Preparation -> QLoRA Fine-tuning -> GGUF Export -> Ollama + Local Web UI -->

## Struktur Folder
- `data/raw/` — Dataset mentah STIF-Indonesia (opsional/di-gitignore)
- `data/processed/` — Dataset bersih siap latih (`train.jsonl`, `val.jsonl`, `test.jsonl`)
- `notebooks/01_data_preparation.ipynb` — Download dataset, EDA singkat, cleaning, & format JSONL
- `notebooks/02_finetuning_qlora.ipynb` — Training QLoRA (Unsloth/HF), logging loss, & ekspor GGUF
- `notebooks/03_evaluation.ipynb` — Pengujian before vs after (base model vs fine-tuned)
- `deployment/Modelfile` — Konfigurasi Ollama (path GGUF, system prompt, temperature)
- `deployment/app.py` — Kode Web UI lokal sederhana (Streamlit atau Gradio)
- `deployment/requirements.txt` — Daftar library Python untuk menjalankan UI lokal
- `results/training_logs/` — Grafik kurva training loss & log konfigurasi hyperparameter
- `results/evaluation_comparison.csv` — Tabel perbandingan output kalimat sebelum & sesudah fine-tuning
- `docs/assets/` — Gambar arsitektur sistem, screenshot Colab, & screenshot demo UI
- `docs/laporan_tutorial.md` — Draf dokumentasi tutorial lengkap

## Cara Replikasi
1. Jalankan `notebooks/01_data_preparation.ipynb` untuk menyiapkan dataset.
2. Jalankan `notebooks/02_finetuning_qlora.ipynb` untuk melatih model dan ekspor ke GGUF.
3. Jalankan `notebooks/03_evaluation.ipynb` untuk mengevaluasi model.
4. Buat model Ollama dengan `ollama create slang-to-baku -f deployment/Modelfile` dan jalankan `deployment/app.py`.

## Link Model
<!-- Cantumkan link Hugging Face / Google Drive untuk bobot GGUF atau adapter LoRA -->

## Pembagian Tim (Kelompok 12)
<!-- Isi nama anggota kelompok dan pembagian tugas masing-masing -->
