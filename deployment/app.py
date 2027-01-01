# Kode Web UI lokal sederhana (Streamlit atau Gradio)
# Hubungkan ke model Ollama lokal (misal: slang-to-baku) untuk demo konversi kalimat slang -> baku.

# TODO: Pilih framework UI (Streamlit atau Gradio)
# TODO: Implementasikan input teks slang, pemanggilan API Ollama lokal, dan tampilan output bahasa baku

import time
import requests
import streamlit as st

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "slang-to-baku"

st.set_page_config(
    page_title="Slang-to-Baku Translator",
    page_icon="📝",
    layout="centered",
)

st.title("📝 Penerjemah Bahasa Gaul ke Baku")
st.caption("Model: Qwen 2.5 1.5B Fine-Tuned (QLoRA 2 Epoch, GGUF Q4_K_M) via Ollama Lokal")

# Contoh kalimat cepat di sidebar
with st.sidebar:
    st.header("Contoh Kalimat Slang")
    examples = [
        "blm dibales jg sm adminnya, pdhl udh dr kmrn chat",
        "gan barangnya msh ready ga? bs kirim skrg?",
        "jgn lupa bawa payung guys, mendung bgt diluar",
        "matiin notif yg itu. kmrn jg sampah bgt notif gua isinya gojek.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["input_text"] = ex

user_input = st.text_area(
    "Masukkan kalimat bahasa gaul / tidak baku:",
    key="input_text",
    placeholder="Contoh: blm dibales jg sm adminnya, pdhl udh dr kmrn chat",
    height=120,
)

if st.button("Terjemahkan", type="primary", use_container_width=True):
    if not user_input.strip():
        st.warning("Masukkan kalimat terlebih dahulu.")
    else:
        with st.spinner("Sedang menerjemahkan secara lokal..."):
            start_time = time.perf_counter()
            try:
                response = requests.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL_NAME,
                        "messages": [{"role": "user", "content": user_input.strip()}],
                        "stream": False,
                    },
                    timeout=60,
                )
                response.raise_for_status()
                elapsed = time.perf_counter() - start_time
                hasil = response.json()["message"]["content"].strip()

                st.subheader("Hasil Bahasa Baku:")
                st.success(hasil)
                st.caption(f"Waktu inferensi lokal: {elapsed:.2f} detik")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Gagal terhubung ke Ollama (`localhost:11434`). "
                    "Pastikan aplikasi Ollama sudah berjalan di background."
                )
            except requests.exceptions.HTTPError:
                st.error(
                    f"Model `{MODEL_NAME}` tidak ditemukan di Ollama. "
                    "Jalankan `ollama create slang-to-baku -f Modelfile` terlebih dahulu."
                )
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

                