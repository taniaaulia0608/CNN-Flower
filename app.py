import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown

# =====================================
# 1. KONFIGURASI HALAMAN
# =====================================
st.set_page_config(
    page_title="Deteksi Bunga Layu",
    page_icon="🥀",
    layout="centered"
)

# =====================================
# 2. LOAD MODEL DARI GOOGLE DRIVE
# =====================================
@st.cache_resource(show_spinner="Memuat model AI...")
def load_model():
    # GANTI DENGAN ID FILE MODEL DI GOOGLE DRIVE TEMANMU
    file_id = "https://drive.google.com/drive/folders/1VXoS32iK9UyVQbwAbPwkKa77bKCH7FNg?usp=drive_link"
    output = "model_bunga.tflite"

    if not os.path.exists(output):
        url = f"https://drive.google.com/uc?id={https://drive.google.com/drive/folders/1VXoS32iK9UyVQbwAbPwkKa77bKCH7FNg?usp=drive_link}"
        gdown.download(url, output, quiet=False)

    interpreter = tf.lite.Interpreter(model_path=output)
    interpreter.allocate_tensors()
    return interpreter

try:
    interpreter = load_model()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# =====================================
# 3. FUNGSI PREPROCESSING & PREDIKSI
# =====================================
def preprocessing_gambar(image):
    tinggi = int(input_details["shape"][1])
    lebar = int(input_details["shape"][2])
    channel = int(input_details["shape"][3])

    image = image.resize((lebar, tinggi))

    if channel == 1:
        image = image.convert("L")
        array = np.array(image, dtype=np.float32)
        array = np.expand_dims(array, axis=-1)
    else:
        image = image.convert("RGB")
        array = np.array(image, dtype=np.float32)

    array = array / 255.0

    if input_details["dtype"] in (np.uint8, np.int8):
        scale, zero_point = input_details["quantization"]
        array = array / scale + zero_point
        batas = np.iinfo(input_details["dtype"])
        array = np.clip(array, batas.min, batas.max)

    array = array.astype(input_details["dtype"])
    return np.expand_dims(array, axis=0)

def prediksi_gambar(image):
    array = preprocessing_gambar(image)
    interpreter.set_tensor(input_details["index"], array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details["index"])

    if output_details["dtype"] in (np.uint8, np.int8):
        scale, zero_point = output_details["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale

    output = output[0]
    index = int(np.argmax(output))
    confidence = float(output[index] * 100)
    return index, confidence

# =====================================
# 4. LABEL KELAS
# =====================================
# GANTI SESUAI URUTAN KELAS SAAT TRAINING TEMANMU
class_names = ["Bunga Layu", "Bunga Segar"]

# =====================================
# 5. TAMPILAN UTAMA
# =====================================
st.title("🥀 Deteksi Bunga Layu vs Segar")
st.write("Unggah foto bunga untuk mengetahui kondisinya.")

uploaded_file = st.file_uploader(
    "Pilih gambar bunga...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Gambar yang diunggah", use_container_width=True)

        if st.button("🔍 PROSES DETEKSI", use_container_width=True, type="primary"):
            with st.spinner("Menganalisis gambar..."):
                index, confidence = prediksi_gambar(image)
                label = class_names[index]

                st.success(f"✅ Hasil: **{label}**")
                st.progress(min(100, max(0, int(confidence))))
                st.caption(f"Skor Keyakinan: {confidence:.2f}%")

                if confidence < 70:
                    st.warning("Prediksi kurang meyakinkan. Silakan coba foto lain.")
    except Exception as e:
        st.error(f"Gambar gagal diproses: {e}")
