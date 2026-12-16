import os
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Deteksi Bunga Layu", page_icon="🌺")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_bunga.tflite")

@st.cache_resource
def muat_model():
    interp = tf.lite.Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    return interp

interpreter = muat_model()
in_detail = interpreter.get_input_details()
out_detail = interpreter.get_output_details()
in_shape = in_detail[0]["shape"]
UKURAN = (int(in_shape[1]), int(in_shape[2]))

st.title("🌺 Deteksi Bunga Layu")
f = st.file_uploader("Pilih gambar bunga", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    st.image(img, use_container_width=True)
    if st.button("Analisis"):
        im = img.resize(UKURAN)
        arr = (np.array(im) / 255.0).astype(np.float32)
        arr = np.expand_dims(arr, 0)
        interpreter.set_tensor(in_detail[0]["index"], arr)
        interpreter.invoke()
        hasil = float(interpreter.get_tensor(out_detail[0]["index"])[0][0])
        if hasil >= 0.5:
            st.success(f"✅ BUNGA TIDAK LAYU ({hasil*100:.1f}%)")
        else:
            st.error(f"⚠️ BUNGA LAYU ({(1-hasil)*100:.1f}%)")
