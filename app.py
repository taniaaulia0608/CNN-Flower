import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

st.set_page_config(page_title="Deteksi Bunga Layu", page_icon="🌺", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_bunga.tflite")
CSV_PATH = os.path.join(BASE_DIR, "data_40000.csv")

@st.cache_resource
def muat_model():
    interp = tf.lite.Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    return interp

@st.cache_data
def muat_csv():
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH)
    if "kondisi_bunga" in df.columns:
        df["_is_layu"] = df["kondisi_bunga"].astype(str).str.lower().str.contains("layu") & ~df["kondisi_bunga"].astype(str).str.lower().str.contains("tidak")
    else:
        df["_is_layu"] = False
    return df

interpreter = muat_model()
in_detail = interpreter.get_input_details()
out_detail = interpreter.get_output_details()
in_shape = in_detail[0]["shape"]
UKURAN = (int(in_shape[1]), int(in_shape[2]))
df = muat_csv()

def prediksi(img):
    im = img.convert("RGB").resize(UKURAN)
    arr = (np.array(im) / 255.0).astype(np.float32)
    arr = np.expand_dims(arr, 0)
    interpreter.set_tensor(in_detail[0]["index"], arr)
    interpreter.invoke()
    hasil = float(interpreter.get_tensor(out_detail[0]["index"])[0][0])
    if hasil >= 0.5:
        return "BUNGA TIDAK LAYU", hasil * 100
    return "BUNGA LAYU", (1 - hasil) * 100

st.title("🌺 Deteksi Bunga Layu vs Tidak Layu")
st.write("Unggah gambar bunga, lalu klik **Analisis Bunga**.")

tab1, tab2 = st.tabs(["🔍 Deteksi Gambar", "📊 Statistik"])

with tab1:
    f = st.file_uploader("Pilih gambar bunga", type=["jpg", "jpeg", "png"])
    if f:
        img = Image.open(f).convert("RGB")
        st.image(img, caption=f.name, use_container_width=True)
        if st.button("Analisis Bunga", type="primary"):
            label, yakin = prediksi(img)
            if label == "BUNGA LAYU":
                st.error(f"### ⚠️ {label} ({yakin:.1f}%)")
            else:
                st.success(f"### ✅ {label} ({yakin:.1f}%)")

with tab2:
    st.subheader("Statistik Dataset 40.000")
    if len(df) > 0:
        jml_layu = int(df["_is_layu"].sum())
        jml_tidak = len(df) - jml_layu
        c1, c2 = st.columns(2)
        c1.metric("Total Baris", f"{len(df):,}")
        c2.metric("Layu / Tidak", f"{jml_layu:,} / {jml_tidak:,}")
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.pie([jml_layu, jml_tidak], labels=["Layu", "Tidak Layu"], autopct="%1.1f%%", colors=["#ef5350", "#66bb6a"])
        st.pyplot(fig)
