from google.colab import drive, files
import os, io, glob, gzip, base64, shutil
import tensorflow as tf

drive.mount('/content/drive', force_remount=True)

# 1. Cari file model & CSV di Drive
model_files = glob.glob('/content/drive/MyDrive/**/*model_bunga*.h5', recursive=True)
csv_files = glob.glob('/content/drive/MyDrive/**/*40000*.csv', recursive=True)

if not model_files or not csv_files:
    raise FileNotFoundError("Model atau data_40000.csv belum ketemu di Google Drive!")

MODEL_PATH = model_files[0]
CSV_PATH = csv_files[0]
print("Model:", MODEL_PATH)
print("CSV  :", CSV_PATH)

# 2. Konversi model ke TFLite (kuantisasi biar ringan)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_bytes = converter.convert()
model_b64 = base64.b64encode(tflite_bytes).decode('utf-8')

# 3. Kompres CSV 40.000 baris ke base64
with open(CSV_PATH, 'rb') as f:
    csv_gz_b64 = base64.b64encode(gzip.compress(f.read())).decode('utf-8')

# 4. Kode Streamlit versi LENGKAP + STATISTIK
kode_app = r'''import os
import io
import gzip
import base64
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Deteksi Bunga Layu - UAS CNN",
    page_icon="🌺",
    layout="wide"
)

UKURAN_GAMBAR = (128, 128)
MODEL_B64 = """__MODEL_B64__"""
CSV_GZ_B64 = """__CSV_GZ_B64__"""

# ================= LOAD MODEL & DATA =================
@st.cache_resource
def muat_model():
    data = base64.b64decode(MODEL_B64)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".tflite")
    tmp.write(data)
    tmp.close()
    interp = tf.lite.Interpreter(model_path=tmp.name)
    interp.allocate_tensors()
    return interp

@st.cache_data
def muat_csv():
    raw = gzip.decompress(base64.b64decode(CSV_GZ_B64))
    df = pd.read_csv(io.BytesIO(raw))
    # Deteksi nama kolom fleksibel
    for col in ["kondisi_bunga", "label", "kondisi"]:
        if col in df.columns:
            df["_kondisi"] = df[col].astype(str)
            break
    else:
        df["_kondisi"] = "tidak_diketahui"

    # Ekstrak jenis bunga dari nama file kalau belum ada kolomnya
    kolom_bunga = next((c for c in ["jenis_bunga", "Jenis_bunga", "nama_bunga"] if c in df.columns), None)
    if kolom_bunga:
        df["_jenis_bunga"] = df[kolom_bunga].astype(str)
    else:
        def tebak_bunga(row):
            teks = " ".join(str(row.get(c, "")) for c in ["nama_file", "lokasi_gambar", "path", "gambar"]).lower()
            daftar = {
                "Rose": ["rose", "mawar"],
                "Marigold": ["marigold"],
                "Jungle geranium": ["jungle", "geranium"],
                "Crown of thorns": ["crown", "thorn"],
                "Bougainvillea": ["bougainvillea", "bugenvil"],
                "Hibiscus": ["hibiscus", "kembang sepatu"],
                "Madagascar periwinkle": ["madagascar", "periwinkle", "tapak dara"],
            }
            for nama, kunci in daftar.items():
                if any(k in teks for k in kunci):
                    return nama
            return "Lainnya"
        df["_jenis_bunga"] = df.apply(tebak_bunga, axis=1)
    return df

interpreter = muat_model()
input_detail = interpreter.get_input_details()
output_detail = interpreter.get_output_details()
df = muat_csv()

# ================= FUNGSI PREDIKSI =================
def prediksi_gambar(pil_img):
    gambar = pil_img.convert("RGB").resize(UKURAN_GAMBAR)
    piksel = (np.array(gambar) / 255.0).astype(np.float32)
    piksel = np.expand_dims(piksel, axis=0)
    interpreter.set_tensor(input_detail[0]["index"], piksel)
    interpreter.invoke()
    hasil = float(interpreter.get_tensor(output_detail[0]["index"])[0][0])

    # Alfabet Keras: layu = 0, tidak_layu = 1
    if hasil >= 0.5:
        return "BUNGA TIDAK LAYU", hasil * 100, (1 - hasil) * 100
    else:
        return "BUNGA LAYU", (1 - hasil) * 100, hasil * 100

# ================= HEADER =================
st.title("🌺 Aplikasi CNN: Analisis Bunga Layu vs Tidak Layu")
st.caption("UAS Algoritma & Pemrograman — Klasifikasi Citra Bunga dengan CNN + Streamlit")

# ================= RINGKASAN STATISTIK ATAS =================
total_data = len(df)
jml_layu = int((df["_kondisi"].str.lower().str.contains("layu") & ~df["_kondisi"].str.lower().str.contains("tidak")).sum())
jml_tidak = int(df["_kondisi"].str.lower().str.contains("tidak").sum())
if jml_layu + jml_tidak == 0:
    vc = df["_kondisi"].value_counts()
    if len(vc) >= 2:
        jml_tidak, jml_layu = int(vc.iloc[0]), int(vc.iloc[1])
    elif len(vc) == 1:
        jml_layu = int(vc.iloc[0])

persen_layu = (jml_layu / total_data * 100) if total_data else 0
persen_tidak = (jml_tidak / total_data * 100) if total_data else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("📦 Total Baris CSV", f"{total_data:,}")
m2.metric("🥀 Bunga Layu", f"{jml_layu:,}", f"{persen_layu:.1f}%")
m3.metric("🌿 Bunga Tidak Layu", f"{jml_tidak:,}", f"{persen_tidak:.1f}%")
m4.metric("🌸 Jenis Bunga", f"{df['_jenis_bunga'].nunique()} jenis")

st.divider()

# ================= TAB UTAMA =================
tab_deteksi, tab_statistik, tab_dataset, tab_model = st.tabs([
    "🔍 Deteksi Gambar",
    "📊 Statistik Dataset",
    "📋 Eksplorasi Data 40.000",
    "🧠 Info Model CNN"
])

# ---------- TAB 1: DETEKSI ----------
with tab_deteksi:
    st.subheader("Uji Prediksi Gambar Bunga")
    mode = st.radio(
        "Pilih metode input:",
        ["Upload 1 / Banyak Gambar", "Ambil dari Kamera"],
        horizontal=True
    )

    if "riwayat" not in st.session_state:
        st.session_state["riwayat"] = []

    if mode == "Upload 1 / Banyak Gambar":
        daftar_file = st.file_uploader(
            "Pilih gambar bunga (bisa lebih dari 1 file)",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=True
        )

        if daftar_file:
            if st.button("🔎 Analisis Semua Gambar", type="primary"):
                for file_gambar in daftar_file:
                    gambar_asli = Image.open(file_gambar).convert("RGB")
                    label, yakin, prob_lawan = prediksi_gambar(gambar_asli)

                    col_img, col_hasil = st.columns([1, 1.3])
                    with col_img:
                        st.image(gambar_asli, caption=file_gambar.name, use_container_width=True)
                    with col_hasil:
                        if label == "BUNGA TIDAK LAYU":
                            st.success(f"### ✅ {label}")
                        else:
                            st.error(f"### ⚠️ {label}")

                        st.write(f"**Keyakinan Model:** {yakin:.1f}%")
                        st.progress(min(int(yakin), 100))

                        st.write("**Perbandingan Probabilitas:**")
                        st.write(f"- 🥀 Layu: {prob_lawan if label == 'BUNGA TIDAK LAYU' else yakin:.1f}%")
                        st.write(f"- 🌿 Tidak Layu: {prob_lawan if label == 'BUNGA LAYU' else yakin:.1f}%")

                        st.caption(
                            f"Ukuran asli: {gambar_asli.size[0]} x {gambar_asli.size[1]} px | "
                            f"Diresize ke: {UKURAN_GAMBAR[0]} x {UKURAN_GAMBAR[1]} px"
                        )

                    st.session_state["riwayat"].append({
                        "Nama File": file_gambar.name,
                        "Hasil": label,
                        "Keyakinan (%)": round(yakin, 1),
                        "Dimensi": f"{gambar_asli.size[0]}x{gambar_asli.size[1]}"
                    })
                    st.divider()
    else:
        foto_kamera = st.camera_input("Ambil foto bunga dengan kamera")
        if foto_kamera is not None:
            gambar_asli = Image.open(foto_kamera).convert("RGB")
            col_img, col_hasil = st.columns([1, 1.3])
            with col_img:
                st.image(gambar_asli, caption="Foto Kamera", use_container_width=True)
            with col_hasil:
                if st.button("🔎 Analisis Foto Kamera", type="primary"):
                    label, yakin, prob_lawan = prediksi_gambar(gambar_asli)
                    if label == "BUNGA TIDAK LAYU":
                        st.success(f"### ✅ {label}")
                    else:
                        st.error(f"### ⚠️ {label}")
                    st.metric("Keyakinan Model", f"{yakin:.1f}%")
                    st.progress(min(int(yakin), 100))

    if st.session_state["riwayat"]:
        st.subheader("🕘 Riwayat Prediksi Sesi Ini")
        tabel_riwayat = pd.DataFrame(st.session_state["riwayat"])
        st.dataframe(tabel_riwayat, use_container_width=True)
        csv_riwayat = tabel_riwayat.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Riwayat Prediksi (CSV)",
            data=csv_riwayat,
            file_name="riwayat_prediksi_bunga.csv",
            mime="text/csv"
        )
        if st.button("🗑️ Bersihkan Riwayat"):
            st.session_state["riwayat"] = []
            st.rerun()

# ---------- TAB 2: STATISTIK ----------
with tab_statistik:
    st.subheader("📊 Statistik & Visualisasi Dataset")

    c1, c2 = st.columns(2)

    with c1:
        st.write("**1. Distribusi Kondisi Bunga (Layu vs Tidak Layu)**")
        hitung_kondisi = df["_kondisi"].value_counts().rename_axis("Kondisi").reset_index(name="Jumlah")
        st.bar_chart(hitung_kondisi.set_index("Kondisi"))
        st.dataframe(hitung_kondisi, use_container_width=True)

    with c2:
        st.write("**2. Distribusi Jenis Bunga**")
        hitung_bunga = df["_jenis_bunga"].value_counts().rename_axis("Jenis Bunga").reset_index(name="Jumlah")
        st.bar_chart(hitung_bunga.set_index("Jenis Bunga"))
        st.dataframe(hitung_bunga, use_container_width=True)

    st.divider()

    c3, c4 = st.columns(2)
    with c3:
        if "variasi_gambar" in df.columns:
            st.write("**3. Distribusi Variasi / Augmentasi Gambar**")
            hitung_var = df["variasi_gambar"].value_counts().rename_axis("Variasi").reset_index(name="Jumlah")
            st.bar_chart(hitung_var.set_index("Variasi"))
            st.dataframe(hitung_var, use_container_width=True)
        else:
            st.info("Kolom `variasi_gambar` tidak ada di CSV ini.")

    with c4:
        if "skor_segar" in df.columns:
            st.write("**4. Distribusi Skor Kesegaran (Warna Gambar)**")
            hist, bin_edges = np.histogram(df["skor_segar"].dropna(), bins=20)
            df_hist = pd.DataFrame({
                "Rentang Skor": [f"{bin_edges[i]:.2f} - {bin_edges[i+1]:.2f}" for i in range(len(hist))],
                "Jumlah": hist
            })
            st.bar_chart(df_hist.set_index("Rentang Skor"))
            st.write("Ringkasan statistik skor kesegaran:")
            st.dataframe(df["skor_segar"].describe().to_frame().T, use_container_width=True)
        else:
            st.info("Kolom `skor_segar` tidak ada di CSV ini.")

    st.divider()
    st.write("**5. Tabel Silang: Jenis Bunga vs Kondisi**")
    silang = pd.crosstab(df["_jenis_bunga"], df["_kondisi"])
    st.dataframe(silang, use_container_width=True)
    st.bar_chart(silang)

# ---------- TAB 3: EKSPLORASI DATASET ----------
with tab_dataset:
    st.subheader("📋 Jelajahi 40.000 Baris Dataset")

    f1, f2, f3 = st.columns(3)
    with f1:
        pilih_kondisi = st.selectbox("Filter Kondisi:", ["Semua"] + sorted(df["_kondisi"].unique().tolist()))
    with f2:
        pilih_bunga = st.selectbox("Filter Jenis Bunga:", ["Semua"] + sorted(df["_jenis_bunga"].unique().tolist()))
    with f3:
        cari_teks = st.text_input("Cari nama file / teks:")

    data_tampil = df.copy()
    if pilih_kondisi != "Semua":
        data_tampil = data_tampil[data_tampil["_kondisi"] == pilih_kondisi]
    if pilih_bunga != "Semua":
        data_tampil = data_tampil[data_tampil["_jenis_bunga"] == pilih_bunga]
    if cari_teks:
        mask = data_tampil.astype(str).apply(lambda r: cari_teks.lower() in " ".join(r).lower(), axis=1)
        data_tampil = data_tampil[mask]

    st.write(f"Menampilkan **{len(data_tampil):,}** baris dari total **{len(df):,}** baris.")

    jumlah_tampil = st.slider("Jumlah baris yang ditampilkan di tabel:", 10, 200, 30)
    st.dataframe(data_tampil.head(jumlah_tampil), use_container_width=True)

    csv_filter = data_tampil.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh Hasil Filter (CSV)",
        data=csv_filter,
        file_name="dataset_bunga_terfilter.csv",
        mime="text/csv"
    )

# ---------- TAB 4: INFO MODEL ----------
with tab_model:
    st.subheader("🧠 Informasi Model CNN")
    st.write("""
    Aplikasi ini menggunakan **Convolutional Neural Network (CNN)** untuk mengklasifikasikan citra bunga menjadi dua kelas:
    - **Bunga Layu** (`layu`)
    - **Bunga Tidak Layu** (`tidak_layu`)

    **Detail Teknis:**
    - **Ukuran Input:** 128 x 128 piksel (RGB)
    - **Arsitektur:** 3 layer Conv2D (32, 64, 128 filter) + MaxPooling2D + Flatten + Dense(128) + Dropout(0.3) + Dense(1, sigmoid)
    - **Optimizer:** Adam
    - **Loss Function:** Binary Crossentropy
    - **Format Deployment:** TensorFlow Lite (TFLite) terkuantisasi agar ringan saat dijalankan di Streamlit
    - **Dataset:** 4.319 gambar asli yang diperluas menjadi 40.000 baris data latih (dengan variasi augmentasi)
    """)

    in_shape = input_detail[0]["shape"]
    st.code(f"""
Input Shape  : {in_shape}
Input Dtype  : {input_detail[0]['dtype']}
Output Shape : {output_detail[0]['shape']}
Output Dtype : {output_detail[0]['dtype']}
Jumlah Baris CSV Tertanam : {len(df):,}
    """)
'''

kode_final = kode_app.replace("__MODEL_B64__", model_b64).replace("__CSV_GZ_B64__", csv_gz_b64)

with open('/content/app.py', 'w', encoding='utf-8') as f:
    f.write(kode_final)

with open('/content/requirements.txt', 'w') as f:
    f.write("streamlit\ntensorflow-cpu\npillow\npandas\nnumpy\n")

# Simpan langsung ke Drive folder UAS_Bunga_Layu
folder_drive = '/content/drive/MyDrive/UAS_Bunga_Layu'
os.makedirs(folder_drive, exist_ok=True)
shutil.copy('/content/app.py', os.path.join(folder_drive, 'app.py'))
shutil.copy('/content/requirements.txt', os.path.join(folder_drive, 'requirements.txt'))

ukuran_mb = os.path.getsize('/content/app.py') / (1024 * 1024)
print(f"✅ SELESAI! app.py versi baru berukuran {ukuran_mb:.2f} MB")
!ls -lh /content/drive/MyDrive/UAS_Bunga_Layu

# Unduh ke laptop
files.download('/content/app.py')
files.download('/content/requirements.txt')
