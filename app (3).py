import os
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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model_bunga.tflite"),
    "model_bunga.tflite",
    os.path.join(BASE_DIR, "model_bunga.h5"),
    "model_bunga.h5",
]

CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "data_40000.csv"),
    "data_40000.csv",
]

def cari_file(daftar):
    for p in daftar:
        if os.path.exists(p):
            return p
    return None

@st.cache_resource
def muat_model():
    path = cari_file(MODEL_CANDIDATES)
    if path is None:
        st.error("File model_bunga.tflite tidak ditemukan di repo GitHub.")
        st.stop()
    if path.endswith(".tflite"):
        interp = tf.lite.Interpreter(model_path=path)
        interp.allocate_tensors()
        return {"tipe": "tflite", "obj": interp}
    else:
        m = tf.keras.models.load_model(path, compile=False)
        return {"tipe": "keras", "obj": m}

@st.cache_data
def muat_csv():
    path = cari_file(CSV_CANDIDATES)
    if path is None:
        return pd.DataFrame()
    df = pd.read_csv(path)

    for col in ["kondisi_bunga", "label", "kondisi"]:
        if col in df.columns:
            df["_kondisi"] = df[col].astype(str)
            break
    else:
        df["_kondisi"] = "tidak_diketahui"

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

model_bundle = muat_model()
df = muat_csv()

def prediksi_gambar(pil_img):
    gambar = pil_img.convert("RGB").resize(UKURAN_GAMBAR)
    piksel = (np.array(gambar) / 255.0).astype(np.float32)
    piksel = np.expand_dims(piksel, axis=0)

    if model_bundle["tipe"] == "tflite":
        interp = model_bundle["obj"]
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        interp.set_tensor(in_det["index"], piksel)
        interp.invoke()
        hasil = float(interp.get_tensor(out_det["index"])[0][0])
    else:
        m = model_bundle["obj"]
        hasil = float(m.predict(piksel, verbose=0)[0][0])

    # Keras: 'layu' = 0, 'tidak_layu' = 1
    if hasil >= 0.5:
        return "BUNGA TIDAK LAYU", hasil * 100, (1 - hasil) * 100
    else:
        return "BUNGA LAYU", (1 - hasil) * 100, hasil * 100

st.title("🌺 Aplikasi CNN: Analisis Bunga Layu vs Tidak Layu")
st.caption("UAS Algoritma & Pemrograman — Klasifikasi Citra Bunga dengan CNN + Streamlit")

if len(df) > 0:
    total_data = len(df)
    kondisi_lower = df["_kondisi"].str.lower()
    jml_layu = int((kondisi_lower.str.contains("layu") & ~kondisi_lower.str.contains("tidak")).sum())
    jml_tidak = int(kondisi_lower.str.contains("tidak").sum())
    persen_layu = (jml_layu / total_data * 100) if total_data else 0
    persen_tidak = (jml_tidak / total_data * 100) if total_data else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📦 Total Baris CSV", f"{total_data:,}")
    m2.metric("🥀 Bunga Layu", f"{jml_layu:,}", f"{persen_layu:.1f}%")
    m3.metric("🌿 Bunga Tidak Layu", f"{jml_tidak:,}", f"{persen_tidak:.1f}%")
    m4.metric("🌸 Jenis Bunga", f"{df['_jenis_bunga'].nunique()} jenis")
else:
    st.warning("data_40000.csv belum terbaca di repo.")

st.divider()

tab_deteksi, tab_statistik, tab_dataset, tab_model = st.tabs([
    "🔍 Deteksi Gambar",
    "📊 Statistik Dataset",
    "📋 Eksplorasi Data 40.000",
    "🧠 Info Model CNN"
])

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

        if daftar_file and st.button("🔎 Analisis Semua Gambar", type="primary"):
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
                    st.write(f"- 🥀 Layu: {prob_lawan if label == 'BUNGA TIDAK LAYU' else yakin:.1f}%")
                    st.write(f"- 🌿 Tidak Layu: {prob_lawan if label == 'BUNGA LAYU' else yakin:.1f}%")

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
                    label, yakin, _ = prediksi_gambar(gambar_asli)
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
        st.download_button(
            "⬇️ Unduh Riwayat Prediksi (CSV)",
            data=tabel_riwayat.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_bunga.csv",
            mime="text/csv"
        )
        if st.button("🗑️ Bersihkan Riwayat"):
            st.session_state["riwayat"] = []
            st.rerun()

with tab_statistik:
    st.subheader("📊 Statistik & Visualisasi Dataset")
    if len(df) > 0:
        c1, c2 = st.columns(2)
        with c1:
            st.write("**1. Distribusi Kondisi Bunga**")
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
                st.write("**3. Variasi / Augmentasi Gambar**")
                hitung_var = df["variasi_gambar"].value_counts().rename_axis("Variasi").reset_index(name="Jumlah")
                st.bar_chart(hitung_var.set_index("Variasi"))
                st.dataframe(hitung_var, use_container_width=True)
        with c4:
            if "skor_segar" in df.columns:
                st.write("**4. Distribusi Skor Kesegaran**")
                hist, bin_edges = np.histogram(df["skor_segar"].dropna(), bins=20)
                df_hist = pd.DataFrame({
                    "Rentang": [f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}" for i in range(len(hist))],
                    "Jumlah": hist
                })
                st.bar_chart(df_hist.set_index("Rentang"))
                st.dataframe(df["skor_segar"].describe().to_frame().T, use_container_width=True)

        st.divider()
        st.write("**5. Tabel Silang: Jenis Bunga vs Kondisi**")
        silang = pd.crosstab(df["_jenis_bunga"], df["_kondisi"])
        st.dataframe(silang, use_container_width=True)
        st.bar_chart(silang)

with tab_dataset:
    st.subheader("📋 Jelajahi 40.000 Baris Dataset")
    if len(df) > 0:
        f1, f2, f3 = st.columns(3)
        with f1:
            pilih_kondisi = st.selectbox("Filter Kondisi:", ["Semua"] + sorted(df["_kondisi"].unique().tolist()))
        with f2:
            pilih_bunga = st.selectbox("Filter Jenis Bunga:", ["Semua"] + sorted(df["_jenis_bunga"].unique().tolist()))
        with f3:
            cari_teks = st.text_input("Cari teks / nama file:")

        data_tampil = df.copy()
        if pilih_kondisi != "Semua":
            data_tampil = data_tampil[data_tampil["_kondisi"] == pilih_kondisi]
        if pilih_bunga != "Semua":
            data_tampil = data_tampil[data_tampil["_jenis_bunga"] == pilih_bunga]
        if cari_teks:
            mask = data_tampil.astype(str).apply(lambda r: cari_teks.lower() in " ".join(r).lower(), axis=1)
            data_tampil = data_tampil[mask]

        st.write(f"Menampilkan **{len(data_tampil):,}** baris dari total **{len(df):,}** baris.")
        jumlah_tampil = st.slider("Jumlah baris ditampilkan:", 10, 200, 30)
        st.dataframe(data_tampil.head(jumlah_tampil), use_container_width=True)
        st.download_button(
            "⬇️ Unduh Hasil Filter (CSV)",
            data=data_tampil.to_csv(index=False).encode("utf-8"),
            file_name="dataset_bunga_terfilter.csv",
            mime="text/csv"
        )

with tab_model:
    st.subheader("🧠 Informasi Model CNN")
    st.write("""
    - **Input:** 128 x 128 piksel (RGB)
    - **Arsitektur:** 3 layer Conv2D (32, 64, 128) + MaxPooling2D + Flatten + Dense(128) + Dropout(0.3) + Dense(1, sigmoid)
    - **Optimizer:** Adam
    - **Loss:** Binary Crossentropy
    - **Kelas:** `layu` vs `tidak_layu`
    - **Dataset:** 4.319 gambar asli diperluas menjadi 40.000 baris CSV
    """)
    st.write("Tipe model yang terbaca:", model_bundle["tipe"].upper())
