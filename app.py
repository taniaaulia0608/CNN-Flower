import os
import io
import zipfile
import html
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Deteksi Bunga Layu V3 - UAS CNN",
    page_icon="🌺",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data_40000.csv")
if not os.path.exists(CSV_PATH):
    CSV_PATH = "data_40000.csv"

MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "model_bunga.tflite"),
    "model_bunga.tflite",
    os.path.join(BASE_DIR, "model_bunga.h5"),
    "model_bunga.h5",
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
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH)
    for col in ["kondisi_bunga", "label", "kondisi"]:
        if col in df.columns:
            df["_kondisi"] = df[col].astype(str)
            break
    else:
        df["_kondisi"] = "tidak_diketahui"

    kondisi_lower = df["_kondisi"].str.lower()
    df["_is_layu"] = kondisi_lower.str.contains("layu") & ~kondisi_lower.str.contains("tidak")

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

if model_bundle["tipe"] == "tflite":
    interpreter = model_bundle["obj"]
    input_detail = interpreter.get_input_details()
    output_detail = interpreter.get_output_details()
    in_shape = input_detail[0]["shape"]
    UKURAN_GAMBAR = (int(in_shape[1]), int(in_shape[2]))
else:
    m = model_bundle["obj"]
    in_shape = m.input_shape
    UKURAN_GAMBAR = (int(in_shape[1]), int(in_shape[2]))

def analisis_warna(pil_img):
    im = pil_img.convert("RGB").resize(UKURAN_GAMBAR)
    arr = np.array(im) / 255.0
    r, g, b = arr[:,:,0].mean(), arr[:,:,1].mean(), arr[:,:,2].mean()
    hsv = np.array(im.convert("HSV")) / 255.0
    sat = hsv[:,:,1].mean()
    val = hsv[:,:,2].mean()
    skor_segar = float((g * 1.2) + (r * 0.3) - (b * 0.2) + sat * 0.5)
    kusam_map = np.clip((arr[:,:,0] * 0.6 + (1 - arr[:,:,1]) * 0.8) - arr[:,:,2] * 0.3, 0, 1)
    return {
        "r": float(r * 255), "g": float(g * 255), "b": float(b * 255),
        "saturasi": float(sat * 100), "kecerahan": float(val * 100),
        "skor_segar": skor_segar, "peta_kusam": kusam_map
    }

def prediksi_gambar(pil_img, threshold=0.5):
    gambar = pil_img.convert("RGB").resize(UKURAN_GAMBAR)
    piksel = (np.array(gambar) / 255.0).astype(np.float32)
    piksel = np.expand_dims(piksel, axis=0)

    if model_bundle["tipe"] == "tflite":
        interpreter.set_tensor(input_detail[0]["index"], piksel)
        interpreter.invoke()
        hasil = float(interpreter.get_tensor(output_detail[0]["index"])[0][0])
    else:
        hasil = float(m.predict(piksel, verbose=0)[0][0])

    prob_tidak_layu = hasil * 100
    prob_layu = (1 - hasil) * 100
    if hasil >= threshold:
        return "BUNGA TIDAK LAYU", prob_tidak_layu, prob_layu, prob_tidak_layu
    else:
        return "BUNGA LAYU", prob_layu, prob_layu, prob_tidak_layu

def rekomendasi_perawatan(label):
    if label == "BUNGA LAYU":
        return "Segera siram bila tanah kering, pangkas bagian coklat/kering, jauhkan dari terik langsung, beri pupuk cair ringan setelah segar."
    return "Jaga kelembapan tanah, beri sinar pagi 4–6 jam, sirkulasi udara baik, dan buang daun mati secara rutin."

with st.sidebar:
    st.header("⚙️ Panel Kontrol")
    threshold = st.slider("Ambang Keyakinan", 0.1, 0.9, 0.5, 0.05)
    if len(df) > 0:
        st.metric("Total Data CSV", f"{len(df):,}")
        st.metric("Jenis Bunga", f"{df['_jenis_bunga'].nunique()}")
    st.info("UAS Algoritma & Pemrograman\nCNN Klasifikasi Bunga Layu vs Tidak Layu")

st.title("🌺 Aplikasi CNN V3: Deteksi Bunga Layu & Statistik")
st.caption("Fitur: Upload Banyak Gambar, ZIP Batch, Simulator Kondisi, Perbandingan 2 Gambar, Kamera, Statistik Lengkap, Laporan HTML, Edukasi.")

if len(df) > 0:
    total_data = len(df)
    jml_layu = int(df["_is_layu"].sum())
    jml_tidak = total_data - jml_layu
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📦 Total Baris", f"{total_data:,}")
    m2.metric("🥀 Layu", f"{jml_layu:,}", f"{jml_layu/total_data*100:.1f}%")
    m3.metric("🌿 Tidak Layu", f"{jml_tidak:,}", f"{jml_tidak/total_data*100:.1f}%")
    m4.metric("🌸 Jenis Bunga", f"{df['_jenis_bunga'].nunique()}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔍 Deteksi & Simulator",
    "📊 Statistik",
    "📋 Data 40.000",
    "📄 Laporan UAS",
    "💡 Edukasi",
    "🧠 Info Model"
])

with tab1:
    if "riwayat" not in st.session_state:
        st.session_state["riwayat"] = []

    mode = st.radio(
        "Mode:",
        ["Upload Banyak Gambar", "Upload ZIP Batch", "Simulator Kondisi", "Bandingkan 2 Gambar", "Kamera"],
        horizontal=True
    )

    if mode == "Upload Banyak Gambar":
        files = st.file_uploader("Pilih gambar bunga", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
        if files and st.button("🔎 Analisis", type="primary"):
            for fg in files:
                img = Image.open(fg).convert("RGB")
                label, yakin, pl, pt = prediksi_gambar(img, threshold)
                w = analisis_warna(img)
                c1, c2, c3 = st.columns([1, 1.2, 1])
                with c1:
                    st.image(img, caption=fg.name, use_container_width=True)
                with c2:
                    st.error(f"### ⚠️ {label}") if label == "BUNGA LAYU" else st.success(f"### ✅ {label}")
                    st.write(f"**Keyakinan:** {yakin:.1f}%")
                    st.progress(min(int(yakin), 100))
                    st.write(f"Layu: {pl:.1f}% | Tidak Layu: {pt:.1f}%")
                    st.info(f"Skor Segar: {w['skor_segar']:.3f}\n\n{rekomendasi_perawatan(label)}")
                with c3:
                    fig, ax = plt.subplots(figsize=(3, 3))
                    ax.imshow(w["peta_kusam"], cmap="inferno")
                    ax.axis("off")
                    st.pyplot(fig)
                st.session_state["riwayat"].append({
                    "Nama File": fg.name, "Hasil": label,
                    "Keyakinan (%)": round(yakin, 1), "Skor Segar": round(w["skor_segar"], 3)
                })
                st.divider()

    elif mode == "Upload ZIP Batch":
        fzip = st.file_uploader("Unggah .zip berisi gambar", type=["zip"])
        if fzip and st.button("📦 Analisis ZIP", type="primary"):
            with zipfile.ZipFile(io.BytesIO(fzip.read())) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) and not n.startswith("__MACOSX")]
                hasil = []
                for n in names:
                    try:
                        img = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
                        lbl, ykn, pl, pt = prediksi_gambar(img, threshold)
                        hasil.append({"File": os.path.basename(n), "Hasil": lbl, "Keyakinan (%)": round(ykn, 1)})
                    except Exception:
                        continue
                if hasil:
                    zdf = pd.DataFrame(hasil)
                    st.dataframe(zdf, use_container_width=True)
                    st.bar_chart(zdf["Hasil"].value_counts())
                    st.download_button("⬇️ Unduh Hasil CSV", data=zdf.to_csv(index=False).encode("utf-8"), file_name="hasil_zip.csv")

    elif mode == "Simulator Kondisi":
        fs = st.file_uploader("Pilih gambar untuk disimulasikan", type=["jpg", "jpeg", "png"], key="sim")
        if fs:
            img_asli = Image.open(fs).convert("RGB")
            c1, c2, c3 = st.columns(3)
            with c1: br = st.slider("Kecerahan", 0.3, 2.0, 1.0, 0.05)
            with c2: ct = st.slider("Kontras", 0.3, 2.0, 1.0, 0.05)
            with c3: sat = st.slider("Saturasi", 0.0, 2.0, 1.0, 0.05)
            img_sim = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(img_asli).enhance(br)).enhance(ct)).enhance(sat)
            la, ya, pla, pta = prediksi_gambar(img_asli, threshold)
            ls, ys, pls, pts = prediksi_gambar(img_sim, threshold)
            c1, c2 = st.columns(2)
            with c1:
                st.image(img_asli, caption=f"Asli: {la} ({ya:.1f}%)", use_container_width=True)
            with c2:
                st.image(img_sim, caption=f"Simulasi: {ls} ({ys:.1f}%)", use_container_width=True)
            st.bar_chart(pd.DataFrame({"Prob (%)": [pla, pta, pls, pts]}, index=["Asli Layu", "Asli Tidak", "Sim Layu", "Sim Tidak"]))

    elif mode == "Bandingkan 2 Gambar":
        c1, c2 = st.columns(2)
        with c1: f1 = st.file_uploader("Gambar 1", type=["jpg", "jpeg", "png"], key="a")
        with c2: f2 = st.file_uploader("Gambar 2", type=["jpg", "jpeg", "png"], key="b")
        if f1 and f2:
            i1, i2 = Image.open(f1).convert("RGB"), Image.open(f2).convert("RGB")
            l1, y1, pl1, pt1 = prediksi_gambar(i1, threshold)
            l2, y2, pl2, pt2 = prediksi_gambar(i2, threshold)
            c1, c2 = st.columns(2)
            with c1:
                st.image(i1, caption=f1.name, use_container_width=True)
                st.write(f"**{l1}** ({y1:.1f}%)")
            with c2:
                st.image(i2, caption=f2.name, use_container_width=True)
                st.write(f"**{l2}** ({y2:.1f}%)")
            st.bar_chart(pd.DataFrame({"Prob (%)": [pl1, pt1, pl2, pt2]}, index=["G1 Layu", "G1 Tidak", "G2 Layu", "G2 Tidak"]))

    else:
        foto = st.camera_input("Ambil foto bunga")
        if foto:
            img = Image.open(foto).convert("RGB")
            lbl, ykn, pl, pt = prediksi_gambar(img, threshold)
            st.image(img, use_container_width=True)
            st.error(f"⚠️ {lbl} ({ykn:.1f}%)") if lbl == "BUNGA LAYU" else st.success(f"✅ {lbl} ({ykn:.1f}%)")

    if st.session_state["riwayat"]:
        st.subheader("🕘 Riwayat Prediksi")
        rdf = pd.DataFrame(st.session_state["riwayat"])
        st.dataframe(rdf, use_container_width=True)
        st.download_button("⬇️ Unduh Riwayat CSV", data=rdf.to_csv(index=False).encode("utf-8"), file_name="riwayat.csv")

with tab2:
    st.subheader("📊 Statistik & Visualisasi Lengkap")
    if len(df) > 0:
        c1, c2 = st.columns(2)
        with c1:
            vc = df["_kondisi"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=90)
            st.pyplot(fig)
        with c2:
            hb = df["_jenis_bunga"].value_counts().rename_axis("Jenis").reset_index(name="Jumlah")
            st.bar_chart(hb.set_index("Jenis"))

        st.divider()
        rekap = df.groupby("_jenis_bunga").agg(Total=("_is_layu", "count"), Layu=("_is_layu", "sum")).reset_index()
        rekap["Tidak_Layu"] = rekap["Total"] - rekap["Layu"]
        rekap["Persen_Layu (%)"] = (rekap["Layu"] / rekap["Total"] * 100).round(1)
        st.write("**Ranking Jenis Bunga Paling Rawan Layu**")
        st.dataframe(rekap.sort_values("Persen_Layu (%)", ascending=False), use_container_width=True)

        if "skor_segar" in df.columns:
            st.divider()
            fig2, ax2 = plt.subplots(figsize=(7, 3.5))
            ax2.hist(df[df["_is_layu"]]["skor_segar"].dropna(), bins=25, alpha=0.7, label="Layu", color="#ef5350")
            ax2.hist(df[~df["_is_layu"]]["skor_segar"].dropna(), bins=25, alpha=0.7, label="Tidak Layu", color="#66bb6a")
            ax2.legend()
            st.pyplot(fig2)

        st.divider()
        st.write("**Tabel Silang Jenis Bunga vs Kondisi**")
        st.dataframe(pd.crosstab(df["_jenis_bunga"], df["_kondisi"]), use_container_width=True)

with tab3:
    st.subheader("📋 Jelajahi 40.000 Data")
    if len(df) > 0:
        f1, f2, f3 = st.columns(3)
        with f1: pk = st.selectbox("Kondisi:", ["Semua"] + sorted(df["_kondisi"].unique().tolist()))
        with f2: pb = st.selectbox("Jenis Bunga:", ["Semua"] + sorted(df["_jenis_bunga"].unique().tolist()))
        with f3: cari = st.text_input("Cari:")
        dt = df.copy()
        if pk != "Semua": dt = dt[dt["_kondisi"] == pk]
        if pb != "Semua": dt = dt[dt["_jenis_bunga"] == pb]
        if cari: dt = dt[dt.astype(str).apply(lambda r: cari.lower() in " ".join(r).lower(), axis=1)]
        st.write(f"Menampilkan **{len(dt):,}** dari **{len(df):,}** baris")
        st.dataframe(dt.head(st.slider("Tampil:", 10, 200, 30)), use_container_width=True)
        st.download_button("⬇️ Unduh CSV Filter", data=dt.to_csv(index=False).encode("utf-8"), file_name="filter.csv")

with tab4:
    st.subheader("📄 Generator Laporan UAS (HTML/PDF)")
    nama = st.text_input("Nama:", "Latania Aulia Khairani")
    nim = st.text_input("NIM:", "2602914")
    if st.button("📄 Buat Laporan HTML", type="primary") and len(df) > 0:
        total_d = len(df)
        jl = int(df["_is_layu"].sum())
        jt = total_d - jl
        rep = f"""<html><head><meta charset='utf-8'><title>Laporan UAS CNN</title>
        <style>body{{font-family:Arial;margin:40px;}}table{{border-collapse:collapse;width:100%;}}th,td{{border:1px solid #ccc;padding:8px;}}th{{background:#e8f5e9;}}</style></head><body>
        <h1>Laporan UAS: Klasifikasi Bunga Layu vs Tidak Layu (CNN)</h1>
        <p><b>Nama:</b> {html.escape(nama)}<br><b>NIM:</b> {html.escape(nim)}</p>
        <h2>Ringkasan Dataset</h2>
        <p>Total Data: <b>{total_d:,}</b><br>Layu: <b>{jl:,}</b> ({(jl/total_d*100):.1f}%)<br>Tidak Layu: <b>{jt:,}</b> ({(jt/total_d*100):.1f}%)</p>
        <h2>Statistik per Jenis Bunga</h2><table><tr><th>Jenis</th><th>Total</th><th>Layu</th><th>Tidak Layu</th></tr>"""
        for jb in sorted(df["_jenis_bunga"].unique()):
            sub = df[df["_jenis_bunga"] == jb]
            rep += f"<tr><td>{html.escape(str(jb))}</td><td>{len(sub):,}</td><td>{int(sub['_is_layu'].sum()):,}</td><td>{int((~sub['_is_layu']).sum()):,}</td></tr>"
        rep += "</table></body></html>"
        st.download_button("⬇️ Unduh Laporan HTML", data=rep.encode("utf-8"), file_name="laporan_uas.html", mime="text/html")

with tab5:
    st.subheader("💡 Panduan & Kalkulator")
    panduan = {
        "Rose (Mawar)": "Suka matahari 6 jam/hari, siram pagi/sore.",
        "Marigold": "Tahan panas, tanah gembur, siram rutin.",
        "Bougainvillea": "Butuh matahari penuh, siram saat tanah kering.",
        "Hibiscus": "Suka lembap & sinar pagi, pupuk K-P.",
        "Crown of thorns": "Tahan kering, jangan sering disiram."
    }
    p = st.selectbox("Jenis Bunga:", list(panduan.keys()))
    st.info(panduan[p])
    st.divider()
    g1 = st.checkbox("Daun menguning/coklat")
    g2 = st.checkbox("Batang terkulai lemas")
    g3 = st.checkbox("Tanah kering")
    g4 = st.checkbox("Tanah tergenang/berlumut")
    if st.button("Cek Diagnosis"):
        if g4: st.warning("Kemungkinan Busuk Akar/Jamur.")
        elif g3: st.warning("Kemungkinan Dehidrasi.")
        elif g1 or g2: st.warning("Kemungkinan Stres/Nutrisi kurang.")
        else: st.success("Tanaman tampak sehat.")

with tab6:
    st.subheader("🧠 Info Model CNN")
    st.write(f"- Input: {UKURAN_GAMBAR[0]}x{UKURAN_GAMBAR[1]} RGB\n- Tipe Model: {model_bundle['tipe'].upper()}\n- Kelas: layu vs tidak_layu\n- Dataset: 40.000 baris") 
