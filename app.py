"""
NUTRIWASTE AI - Aplikasi Web (Streamlit)
==========================================
Aplikasi sederhana untuk mendeteksi persentase sisa makanan MBG dari foto
nampan SEBELUM dan SESUDAH makan, tanpa perlu menulis kode.

CARA MENJALANKAN
-----------------
1. Install dulu library yang dibutuhkan (sekali saja):
       pip install streamlit opencv-python numpy pandas pillow --break-system-packages
2. Jalankan aplikasi dari folder ini:
       streamlit run app.py
3. Browser akan otomatis terbuka (biasanya di http://localhost:8501)
"""

import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from nutriwaste_ai import (
    resize_seragam,
    tebak_warna_latar,
    segment_food_mask,
    hitung_luas_area,
    HasilDeteksi,
    evaluate_accuracy,
)

# ---------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------------------------

st.set_page_config(page_title="NutriWaste AI", page_icon="🍽️", layout="wide")

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []  # menyimpan hasil deteksi selama sesi berjalan


# ---------------------------------------------------------------------------
# FUNGSI BANTUAN
# ---------------------------------------------------------------------------

def file_ke_gambar_cv2(file_upload) -> np.ndarray:
    """Mengubah file yang diunggah pengguna (Streamlit) menjadi array OpenCV (BGR)."""
    gambar_pil = Image.open(file_upload).convert("RGB")
    gambar_rgb = np.array(gambar_pil)
    gambar_bgr = cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2BGR)
    return gambar_bgr


def cv2_ke_bytes(gambar_bgr: np.ndarray) -> bytes:
    """Mengubah array OpenCV menjadi bytes JPG, supaya bisa dipakai st.download_button."""
    ok, buf = cv2.imencode(".jpg", gambar_bgr)
    return buf.tobytes()


def jalankan_deteksi(gambar_sebelum, gambar_sesudah, nama_sampel, ambang) -> HasilDeteksi:
    """Menjalankan alur deteksi lengkap pada dua array gambar (bukan file path)."""
    citra_sebelum = resize_seragam(gambar_sebelum)
    citra_sesudah = resize_seragam(gambar_sesudah)

    warna_latar = tebak_warna_latar(citra_sebelum)
    mask_sebelum = segment_food_mask(citra_sebelum, warna_latar, ambang)
    mask_sesudah = segment_food_mask(citra_sesudah, warna_latar, ambang)

    luas_sebelum = hitung_luas_area(mask_sebelum)
    luas_sesudah = hitung_luas_area(mask_sesudah)

    if luas_sebelum == 0:
        raise ValueError(
            "Luas area makanan pada foto SEBELUM terdeteksi 0 piksel. "
            "Coba turunkan nilai ambang, atau pastikan foto benar-benar berisi makanan."
        )

    persen_sisa = round((luas_sesudah / luas_sebelum) * 100.0, 2)

    return HasilDeteksi(
        nama_sampel=nama_sampel,
        luas_area_sebelum=luas_sebelum,
        luas_area_sesudah=luas_sesudah,
        persen_sisa_makanan=persen_sisa,
        mask_sebelum=mask_sebelum,
        mask_sesudah=mask_sesudah,
        citra_sebelum=citra_sebelum,
        citra_sesudah=citra_sesudah,
    )


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Pengaturan")
    ambang = st.slider(
        "Sensitivitas deteksi (ambang warna)",
        min_value=10, max_value=80, value=40, step=5,
        help="Naikkan jika bayangan/pantulan cahaya ikut terdeteksi sebagai makanan. "
             "Turunkan jika makanan tipis tidak terdeteksi.",
    )
    st.divider()
    st.markdown(
        "**Protokol pengambilan foto:**\n"
        "1. Pakai nampan/piring polos, kontras dengan warna makanan\n"
        "2. Posisi kamera sama persis untuk foto sebelum & sesudah\n"
        "3. Pencahayaan konsisten, hindari bayangan menutupi nampan"
    )
    st.divider()
    if st.button("🗑️ Hapus semua riwayat sesi ini"):
        st.session_state.riwayat = []
        st.rerun()


# ---------------------------------------------------------------------------
# HALAMAN UTAMA
# ---------------------------------------------------------------------------

st.title("🍽️ NutriWaste AI")
st.caption(
    "Prototipe riset OMI 2026 — Deteksi & estimasi persentase sisa makanan "
    "Program Makan Bergizi Gratis (MBG) berbasis Computer Vision."
)

tab_deteksi, tab_riwayat = st.tabs(["📷 Deteksi Sampel", "📊 Riwayat & Akurasi"])

# --- TAB 1: DETEKSI SATU SAMPEL --------------------------------------------
with tab_deteksi:
    col_kiri, col_kanan = st.columns(2)
    with col_kiri:
        st.subheader("1. Unggah Foto")
        nama_sampel = st.text_input("Nama sampel / menu", value="menu_1")
        file_sebelum = st.file_uploader("Foto SEBELUM makan", type=["jpg", "jpeg", "png"], key="sebelum")
        file_sesudah = st.file_uploader("Foto SESUDAH makan", type=["jpg", "jpeg", "png"], key="sesudah")

        st.subheader("2. (Opsional) Data Timbangan Manual")
        st.caption("Isi ini untuk mengukur akurasi sistem dibanding data asli di lapangan.")
        berat_sebelum = st.number_input("Berat makanan sebelum (gram)", min_value=0.0, value=0.0, step=10.0)
        berat_sesudah = st.number_input("Berat sisa makanan sesudah (gram)", min_value=0.0, value=0.0, step=10.0)

        proses = st.button("🔍 Deteksi Sisa Makanan", type="primary", use_container_width=True)

    with col_kanan:
        st.subheader("Hasil Deteksi")

        if proses:
            if not file_sebelum or not file_sesudah:
                st.error("Mohon unggah kedua foto (sebelum dan sesudah) terlebih dahulu.")
            else:
                try:
                    gambar_sebelum = file_ke_gambar_cv2(file_sebelum)
                    gambar_sesudah = file_ke_gambar_cv2(file_sesudah)

                    hasil = jalankan_deteksi(gambar_sebelum, gambar_sesudah, nama_sampel, ambang)

                    st.metric("Estimasi Sisa Makanan (Sistem)", f"{hasil.persen_sisa_makanan}%")

                    persen_manual = None
                    if berat_sebelum > 0:
                        persen_manual = round((berat_sesudah / berat_sebelum) * 100.0, 2)
                        selisih = round(abs(hasil.persen_sisa_makanan - persen_manual), 2)
                        c1, c2 = st.columns(2)
                        c1.metric("Sisa Makanan (Timbangan Manual)", f"{persen_manual}%")
                        c2.metric("Selisih Absolut", f"{selisih}%")

                    st.write("**Perbandingan Citra & Hasil Segmentasi**")
                    g1, g2 = st.columns(2)
                    g1.image(cv2.cvtColor(hasil.citra_sebelum, cv2.COLOR_BGR2RGB), caption="Sebelum (asli)")
                    g2.image(cv2.cvtColor(hasil.citra_sesudah, cv2.COLOR_BGR2RGB), caption="Sesudah (asli)")
                    g1.image(hasil.mask_sebelum, caption=f"Mask sebelum ({hasil.luas_area_sebelum}px)")
                    g2.image(hasil.mask_sesudah, caption=f"Mask sesudah ({hasil.luas_area_sesudah}px)")

                    st.download_button(
                        "⬇️ Unduh Mask Sesudah (JPG)",
                        data=cv2_ke_bytes(hasil.mask_sesudah),
                        file_name=f"{nama_sampel}_mask_sesudah.jpg",
                        mime="image/jpeg",
                    )

                    # simpan ke riwayat sesi
                    st.session_state.riwayat.append({
                        "nama_sampel": nama_sampel,
                        "persen_sistem": hasil.persen_sisa_makanan,
                        "persen_manual": persen_manual,
                        "selisih_absolut": (
                            round(abs(hasil.persen_sisa_makanan - persen_manual), 2)
                            if persen_manual is not None else None
                        ),
                    })
                    st.success("Hasil disimpan ke tab 'Riwayat & Akurasi'.")

                except ValueError as e:
                    st.error(str(e))
        else:
            st.info("Unggah foto lalu klik tombol **Deteksi Sisa Makanan** di sebelah kiri.")

# --- TAB 2: RIWAYAT + AKURASI ----------------------------------------------
with tab_riwayat:
    st.subheader("Riwayat Deteksi Sesi Ini")

    if not st.session_state.riwayat:
        st.info("Belum ada data. Lakukan deteksi di tab 'Deteksi Sampel' terlebih dahulu.")
    else:
        df_riwayat = pd.DataFrame(st.session_state.riwayat)
        st.dataframe(df_riwayat, use_container_width=True)

        csv_bytes = df_riwayat.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Riwayat sebagai CSV",
            data=csv_bytes,
            file_name="riwayat_nutriwaste_ai.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Evaluasi Akurasi Sistem")
        metrik = evaluate_accuracy(df_riwayat)
        if "peringatan" in metrik:
            st.warning(
                metrik["peringatan"] + " Isi data timbangan manual pada minimal 2 sampel."
            )
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah Sampel Valid", metrik["jumlah_sampel_valid"])
            m2.metric("Mean Absolute Error", f"{metrik['mean_absolute_error_persen']}%")
            m3.metric("Korelasi Pearson", metrik["korelasi_pearson"])
            st.caption(
                "MAE dan korelasi ini yang dilaporkan sebagai bukti akurasi sistem "
                "pada bab Metode Penelitian / Hasil Penelitian."
            )
