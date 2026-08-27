"""
NUTRIWASTE AI - Prototipe Sistem Deteksi & Estimasi Persentase Sisa Makanan
============================================================================
Riset OMI 2026 - Ruang Lingkup: Transformasi Digital dan Kecerdasan Buatan
untuk Pembangunan Nasional (diintegrasikan dengan nilai Ekoteologi Islam
dan target SDGs 2 & 12.3)

CARA KERJA SINGKAT
------------------
1. Ambil 2 foto nampan/piring MBG: SEBELUM makan dan SESUDAH makan,
   dari sudut, jarak, dan pencahayaan yang SAMA (pakai tripod/penyangga HP
   kalau bisa, supaya posisi kamera konsisten).
2. Program akan:
   a. Memotong kedua foto ke area nampan yang sama (Region of Interest/ROI).
   b. Menebak warna "latar" (piring/nampan kosong) dari sudut-sudut ROI.
   c. Memisahkan piksel MAKANAN dari piksel LATAR berdasarkan jarak warna.
   d. Menghitung luas area makanan pada foto sebelum & sesudah.
   e. Menghitung persentase sisa makanan:
        % sisa = (luas area makanan SESUDAH / luas area makanan SEBELUM) x 100%
3. Hasil divalidasi dengan cara membandingkan ke data timbangan manual
   (ground truth) memakai fungsi evaluate_accuracy().

PERSYARATAN
-----------
pip install opencv-python numpy pandas matplotlib --break-system-packages

CATATAN UNTUK PENELITI
-----------------------
- Metode ini adalah metode SEGMENTASI WARNA sederhana (bukan deep learning),
  supaya bisa dijalankan tanpa GPU/dataset besar - cocok untuk riset tingkat
  madrasah. Jika ingin dikembangkan lebih lanjut, bagian segment_food_mask()
  bisa diganti dengan model machine learning (mis. U-Net) tanpa mengubah
  bagian lain dari program.
- Akurasi sangat dipengaruhi oleh: konsistensi posisi kamera, pencahayaan,
  dan warna nampan/piring (disarankan pakai nampan polos/kontras dengan
  warna makanan).
"""

import os
import cv2
import numpy as np
import pandas as pd
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 1. STRUKTUR HASIL
# ---------------------------------------------------------------------------

@dataclass
class HasilDeteksi:
    nama_sampel: str
    luas_area_sebelum: int
    luas_area_sesudah: int
    persen_sisa_makanan: float
    mask_sebelum: np.ndarray
    mask_sesudah: np.ndarray
    citra_sebelum: np.ndarray
    citra_sesudah: np.ndarray


# ---------------------------------------------------------------------------
# 2. FUNGSI-FUNGSI INTI
# ---------------------------------------------------------------------------

def muat_dan_potong(path_gambar: str, roi: tuple | None = None, ukuran: tuple = (600, 600)) -> np.ndarray:
    """
    Membaca gambar dari file, memotong ke ROI (Region of Interest) bila
    diberikan, lalu mengubah ukurannya ke dimensi yang seragam supaya foto
    sebelum & sesudah bisa dibandingkan piksel-per-piksel.

    roi = (x, y, lebar, tinggi) dalam piksel pada gambar ASLI.
    """
    gambar = cv2.imread(path_gambar)
    if gambar is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan atau gagal dibaca: {path_gambar}")

    if roi is not None:
        x, y, w, h = roi
        gambar = gambar[y:y + h, x:x + w]

    return resize_seragam(gambar, ukuran)


def resize_seragam(gambar: np.ndarray, ukuran: tuple = (600, 600)) -> np.ndarray:
    """Menyeragamkan ukuran gambar supaya foto sebelum & sesudah sebanding."""
    return cv2.resize(gambar, ukuran, interpolation=cv2.INTER_AREA)


def tebak_warna_latar(gambar: np.ndarray, ukuran_sudut: int = 40) -> np.ndarray:
    """
    Menebak warna nampan/piring kosong (latar) dengan mengambil rata-rata
    warna dari EMPAT SUDUT gambar, dengan asumsi sudut-sudut ROI selalu
    berisi nampan/piring, bukan makanan.
    """
    h, w = gambar.shape[:2]
    s = ukuran_sudut
    sudut_kiri_atas = gambar[0:s, 0:s]
    sudut_kanan_atas = gambar[0:s, w - s:w]
    sudut_kiri_bawah = gambar[h - s:h, 0:s]
    sudut_kanan_bawah = gambar[h - s:h, w - s:w]

    semua_sudut = np.concatenate([
        sudut_kiri_atas.reshape(-1, 3),
        sudut_kanan_atas.reshape(-1, 3),
        sudut_kiri_bawah.reshape(-1, 3),
        sudut_kanan_bawah.reshape(-1, 3),
    ], axis=0)

    warna_latar = np.median(semua_sudut, axis=0)  # median lebih tahan outlier drpd rata-rata
    return warna_latar


def segment_food_mask(gambar: np.ndarray, warna_latar: np.ndarray, ambang: float = 40.0) -> np.ndarray:
    """
    Memisahkan piksel MAKANAN dari piksel LATAR (nampan/piring kosong).

    Caranya: hitung jarak warna (Euclidean, dalam ruang warna Lab yang lebih
    dekat dengan persepsi manusia) tiap piksel terhadap warna_latar.
    Piksel dengan jarak > ambang dianggap MAKANAN.

    ambang: makin kecil, makin sensitif (bisa menangkap noda tipis, tapi
    rawan false positive dari bayangan). Nilai 30-50 biasanya cukup baik.
    """
    lab = cv2.cvtColor(gambar, cv2.COLOR_BGR2LAB).astype(np.float32)
    warna_latar_bgr = np.uint8([[warna_latar]])
    warna_latar_lab = cv2.cvtColor(warna_latar_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

    jarak = np.linalg.norm(lab - warna_latar_lab, axis=2)
    mask = (jarak > ambang).astype(np.uint8) * 255

    # Bersihkan noise kecil (mis. bayangan/pantulan cahaya) dengan operasi
    # morfologi: opening menghapus titik-titik kecil, closing menutup lubang.
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return mask


def hitung_luas_area(mask: np.ndarray) -> int:
    """Menghitung jumlah piksel putih (=piksel makanan) pada mask."""
    return int(np.count_nonzero(mask))


def deteksi_sisa_makanan(
    path_sebelum: str,
    path_sesudah: str,
    nama_sampel: str = "sampel",
    roi: tuple | None = None,
    ambang: float = 40.0,
) -> HasilDeteksi:
    """
    Fungsi utama: membandingkan foto SEBELUM dan SESUDAH makan, lalu
    mengembalikan objek HasilDeteksi berisi persentase sisa makanan.
    """
    citra_sebelum = muat_dan_potong(path_sebelum, roi)
    citra_sesudah = muat_dan_potong(path_sesudah, roi)

    warna_latar = tebak_warna_latar(citra_sebelum)

    mask_sebelum = segment_food_mask(citra_sebelum, warna_latar, ambang)
    mask_sesudah = segment_food_mask(citra_sesudah, warna_latar, ambang)

    luas_sebelum = hitung_luas_area(mask_sebelum)
    luas_sesudah = hitung_luas_area(mask_sesudah)

    if luas_sebelum == 0:
        raise ValueError(
            "Luas area makanan pada foto SEBELUM terdeteksi 0 piksel. "
            "Coba turunkan nilai 'ambang' atau periksa ROI/foto."
        )

    persen_sisa = (luas_sesudah / luas_sebelum) * 100.0

    return HasilDeteksi(
        nama_sampel=nama_sampel,
        luas_area_sebelum=luas_sebelum,
        luas_area_sesudah=luas_sesudah,
        persen_sisa_makanan=round(persen_sisa, 2),
        mask_sebelum=mask_sebelum,
        mask_sesudah=mask_sesudah,
        citra_sebelum=citra_sebelum,
        citra_sesudah=citra_sesudah,
    )


def simpan_visualisasi(hasil: HasilDeteksi, folder_output: str = "output_deteksi") -> str:
    """
    Menyimpan gambar perbandingan (foto asli + mask hasil deteksi) sebagai
    satu file JPG, supaya mudah dilampirkan di laporan/poster penelitian.
    """
    os.makedirs(folder_output, exist_ok=True)

    def beri_label(img, teks):
        img = img.copy()
        cv2.putText(img, teks, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return img

    mask_sebelum_bgr = cv2.cvtColor(hasil.mask_sebelum, cv2.COLOR_GRAY2BGR)
    mask_sesudah_bgr = cv2.cvtColor(hasil.mask_sesudah, cv2.COLOR_GRAY2BGR)

    baris_atas = np.hstack([
        beri_label(hasil.citra_sebelum, "Sebelum (asli)"),
        beri_label(hasil.citra_sesudah, "Sesudah (asli)"),
    ])
    baris_bawah = np.hstack([
        beri_label(mask_sebelum_bgr, f"Mask sebelum: {hasil.luas_area_sebelum}px"),
        beri_label(mask_sesudah_bgr, f"Mask sesudah: {hasil.luas_area_sesudah}px"),
    ])
    gabungan = np.vstack([baris_atas, baris_bawah])

    cv2.putText(
        gabungan, f"Estimasi sisa makanan: {hasil.persen_sisa_makanan}%",
        (10, gabungan.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
    )

    path_output = os.path.join(folder_output, f"{hasil.nama_sampel}_visualisasi.jpg")
    cv2.imwrite(path_output, gabungan)
    return path_output


# ---------------------------------------------------------------------------
# 3. PEMROSESAN BATCH + VALIDASI AKURASI (untuk bab Metode Penelitian)
# ---------------------------------------------------------------------------

def proses_batch(daftar_sampel: pd.DataFrame, ambang: float = 40.0) -> pd.DataFrame:
    """
    Memproses banyak sampel sekaligus.

    daftar_sampel harus berupa DataFrame dengan kolom:
      - nama_sampel
      - path_sebelum
      - path_sesudah
      - berat_sebelum_gram   (hasil timbangan manual, sebelum makan)
      - berat_sesudah_gram   (hasil timbangan manual, ground truth sisa makanan)

    Mengembalikan DataFrame baru dengan tambahan kolom hasil estimasi sistem
    dan persentase sisa makanan versi timbangan manual (untuk dibandingkan).
    """
    hasil_semua = []

    for _, baris in daftar_sampel.iterrows():
        try:
            hasil = deteksi_sisa_makanan(
                baris["path_sebelum"], baris["path_sesudah"],
                nama_sampel=baris["nama_sampel"], ambang=ambang,
            )
            persen_manual = (baris["berat_sesudah_gram"] / baris["berat_sebelum_gram"]) * 100.0

            hasil_semua.append({
                "nama_sampel": baris["nama_sampel"],
                "persen_sistem": hasil.persen_sisa_makanan,
                "persen_manual": round(persen_manual, 2),
                "selisih_absolut": round(abs(hasil.persen_sisa_makanan - persen_manual), 2),
            })
        except Exception as e:
            hasil_semua.append({
                "nama_sampel": baris["nama_sampel"],
                "persen_sistem": None,
                "persen_manual": None,
                "selisih_absolut": None,
                "catatan_error": str(e),
            })

    return pd.DataFrame(hasil_semua)


def evaluate_accuracy(df_hasil: pd.DataFrame) -> dict:
    """
    Menghitung metrik akurasi sistem dibandingkan data timbangan manual
    (ground truth), sesuai bab Metode Penelitian: Mean Absolute Error (MAE)
    dan koefisien korelasi Pearson.
    """
    data_valid = df_hasil.dropna(subset=["persen_sistem", "persen_manual"])

    if len(data_valid) < 2:
        return {"peringatan": "Data valid kurang dari 2 sampel, korelasi tidak dapat dihitung."}

    mae = data_valid["selisih_absolut"].mean()
    korelasi = data_valid["persen_sistem"].corr(data_valid["persen_manual"])

    return {
        "jumlah_sampel_valid": len(data_valid),
        "mean_absolute_error_persen": round(float(mae), 2),
        "korelasi_pearson": round(float(korelasi), 3),
    }


# ---------------------------------------------------------------------------
# 4. CONTOH PENGGUNAAN (jalankan: python nutriwaste_ai.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("NUTRIWASTE AI - Contoh penggunaan satu sampel")
    print("=" * 70)
    print(
        "Ubah path di bawah ini dengan lokasi foto SEBELUM dan SESUDAH "
        "makan milikmu, lalu jalankan ulang file ini.\n"
    )
    print("Contoh:")
    print('  hasil = deteksi_sisa_makanan("foto/menu1_sebelum.jpg", "foto/menu1_sesudah.jpg", "menu1")')
    print('  print(hasil.persen_sisa_makanan)')
    print('  simpan_visualisasi(hasil)')
    print()
    print(
        "Untuk uji banyak sampel sekaligus dan menghitung akurasi terhadap "
        "data timbangan manual, lihat contoh di demo_uji_coba.py"
    )
