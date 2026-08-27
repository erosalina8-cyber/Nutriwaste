# NUTRIWASTE AI — Prototipe

Prototipe sistem deteksi & estimasi persentase sisa makanan program MBG,
berbasis perbandingan citra nampan **sebelum** dan **sesudah** makan
(computer vision, tanpa deep learning — jadi bisa dijalankan di laptop biasa).

## Isi Folder

| File | Fungsi |
|---|---|
| `nutriwaste_ai.py` | Modul inti: fungsi segmentasi, hitung persentase, batch processing, evaluasi akurasi |
| `app.py` | **Aplikasi web (Streamlit)** — upload foto, klik deteksi, langsung lihat hasilnya |
| `demo_uji_coba.py` | Contoh pemakaian lewat kode, memakai foto sintetis (buatan) agar bisa langsung dicoba tanpa foto asli |
| `hasil_uji_coba_nutriwaste_ai.csv` | Contoh output CSV dari demo |
| `output_deteksi/` | Contoh visualisasi hasil deteksi (gambar asli + mask + persentase) |

## Instalasi

```bash
pip install streamlit opencv-python numpy pandas pillow --break-system-packages
```

## 🚀 Menjalankan Aplikasi (paling gampang)

```bash
streamlit run app.py
```

Browser akan otomatis terbuka (biasanya di `http://localhost:8501`). Di situ kamu bisa:
1. Unggah foto **sebelum** dan **sesudah** makan
2. Atur nama sampel & (opsional) isi data timbangan manual untuk cek akurasi
3. Klik **Deteksi Sisa Makanan** → langsung muncul persentase, gambar mask, dan tombol unduh
4. Buka tab **Riwayat & Akurasi** untuk lihat semua sampel yang sudah dites + hitung MAE & korelasi otomatis, lalu unduh sebagai CSV

Semua hasil deteksi dalam satu sesi otomatis terkumpul di tab "Riwayat & Akurasi" — jadi tidak perlu proses satu-satu lewat kode untuk laporan penelitian.

## Cara Coba Cepat Tanpa Aplikasi (lewat kode, pakai foto simulasi)

```bash
python demo_uji_coba.py
```

Ini akan membuat foto contoh, menjalankan deteksi, dan menampilkan hasil
akurasi (MAE & korelasi) dibandingkan "ground truth" buatan.

## Cara Pakai dengan Foto Asli

```python
from nutriwaste_ai import deteksi_sisa_makanan, simpan_visualisasi

hasil = deteksi_sisa_makanan(
    "foto/menu1_sebelum.jpg",
    "foto/menu1_sesudah.jpg",
    nama_sampel="menu1",
)
print(f"Estimasi sisa makanan: {hasil.persen_sisa_makanan}%")
simpan_visualisasi(hasil)  # simpan gambar hasil ke folder output_deteksi/
```

### Protokol pengambilan foto (PENTING untuk akurasi)

1. Gunakan **nampan/piring polos** yang warnanya kontras dengan makanan
   (misalnya nampan abu-abu/putih untuk makanan berwarna).
2. Foto dari **posisi kamera yang sama** (tinggi, sudut, jarak) untuk foto
   sebelum & sesudah — kalau bisa, gunakan penyangga HP/tripod kecil.
3. Pencahayaan sebaiknya **konsisten** (hindari bayangan tangan/kepala
   menutupi nampan saat memotret).
4. Jika hasil segmentasi kurang tepat, coba ubah parameter `ambang` pada
   `deteksi_sisa_makanan(..., ambang=40.0)` — naikkan nilainya kalau banyak
   bayangan/pantulan terdeteksi sebagai "makanan", turunkan kalau makanan
   tipis/transparan tidak terdeteksi.

## Untuk Bab Metode Penelitian (validasi akurasi)

Siapkan data seperti ini dalam bentuk `pandas.DataFrame` (atau baca dari CSV):

| nama_sampel | path_sebelum | path_sesudah | berat_sebelum_gram | berat_sesudah_gram |
|---|---|---|---|---|
| menu1 | foto/menu1_a.jpg | foto/menu1_b.jpg | 300 | 45 |
| menu2 | foto/menu2_a.jpg | foto/menu2_b.jpg | 280 | 120 |

```python
import pandas as pd
from nutriwaste_ai import proses_batch, evaluate_accuracy

df = pd.read_csv("data_penelitian.csv")
hasil = proses_batch(df)
print(hasil)
print(evaluate_accuracy(hasil))
```

`evaluate_accuracy()` menghasilkan **Mean Absolute Error (MAE)** dan
**korelasi Pearson** antara estimasi sistem dan data timbangan manual —
angka inilah yang dilaporkan sebagai bukti akurasi di proposal/laporan riset.

## Batasan & Pengembangan Lanjutan

- Metode saat ini adalah segmentasi warna sederhana (jarak warna di ruang
  Lab) — cocok untuk riset tingkat madrasah, tapi kurang akurat bila menu
  memiliki warna sangat mirip dengan nampan, atau nampan berpola/bermotif.
- Pengembangan lanjutan: ganti fungsi `segment_food_mask()` dengan model
  segmentasi berbasis machine learning (mis. U-Net) bila tersedia dataset
  foto berlabel dan sumber daya komputasi yang memadai.
- Untuk hasil yang lebih presisi secara ilmiah, gunakan penanda (marker)
  ukuran tetap di sudut nampan agar skala antar-foto bisa dikalibrasi.
