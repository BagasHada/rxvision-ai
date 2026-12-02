# Pengembangan RxVision AI: Sistem Ekstraksi Informasi Administratif Resep Fisik Berbasis Adaptive Image Processing dan Handwritten Text Recognition

**Status laporan: draf berdasarkan hasil aktual pada data sintetis digital. HTR pretrained (TrOCR), dataset publik, dan dataset tulisan tangan Indonesia BELUM dievaluasi.** Bagian bertanda *[Rencana]* belum dikerjakan.

## 1. Latar belakang
Pelayanan farmasi digital memungkinkan pelanggan mengunggah foto resep fisik. Petugas memeriksa informasi administratif secara manual sebelum verifikasi. Foto resep beragam: tulisan dokter berbeda-beda, posisi informasi tidak tetap, huruf sambung/cetak, foto miring, pencahayaan tidak merata, blur, noise, dan sebagian informasi sulit dibaca.

## 2. Identifikasi masalah
(1) Variasi tulisan tangan dan layout bebas menyulitkan pembacaan otomatis; (2) kualitas citra tidak seragam sehingga satu alur preprocessing tetap tidak sesuai; (3) dataset publik resep tidak memuat elemen administratif Indonesia; (4) kesalahan baca yang "yakin" berisiko meloloskan resep yang sebenarnya tidak lengkap.

## 3. Rumusan masalah
1. Bagaimana menilai kualitas citra dan memilih preprocessing secara adaptif?
2. Bagaimana menemukan dan membaca tujuh elemen administratif pada layout bebas?
3. Seberapa andal skrining administratif otomatis, terutama risiko *false-pass*?

## 4. Tujuan
Mengembangkan dan mengevaluasi satu sistem terintegrasi (IQA → preprocessing adaptif → lokalisasi → HTR → ekstraksi → skrining) yang mengekstrak tujuh elemen: nama dokter, SIP, tanda tangan (keberadaan), nama pasien, usia, tanggal resep, jenis kelamin.

## 5. Manfaat
Mengurangi beban pemeriksaan administratif awal dan memberi alasan keputusan yang transparan untuk petugas.

## 6. Batasan
Di luar ruang lingkup: pemeriksaan farmasetika/klinis, dosis, interaksi, alergi, konfirmasi ke dokter/pasien, keputusan akhir klinis, serta verifikasi keaslian tanda tangan dan SIP. "Lolos skrining" bukan persetujuan klinis.

## 7. Landasan teori
Variansi Laplacian untuk deteksi blur (Pech-Pacheco dkk., 2000); estimasi noise Immerkaer (1996); CLAHE (Zuiderveld, 1994); thresholding adaptif dan operasi morfologi (OpenCV); TrOCR sebagai model HTR berbasis transformer (Li dkk., 2023); Tesseract sebagai mesin OCR cetak (Smith, 2007).

## 8. Metodologi
Lihat `docs/methodology.md`. Ringkas: split per profil penulis, ambang IQA dikalibrasi di train, ambang konfidensi dipilih di val dengan prioritas meminimalkan false-pass, pelaporan di test; tiga konfigurasi (Tesseract+adaptif, Tesseract tanpa preprocessing, Oracle).

## 9. Desain dataset
Dataset publik diaudit (`docs/dataset_documentation.md`): RxHandBD (5.578 citra kata, CC BY 4.0), Bilingual Prescriptions (1.000 resep, CC BY 4.0), Curated Bangladesh (200 resep, bbox nama obat, CC BY 4.0), BHCP-DOC (893 resep, riset non-komersial, akses via email). Tidak satu pun memuat tujuh elemen RxVision atau berbahasa Indonesia; identitas dan tanda tangan sengaja dihapus. **Tidak ada yang berhasil diunduh** (domain diblokir di lingkungan pengembangan). Dataset yang dipakai: 96 dokumen sintetis digital (768 citra setelah augmentasi), dengan label jelas sebagai bukan tulisan tangan. Panduan koleksi tulisan tangan manusia: `docs/handwriting_collection_guide.md`.

## 10. Arsitektur sistem
Delapan tahap (akuisisi, IQA, preprocessing adaptif, lokalisasi, HTR, ekstraksi, deteksi tanda tangan, screening) dengan backend HTR yang dapat ditukar; antarmuka Streamlit (`app.py`).

## 11. Implementasi
Python, OpenCV, NumPy, rapidfuzz, Tesseract (baseline), TrOCR (kode siap, belum dijalankan), Streamlit. Alur UI diuji dengan Streamlit AppTest: pemilihan contoh, gerbang kualitas, mode demo, pergantian tampilan, koreksi manual, ekspor CSV/JSON, dan penolakan berkas rusak.

## 12. Hasil eksperimen (aktual; sintetis digital; split test: 16 dokumen sumber, 128 citra)
**Hasil ini tidak mewakili tulisan tangan manusia dan tidak boleh digabung dengan hasil dataset publik atau tulisan tangan.**

### 12.1 Kalibrasi IQA (held-out val+test)
| Kondisi | Precision | Recall | F1 |
|---|---|---|---|
| blur | 1,00 | 1,00 | 1,00 |
| low_illumination | 1,00 | 1,00 | 1,00 |
| uneven_lighting | 1,00 | 1,00 | 1,00 |
| skew (ambang 2°) | 1,00 | 1,00 | 1,00 |
| noise | 0,74 | 0,84 | 0,79 |
| low_contrast | 0,37 | 0,72 | 0,49 |
Skor sempurna mencerminkan rentang augmentasi yang terpisah jelas. Low_contrast sering salah karena blur ikut menurunkan kontras terukur. Rerata |sudut| terdeteksi pada citra tanpa skew: 0,26°. Akurasi besar sudut belum diukur. Perbaikan masalah awal: kertas putih normal tidak lagi ditandai overexposed (kecerahan memakai persentil 90 latar, label overexposed dihapus).

### 12.2 Kinerja per field (test, exact match pada field yang hadir)
| Field | Tesseract tanpa preproc | Tesseract + adaptif | Oracle (teks GT) |
|---|---|---|---|
| Nama dokter | 0,500 | 0,695 | 1,000 |
| SIP | 0,625 | 0,950 | 1,000 |
| Tanda tangan | 0,750 | 0,983 | 0,983 |
| Nama pasien | 0,438 | 0,672 | 1,000 |
| Usia | 0,688 | 0,961 | 1,000 |
| Tanggal | 0,708 | 0,950 | 0,992 |
| Jenis kelamin | 0,570 | 0,766 | 1,000 |

Untuk Tesseract+adaptif: precision usia, tanggal, SIP, dan jenis kelamin = 1,00; precision nama dokter 0,795 dan nama pasien 0,741; CER nama dokter 0,152, nama pasien 0,119, SIP 0,033, usia 0,036, tanggal 0,029, jenis kelamin 0,172. Tanda tangan: precision 1,00, recall 0,983. Tabel lengkap: `outputs/evaluation/test_field_metrics_*.csv`.

**Oracle** memakai teks GT dan hanya menguji logika ekstraksi/lokalisasi/screening (batas atas), **bukan HTR**.

### 12.3 Ablasi preprocessing adaptif (exact match field hadir)
| Kondisi | Tanpa | Adaptif | Selisih |
|---|---|---|---|
| noise | 0,220 | 0,890 | +0,670 |
| skew | 0,413 | 0,826 | +0,413 |
| combined | 0,000 | 0,789 | +0,789 |
| uneven_lighting | 0,817 | 0,872 | +0,055 |
| normal | 0,835 | 0,853 | +0,018 |
| low_illumination | 0,881 | 0,890 | +0,009 |
| low_contrast | 0,844 | 0,844 | 0,000 |
| blur | 0,862 | 0,844 | −0,018 |
Manfaat nyata hanya pada noise, skew, dan kombinasi; pada kondisi lain selisih kecil dan, dengan 16 citra per kondisi, tidak bermakna statistik.

### 12.4 Lokalisasi
Cakupan field (≥80% area GT tertutup kotak baris): ≈1,00 pada semua kondisi untuk konfigurasi adaptif (0,989 pada skew dan combined). Tanpa preprocessing: noise 0,255, skew 0,745, combined 0,000.

### 12.5 Screening tingkat dokumen (test, 128 citra, 6 ditolak gerbang kualitas, semuanya blur)
| Konfigurasi | LOLOS | False-pass* |
|---|---|---|
| Oracle | 96 | 0 |
| Tesseract + adaptif | 50 | **22** |
| Tesseract tanpa preproc | 36 | 16 |
*LOLOS padahal ada elemen yang hilang atau nilai salah. Ambang konfidensi 0,40 dipilih di val (false-pass 0 di val, hanya 16 dokumen sumber) tetapi **tidak bertahan di test**: val terlalu kecil untuk memilih ambang yang andal.

## 13. Evaluasi dan analisis error
Error Tesseract+adaptif (`error_summary_tesseract_adaptive.csv`): pada **usia, tanggal, SIP, dan tanda tangan** semua kegagalan berakhir sebagai *tidak ditemukan/tidak pasti* (aman, mengarah ke petugas). Pada **nama dokter dan nama pasien**, 23 dan 30 kasus salah baca tetap berstatus *detected* dengan keyakinan rata-rata 0,85 dan 0,79 (mis. selisih satu huruf, "Maya" → "Naya"). Inilah sumber utama false-pass: keyakinan OCR tidak cukup membedakan nama benar dan salah. Jenis kelamin sering tidak ditemukan (22 kasus) dan 8 tidak pasti. Matriks konfusi: `outputs/figures/confusion_screening.png`; visualisasi: `preprocessing_comparison.png`, `htr_visualization.png`, `field_performance.png`, `ablation_preprocessing.png`.

## 14. Pembahasan
(1) Preprocessing adaptif bermanfaat besar saat citra miring atau berisik, kecil di kondisi lain. (2) Logika ekstraksi dan lokalisasi pada layout bebas sudah benar bila teks terbaca sempurna (Oracle). (3) Mesin pembaca adalah hambatan utama: Tesseract bukan HTR dan hasilnya tidak boleh dianggap indikasi kinerja HTR; TrOCR dan fine-tuning pada tulisan tangan Indonesia merupakan langkah wajib. (4) Karena nama yang salah dapat tetap "yakin", keputusan LOLOS tidak boleh dipakai tanpa tampilan gambar berdampingan dan konfirmasi petugas; ke depan perlu mekanisme tambahan (mis. keyakinan per karakter, ambang lebih ketat untuk nama, atau perlakuan nama sebagai *uncertain* kecuali ada kesepakatan beberapa model).

## 15. Kesimpulan
Prototipe end-to-end berjalan dan logika non-HTR tervalidasi pada data sintetis. Klaim akurasi pembacaan tulisan tangan **belum dapat dibuat**. Risiko false-pass pada pembaca baseline terbukti tinggi (22/50).

## 16. Keterbatasan
Data sintetis (font, bukan tulisan tangan; huruf terpisah); degradasi terpisah jelas (IQA optimistis); val/test kecil (16 dokumen sumber, 12 profil, 1 dokumen tanpa tanda tangan di val+test per konfigurasi); skor kualitas dan ambang gerbang unggah ulang bersifat provisional; CLAHE hanya sedikit memulihkan kontras rendah; deteksi noise kurang stabil; belum ada tanda tangan nyata; TrOCR, dataset publik, dan tulisan tangan Indonesia belum dievaluasi. *[Rencana]* jalankan `notebooks/RxVision_AI_Research.ipynb` di Colab, kumpulkan data sesuai panduan, kalibrasi ulang ambang pada data manusia, evaluasi dengan selang kepercayaan.

## 17. Daftar pustaka (verifikasi detail sebelum publikasi)
- Li, M. dkk. (2023). TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models. AAAI. arXiv:2109.10282.
- Smith, R. (2007). An Overview of the Tesseract OCR Engine. ICDAR.
- Immerkaer, J. (1996). Fast Noise Variance Estimation. Computer Vision and Image Understanding, 64(2), 300–302.
- Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, 474–485.
- Pech-Pacheco, J. L. dkk. (2000). Diatom autofocusing in brightfield microscopy: a comparative study. ICPR.
- Dataset: RxHandBD (doi:10.17632/dsb5r6vskg.3); Image-to-Text Bilingual Dataset from Medical Prescriptions (doi:10.17632/tg2hm7n2bs.2); Curated Bangladesh-Based Prescription Dataset (doi:10.17632/k62rfd23kz.2); BHCP-DOC (l3i-share.univ-lr.fr/2025BHCP-DOC/).
- OpenCV dan Streamlit: dokumentasi resmi.
