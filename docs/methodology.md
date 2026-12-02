# Metodologi RxVision AI

## Pipeline
1. **Akuisisi**: JPG/JPEG/PNG, validasi ekstensi, ukuran ≤15 MB, dan keterbacaan (`cv2.imdecode`).
2. **IQA** (`image_quality.py`): enam fitur dihitung pada citra yang dinormalkan (sisi panjang 1400 px):
   - blur = variansi Laplacian dinormalkan kuadrat kontras; kecerahan = persentil 90 (latar kertas); kontras relatif = (p98−p2)/p90;
   - noise = estimasi sigma Immerkaer dibagi kontras; ketidakmerataan = std/mean persentil-90 per blok 4×4;
   - skew = sudut koreksi yang memaksimalkan ketajaman profil proyeksi horizontal.
   Perbaikan penting: ukuran awal memakai rerata kecerahan sehingga kertas putih normal salah ditandai "overexposed"; diganti dengan kecerahan latar (p90) dan label overexposed dihapus (di luar 7 kondisi target).
3. **Kalibrasi ambang** (`scripts/calibrate_thresholds.py`): ambang dicari pada split **train** (titik tengah dataran F1 maksimum), dievaluasi pada val+test. Hasil: `outputs/evaluation/iqa_calibration.json`. Ambang gerbang "unggah ulang" (`reject_*`) bersifat PROVISIONAL (belum dikalibrasi terhadap keterbacaan manusia).
4. **Preprocessing adaptif**: hanya langkah yang direkomendasikan IQA (deskew, gamma, normalisasi latar, denoise NLM, CLAHE, unsharp). Koreksi perspektif hanya bila kontur dokumen 4 titik ditemukan. Binarisasi: Gaussian pre-blur + adaptive threshold (untuk lokalisasi; HTR memakai citra abu-abu hasil perbaikan).
5. **Lokalisasi** (`text_localization.py`): komponen tinta → dilasi horizontal skala tinggi-karakter → kotak baris. Tanpa template/kotak tetap (layout bebas).
6. **HTR**: backend dapat ditukar (Tesseract baseline, TrOCR, Oracle).
7. **Ekstraksi** (`field_extraction.py`): regex (SIP, tanggal, usia), kata kunci fuzzy (rapidfuzz), awalan "dr", dan relasi spasial (nama pasien tanpa label disimpulkan dari posisi di atas usia/jenis kelamin dan selalu berstatus *uncertain*). Status: detected / uncertain / not_detected; field tanpa bukti dikosongkan (tidak ditebak).
8. **Tanda tangan** (`signature_detection.py`): komponen tinta besar, terisolasi, berkepadatan rendah (fitur dari komponen mentah); skor → present/uncertain/not_detected. Hanya keberadaan.
9. **Screening**: logika AND; gerbang kualitas → "UNGGAH ULANG"; ada field non-detected → "PERLU PEMERIKSAAN PETUGAS"; semua detected → "LOLOS".

## Protokol evaluasi
- Split **per penulis/profil** (train 8, val 2, test 2 profil dari 12); satu dokumen sumber hanya berada di satu split.
- Ambang konfidensi 'terbaca' dipilih di **val** dengan prioritas meminimalkan *false-pass* (LOLOS padahal ada field salah/hilang), lalu memaksimalkan LOLOS benar. Pelaporan di **test**.
- Metrik: CER/WER per field (teks ternormalisasi), exact match, precision/recall/F1 (positif = status *detected* dengan nilai benar), deteksi tanda tangan, kelengkapan dokumen (matriks konfusi), cakupan lokalisasi (≥80% area GT field tertutup kotak baris).
- Tiga konfigurasi: Tesseract + preprocessing adaptif, Tesseract tanpa preprocessing (ablasi), Oracle (batas atas logika ekstraksi; **bukan HTR**).
- Hasil dipisah: sintetis digital (dijalankan), dataset publik (tidak dijalankan), tulisan tangan Indonesia (tidak tersedia).

## Keterbatasan metodologis
- Data sintetis = font + jitter per karakter, bukan tulisan tangan; pemisahan jenis degradasi pada augmentasi jelas, sehingga kinerja IQA dan lokalisasi cenderung optimistis.
- Tanda tangan sintetis berupa coretan acak sederhana; hanya segelintir dokumen tanpa tanda tangan.
- Val/test kecil (16 dokumen sumber per split): selisih kecil antar konfigurasi tidak bermakna statistik.
- Skor kualitas gambar bersifat provisional (bobot sama rata).
