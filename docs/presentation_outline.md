# Outline Presentasi RxVision AI (12 slide)
1. **Latar belakang** — foto resep fisik, pemeriksaan manual, variasi kondisi.
2. **Rumusan masalah** — layout bebas, kualitas beragam, risiko meloloskan resep tidak lengkap.
3. **Tujuan** — 7 elemen administratif; bukan keputusan klinis.
4. **Inovasi & kontribusi** — IQA + preprocessing adaptif, pipeline layout-bebas, screening transparan, evaluasi false-pass.
5. **Kerangka penelitian** — audit dataset → sintetis → modul → evaluasi → Colab/TrOCR (rencana).
6. **Dataset** — 4 dataset publik (tidak memuat 7 elemen, tidak berbahasa Indonesia; belum terunduh); 96 dokumen sintetis digital (bukan tulisan tangan); panduan koleksi manusia.
7. **Arsitektur teknis** — 8 tahap + backend HTR dapat ditukar.
8. **Image processing** — fitur IQA, kalibrasi (kasus kertas putih), ablasi: noise +0,67, skew +0,41, combined +0,79.
9. **HTR & ekstraksi** — Tesseract baseline vs Oracle; TrOCR belum dijalankan; status detected/uncertain/not_detected.
10. **Prototipe** — demo Streamlit: unggah → kualitas → ekstraksi → screening → koreksi → ekspor.
11. **Hasil eksperimen** — Oracle 100%, Tesseract+adaptif exact match 0,67–0,98; false-pass 22/50; sumber: salah baca nama yang "yakin". Semua pada sintetis digital.
12. **Kesimpulan & keterbatasan** — logika tervalidasi, HTR belum; langkah: Colab TrOCR, data tulisan tangan manusia, kalibrasi ulang.
