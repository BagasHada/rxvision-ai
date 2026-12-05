# RxVision AI — laporan uji patch konservatif

Tanggal pembuatan: 5 Desember 2026

## Cakupan yang diuji

Unit test sintetis untuk aturan ekstraksi dan perilaku deteksi tanda tangan:

1. Kata `Dokter` tidak boleh otomatis menjadi nama pasien.
2. Nilai nama pasien hanya diterima ketika berpasangan dengan label pasien.
3. `SIPA` tidak boleh dipakai sebagai SIP dokter.
4. Tanggal tanpa label resep tidak boleh otomatis menjadi tanggal resep.
5. Tanggal berlabel resep dapat dipetakan jika format tanggal valid.
6. Tanggal lahir pada label gabungan `Tanggal Lahir, Umur` tidak boleh salah dibaca sebagai usia.
7. Deteksi tanda tangan otomatis harus `uncertain` sampai classifier tervalidasi.

## Hasil

`7 passed` pada `python -m pytest -q tests`.

`py_compile` berhasil untuk `app.py`, `src/field_extraction.py`, dan `src/signature_detection.py`.

## Interpretasi dan keterbatasan

- Ini adalah uji unit logika dengan data sintetis, bukan benchmark OCR/HTR pada foto resep.
- Tidak ada angka CER/WER baru yang diklaim.
- Tidak ada precision/recall tanda tangan yang diklaim karena belum tersedia kumpulan label tanda tangan ada/tidak ada yang memadai dan terverifikasi.
- Deteksi tanda tangan otomatis sengaja dinonaktifkan sementara; petugas harus mengonfirmasi secara visual. Ini mengurangi false positive, tetapi bukan peningkatan model klasifikasi.
- Tesseract tetap baseline OCR cetak. HTR tulisan tangan Indonesia masih memerlukan dataset domain-spesifik dan evaluasi terpisah.
