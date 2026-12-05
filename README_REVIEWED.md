# RxVision AI — reviewed safety patch

Patch ini melanjutkan repository `BagasHada/rxvision-ai`; bukan proyek baru. File lama dan eksperimen tidak dihapus.

## Perubahan utama
- Ekstraksi field kini memerlukan label eksplisit dan/atau pasangan spasial yang dekat. Tidak ada fallback generik dari kata `Nama`/`Dokter` ke nama pasien.
- SIPA dikecualikan dari SIP dokter. SIP tanpa nomor lengkap menjadi `uncertain`.
- Tanggal tidak diambil dari tanggal bebas; harus berdekatan dengan label tanggal resep/pembuatan.
- Usia dan jenis kelamin harus memiliki label yang relevan.
- Deteksi tanda tangan otomatis dinonaktifkan sementara. Heuristik lama terbukti menghasilkan false positive pada binder, garis formulir, bayangan, dan area identitas. Tanda tangan harus dikonfirmasi petugas.
- Confidence OCR dan confidence ekstraksi dipisahkan.
- Aplikasi menerima beberapa file, memisahkan hasil otomatis dari koreksi petugas, dan mengekspor JSON/CSV.
- Semua unggahan diproses di memori aplikasi; file tidak ditulis ke disk oleh app.

## Batas evaluasi
Unit tests mencakup lima kasus logika ekstraksi sintetis. Ini bukan evaluasi akurasi OCR/HTR pada resep nyata. Belum ada dataset berlabel yang memadai untuk menghitung CER/WER atau precision/recall tanda tangan setelah patch. Jangan menyebut patch ini meningkatkan akurasi HTR sebelum uji terukur dilakukan.

## Penerapan ke repository
Salin file berikut ke repository yang sudah ada, pertahankan semua file eksperimen:
- `app.py`
- `requirements.txt`
- `packages.txt`
- `src/field_extraction.py`
- `src/signature_detection.py`
- `tests/test_field_extraction.py`

Lalu jalankan `pytest -q`. Untuk Streamlit Community Cloud, entrypoint `app.py`, branch `main`, dan tambahkan `packages.txt` agar Tesseract tersedia.

## Catatan deployment
Patch ini menyiapkan aplikasi untuk deployment, tetapi tidak dapat mengotorisasi akun GitHub/Streamlit pengguna atau menerbitkan URL atas nama pengguna. URL publik hanya boleh dinyatakan aktif setelah proses deploy dan pemeriksaan URL dari akun Streamlit.
