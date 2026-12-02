# RxVision AI — Paket demo Bahasa Indonesia

Aplikasi prototipe skrining **administratif** resep fisik. Paket ini mengadaptasi proyek RxVision-AI yang sudah ada; bukan model HTR Indonesia yang telah tervalidasi.

## Apa yang bisa dicoba

- Unggah foto JPG/JPEG/PNG.
- Pemeriksaan kualitas gambar dan preprocessing.
- Lokalisasi baris teks dan OCR.
- Ekstraksi tujuh elemen administratif: nama dokter, SIP dokter, keberadaan tanda tangan, nama pasien, usia, tanggal resep, dan jenis kelamin.
- Koreksi manual oleh petugas dan ekspor JSON/CSV.
- Tesseract diatur untuk memakai bahasa `ind+eng` bila model bahasa Indonesia tersedia.
- TrOCR pretrained dapat dipilih bila dependensinya dipasang; hasilnya eksperimental untuk tulisan tangan Indonesia.

## Batasan yang wajib disebutkan

1. Tesseract adalah OCR teks cetak, bukan HTR tulisan tangan bebas.
2. `microsoft/trocr-base-handwritten` bukan model yang dilatih khusus pada resep atau tulisan tangan Indonesia. Hasilnya bisa keliru.
3. Deteksi tanda tangan hanya indikasi keberadaan coretan/area tanda tangan; bukan verifikasi keaslian.
4. Pola SIP hanya ekstraksi/pemeriksaan format; bukan verifikasi status izin praktik.
5. Semua hasil nama dokter dan pasien wajib dikonfirmasi petugas. Nilai yang tidak terbaca tidak boleh ditebak.
6. Status `LOLOS SKRINING ADMINISTRASI` adalah hasil prototipe dan tidak menggantikan pemeriksaan petugas atau keputusan klinis/apoteker.
7. Dataset sintetis bawaan dibuat dari font/augmentasi; bukan bukti akurasi pada tulisan tangan manusia.
8. Jangan gunakan atau unggah resep asli yang berisi data pasien tanpa izin yang sah dan de-identifikasi terlebih dahulu.

## Menjalankan di Windows

### 1. Pasang Python

Gunakan Python 3.10 atau 3.11 (64-bit). Saat instalasi, centang **Add Python to PATH**.

### 2. Pasang Tesseract OCR

Pasang Tesseract OCR untuk Windows. Pastikan data bahasa Indonesian (`ind`) dan English (`eng`) tersedia. Jika bahasa `ind` tidak tersedia, aplikasi akan memakai bahasa yang tersedia (biasanya `eng`) dan kemampuan membaca teks Indonesia akan lebih terbatas.

### 3. Jalankan aplikasi

Ekstrak ZIP, buka folder `RxVision-AI`, lalu klik dua kali `JALANKAN_RXVISION.bat`.

Atau lewat Command Prompt:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Browser akan membuka aplikasi di `http://localhost:8501`.

## Menjalankan di Google Colab

Notebook Colab lama tidak wajib untuk mencoba demo Streamlit di komputer lokal. Untuk pengembangan model/TrOCR dengan GPU, gunakan Colab terpisah dan simpan checkpoint ke Drive.

## Contoh uji

Pilih contoh sintetis dari sidebar untuk memeriksa alur aplikasi. Contoh tersebut adalah dokumen digital sintetis, bukan tulisan tangan manusia. Setelah itu coba foto resep fiktif yang sudah dianonimkan.

## Menjalankan aplikasi melalui Google Colab

Gunakan notebook `notebooks/RxVisionAI_Colab_Demo.ipynb`. Unggah notebook tersebut ke Colab, jalankan sel dari atas ke bawah, lalu unggah ZIP paket aplikasi ketika diminta. Notebook memasang Tesseract beserta bahasa Indonesia dan Inggris, memasang library Python, memeriksa modul, dan menjalankan Streamlit.

Notebook memerlukan koneksi internet Colab untuk memasang paket. Sesi Colab gratis dapat terputus atau memiliki batas waktu; simpan hasil penting ke Drive bila diperlukan.
