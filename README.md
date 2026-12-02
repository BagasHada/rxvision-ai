# RxVision AI

Prototype skrining **informasi administratif** foto resep fisik: kualitas gambar → preprocessing adaptif → lokalisasi tulisan → pengenalan teks (HTR) → ekstraksi 7 elemen → skrining.
Tujuh elemen: nama dokter, SIP, tanda tangan (hanya keberadaan), nama pasien, usia, tanggal resep, jenis kelamin.

> **Bukan alat keputusan klinis.** "LOLOS SKRINING ADMINISTRASI" hanya berarti elemen administratif terdeteksi dan terbaca. Sistem tidak memverifikasi keaslian tanda tangan atau status SIP, dan tidak menilai isi obat/dosis.

## Status jujur proyek
| Komponen | Status |
|---|---|
| IQA, preprocessing, lokalisasi, ekstraksi, tanda tangan, screening, evaluasi | Berjalan & teruji (data sintetis digital) |
| Streamlit | Berjalan; alur diuji dengan Streamlit AppTest |
| **HTR dengan TrOCR** | Kode siap (`TrOCRBackend`), **belum dijalankan** (HuggingFace diblokir di lingkungan pengembangan). Jalankan `notebooks/RxVision_AI_Research.ipynb` di Colab |
| Dataset publik (RxHandBD dll.) | Metadata diverifikasi; **belum diunduh** (`scripts/download_dataset.py` belum teruji) |
| Data tulisan tangan manusia Indonesia | **Belum ada**; lihat `docs/handwriting_collection_guide.md` |
| Klaim akurasi pada tulisan tangan | **Tidak ada.** Semua angka evaluasi berasal dari sintetis digital (font + jitter) dan tidak representatif |

## Menjalankan
```bash
pip install -r requirements.txt          # + sudo apt install tesseract-ocr
# (data sintetis sudah ada; untuk membuat ulang)
python scripts/generate_synthetic_data.py 96
python scripts/augment_images.py
python scripts/create_annotations.py
python scripts/calibrate_thresholds.py   # kalibrasi ambang IQA (split train)
python scripts/run_evaluation.py         # ~17 menit pada 1 CPU; hasil -> outputs/evaluation, outputs/figures
streamlit run app.py
```
Backend HTR: `TesseractBackend` (baseline cetak, default), `TrOCRBackend` (pretrained handwritten; butuh torch+transformers, disarankan Colab GPU), `OracleBackend` (hanya uji logika ekstraksi, memakai teks GT).

## Struktur
`src/` modul inti · `scripts/` data & evaluasi · `data/` (`synthetic`, `annotations`, `public` kosong) · `outputs/` hasil · `docs/` dokumentasi · `notebooks/` Colab · `app.py` Streamlit.
Perbedaan dari struktur awal: ditambah `src/pipeline.py`, `scripts/calibrate_thresholds.py`, `scripts/run_evaluation.py`, `scripts/test_signature.py`, `docs/handwriting_collection_guide.md` (alasan: integrasi, kalibrasi, evaluasi, dan panduan data diperlukan oleh arahan penelitian).

## Pengujian
Tidak ada suite unit-test terpisah; validasi melalui `scripts/run_evaluation.py`, `scripts/test_signature.py`, dan Streamlit AppTest (alur upload/sample → hasil → koreksi → ekspor).

## Catatan paket ZIP
Paket ini hanya menyertakan citra sintetis **val+test** (256 berkas) agar ringan untuk Colab. Citra train dan PNG bersih tidak disertakan; buat ulang dengan `generate_synthetic_data.py 96` → `augment_images.py` → `create_annotations.py` (deterministik, seed tetap). `scripts/calibrate_thresholds.py` memerlukan citra train, sehingga hanya berjalan setelah regenerasi. Ambang hasil kalibrasi sudah tersimpan di `src/iqa_thresholds.json`.
