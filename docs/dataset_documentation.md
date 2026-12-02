# Dokumentasi Dataset RxVision AI — Audit Fase 1

Tanggal audit: 29 November 2026. Metadata diverifikasi langsung dari halaman sumber. **Tidak ada dataset yang berhasil diunduh pada audit ini** (lihat bagian Akses).

| # | Dataset | Isi | Bahasa | Lisensi | Anotasi | Tingkat | Status unduhan |
|---|---------|-----|--------|---------|---------|---------|----------------|
| 1 | RxHandBD (doi:10.17632/dsb5r6vskg.3, Mar 2026) | 5.578 citra kata terpotong (512x512, jpg); split 80/20 (4.463 train / 1.115 test); 1.559 kosakata unik; tersedia versi Raw dan ML | Terutama istilah obat/dosis (Latin) | CC BY 4.0 | train_labels.csv, test_labels.csv (label kata) | Word-level | Belum diunduh (host diblokir sandbox) |
| 2 | Image-to-Text Bilingual (doi:10.17632/tg2hm7n2bs.2, Jan 2026) | 1.000 citra resep tulisan tangan utuh | Bangla + Inggris | CC BY 4.0 | annotations.csv (teks per resep); identitas pasien dihitamkan | Whole-document | Belum diunduh |
| 3 | Curated Bangladesh-Based (doi:10.17632/k62rfd23kz.2, Mar 2026) | 200 citra resep (cetak & tulisan tangan), de-identifikasi | Bangla, Inggris, campuran | CC BY 4.0 | YOLO bbox hanya untuk **nama obat**; nama dokter, tanda tangan, no. registrasi dihapus | Detection | Belum diunduh |
| 4 | BHCP-DOC (ICPR 2026 Workshops) | 893 resep nyata, 208 dokter, 11.008 baris teks | Inggris + Urdu | Hanya riset non-komersial; **akses lewat email** ke l3i-pn@univ-lr.fr; dilarang redistribusi | VIA JSON (region + atribut bahasa, obat, dosis, dll.) + split baris | Line-level & dokumen | Tidak bisa diunduh langsung (perlu permintaan) |

## Temuan penting
1. **Tidak ada dataset publik yang memiliki ketujuh field administratif RxVision** (nama dokter, SIP, tanda tangan, nama pasien, usia, tanggal, jenis kelamin). Dataset 1–4 sengaja menghapus/menghitamkan identitas pasien/dokter, tanda tangan, dan no. registrasi. Maka dataset publik hanya cocok untuk: melatih/menguji HTR pada tulisan dokter (kata/baris), dan menguji lokalisasi teks. Evaluasi tujuh field harus memakai data sintetis / tulisan tangan Indonesia yang dikumpulkan sendiri.
2. **Tidak ada bahasa Indonesia** pada keempat dataset. Transfer ke tulisan tangan Indonesia belum teruji.
3. Hanya RxHandBD, dataset 2, dan dataset 3 berlisensi CC BY 4.0 (wajib atribusi). BHCP-DOC dibatasi ketat.

## Akses
Sandbox pengembangan ini hanya mengizinkan domain tertentu (PyPI, GitHub, npm, dll.). `data.mendeley.com`, `l3i-share.univ-lr.fr`, `huggingface.co`, dan `zenodo.org` memberi kode 000 (diblokir). Karena itu unduhan harus dilakukan di Google Colab/mesin lokal via `scripts/download_dataset.py` (belum ditulis).

---
## Dataset sintetis digital (dibuat di proyek ini)
**Label sumber: `synthetic_digital`. Bukan tulisan tangan manusia.** Dibuat oleh `scripts/generate_synthetic_data.py` (seed 2026).
- 96 dokumen resep fiktif; teks dirender dengan 5 font (Comic Relief, DejaVu Serif/Sans Oblique, Liberation Serif Italic/Sans Narrow Italic) dengan jitter rotasi/baseline per karakter, 12 profil gaya `SYN01–SYN12` (**profil, bukan penulis manusia**).
- Layout bebas: posisi blok dokter/SIP, tanggal, pasien, dan tanda tangan diacak; label bervariasi (`Pasien/Nama/Pt.`, `Usia/Umur/th`, `JK/Sex/Jenis kelamin`, format tanggal berbeda); baris obat sebagai pengganggu; anti tumpang-tindih. Semua nama/SIP fiktif; obat memakai nama generik.
- Tanda tangan = coretan kurva acak (bukan tanda tangan siapa pun). Sekitar sepertiga dokumen sengaja kehilangan satu dari tujuh elemen (negatif untuk screening); hanya sedikit yang kehilangan tanda tangan.
- Augmentasi OpenCV (`augment_images.py`): normal, skew (±4–10°), low_illumination, blur, noise, low_contrast, uneven_lighting, combined → 768 citra. Bbox/poligon GT ditransformasi untuk skew.
- Anotasi: `data/annotations/synthetic_images.json` dan `synthetic_annotations.csv` (document_id, image_path, writer_id, field teks, signature_presence, bbox tiap field, image_condition, split). Split per profil: train SYN01–08, val SYN09–10, test SYN11–12 (satu dokumen sumber → satu split; diverifikasi).
**Keterbatasan:** font bukan tulisan tangan; huruf terpisah (tidak bersambung); degradasi sintetis terpisah jelas; tanda tangan sangat sederhana. Gunakan hanya untuk pengembangan dan uji alur.
