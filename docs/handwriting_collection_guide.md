# Panduan Pengumpulan Data Tulisan Tangan Manusia — RxVision AI

Tujuan: membangun dataset **tulisan tangan Indonesia nyata** untuk melatih/menguji HTR dan mengevaluasi tujuh field administratif. Data ini yang akan menjadi dasar klaim akurasi; data sintetis digital tidak boleh dipakai untuk klaim tersebut.

## 1. Etika dan privasi (wajib)
- Semua identitas **fiktif**: nama dokter, nama pasien, usia, tanggal, SIP. Dilarang memakai data atau SIP dokter/pasien sungguhan.
- Tanda tangan: penulis membuat **coretan tanda tangan karangan** (bukan tanda tangan resmi miliknya).
- Penulis (relawan) menandatangani lembar persetujuan (consent) pemakaian tulisan untuk penelitian; penulis diberi ID anonim (`W01`, `W02`, ...). Simpan tabel nama↔ID terpisah dan terenkripsi, jangan dimasukkan ke repo.
- Jangan unggah dataset ke repo publik tanpa persetujuan semua penulis.

## 2. Target
| Item | Minimum | Ideal |
|---|---|---|
| Penulis (writer ID) | 10 | 15–30 |
| Dokumen per penulis | 4 | 8–10 |
| Total dokumen | 40 | 150+ |
Penulis sebaiknya bervariasi: usia, dominasi tangan, gaya (sambung/cetak/campuran), kecepatan menulis (normal vs terburu-buru seperti dokter). Pisahkan train/val/test **per penulis** (mis. 60/20/20 penulis), bukan per foto.

## 3. Format dokumen
- Gunakan kertas resep kosong (mis. A5 atau setengah A4), **tanpa kotak/kolom tetap**. Boleh kop surat fiktif.
- **Tata letak harus divariasikan antar dokumen**: urutan informasi, posisi nama dokter/SIP (kiri/tengah/kanan atas), posisi tanggal (atas/bawah), posisi tanda tangan (kiri/kanan bawah).
- Setiap dokumen berisi tujuh elemen: nama dokter, SIP, tanda tangan, nama pasien, usia, tanggal, jenis kelamin. Variasikan label (`Pasien`/`Nama`/`Pt.`; `Usia`/`Umur`/`th`; `JK`/`L/P`/`Laki-laki`/`Perempuan`; format tanggal `12/3/2026`, `12 Maret 2026`, `Jkt, 12-3-26`).
- Tambahkan 3–6 baris isi resep (`R/ ...`) sebagai pengganti obat generik, agar ada teks pengganggu realistis.
- **Sengaja kosongkan satu elemen** pada ~20–25% dokumen (negatif untuk uji screening). Catat elemen mana yang dikosongkan.
- Campuran huruf sambung dan cetak; sertakan tulisan "jelek" yang masih bisa dibaca manusia.

## 4. Pemotretan / pemindaian
Ambil foto dengan ponsel (bukan hanya scan). Untuk **setiap dokumen** ambil minimal 5 kondisi:
1. Normal (terang merata, tegak lurus).
2. Miring/perspektif (kamera ±10–20°).
3. Redup (cahaya ruangan rendah).
4. Pencahayaan tidak merata (bayangan tangan/lampu samping).
5. Sedikit blur (fokus kurang/gerak) — masih terbaca manusia.
Opsional: noise (ISO tinggi) dan kombinasi. Simpan JPG/PNG asli tanpa filter/beautify. Resolusi sisi pendek ≥ 1000 px. Catat perangkat dan kondisi pada kolom `image_condition`.

## 5. Ground truth
Satu baris per citra pada CSV/JSON (sama dengan `data/annotations/synthetic_annotations.csv`):
`document_id, image_id, image_path, writer_id, source=human_handwritten, image_condition, doctor_name, sip, signature_presence, patient_name, patient_age, prescription_date (ISO yyyy-mm-dd), patient_gender (L/P), field_present_*`, plus `bbox_<field>`.
- Transkripsi persis seperti ditulis untuk **nilai** (bukan label). Jika elemen kosong: string kosong dan `field_present=false`.
- Dua orang melakukan transkripsi independen; selisih diselesaikan oleh pihak ketiga (catat kesepakatan antar-anotator).

## 6. Bounding box
- Format `[x0, y0, x1, y1]` dalam piksel pada **citra asli** (bukan yang sudah diproses).
- Satu kotak untuk **nilai** tiap field (bukan labelnya) + satu kotak untuk **seluruh baris** (label+nilai) bila ada; kotak tanda tangan mengelilingi seluruh goresan.
- Alat yang disarankan: Label Studio atau CVAT (ekspor COCO/JSON), lalu konversi ke format proyek. Anotasi diperiksa 10% secara silang.
- Pada foto miring, anotasi dibuat pada foto miring tersebut (bukan pada versi diluruskan).

## 7. Kontrol kualitas
- Cek: setiap `document_id` ada di tepat satu split; tidak ada duplikasi antar-split; seluruh `writer_id` konsisten.
- Cek bahwa kondisi yang diberi label (mis. "blur") memang terlihat pada citra (sampel 10%).
- Dokumentasikan penulis (tanpa identitas), perangkat, tanggal pengumpulan, dan jumlah dokumen pada `docs/dataset_documentation.md`.

## 8. Pelaporan evaluasi
Laporkan hasil dataset ini **terpisah** dari dataset publik dan sintetis. Sertakan jumlah penulis/dokumen, CER/WER, exact match per field, dan interval kepercayaan (bootstrap per penulis) karena sampel kecil.
