"""Stage 8 - Screening administratif (logika AND). Bukan keputusan klinis/apoteker."""
LOLOS = "LOLOS SKRINING ADMINISTRASI"
PERLU = "PERLU PEMERIKSAAN PETUGAS"
ULANG = "GAMBAR TIDAK DAPAT DIPROSES — PERLU UNGGAH ULANG"
NAMES = {"doctor_name": "Nama dokter", "sip": "SIP dokter", "signature": "Tanda tangan dokter", "patient_name": "Nama pasien",
         "patient_age": "Usia pasien", "prescription_date": "Tanggal resep", "patient_gender": "Jenis kelamin pasien"}
DISCLAIMER = "Lolos skrining hanya berarti informasi administratif terdeteksi dan terbaca; bukan persetujuan klinis atau keputusan akhir apoteker."

def screen(quality, fields):
    if not quality.processable:
        return dict(decision=ULANG, reasons=["Kualitas gambar tidak memadai (rekomendasi: unggah ulang)"], disclaimer=DISCLAIMER)
    bad = [(k, v) for k, v in fields.items() if v["status"] != "detected"]
    if not bad:
        return dict(decision=LOLOS, reasons=["Ketujuh elemen terdeteksi dan terbaca"], disclaimer=DISCLAIMER)
    reasons = [f"{NAMES[k]}: {'tidak ditemukan' if v['status']=='not_detected' else 'terdeteksi tetapi tidak pasti'} — {v['reason']}" for k, v in bad]
    return dict(decision=PERLU, reasons=reasons, disclaimer=DISCLAIMER)
