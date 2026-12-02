"""Stage 7 - Deteksi KEBERADAAN area tanda tangan (heuristik CV). Bukan verifikasi keaslian.
Fitur: komponen tinta besar, terisolasi, berkepadatan rendah (goresan panjang), prior posisi bawah halaman.
Skor -> present / uncertain / not_detected. Ambang dikalibrasi di data sintetis; BELUM divalidasi pada tanda tangan nyata."""
import cv2, numpy as np

PRESENT_T, UNCERTAIN_T = 0.70, 0.50

def detect_signature(binary):
    H, W = binary.shape
    raw = (255 - binary)
    n0, lab0, st0, ce0 = cv2.connectedComponentsWithStats(raw, connectivity=8)
    keep = [j for j in range(1, n0) if st0[j, 4] >= 20]
    ink = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    best = dict(score=0.0, bbox=None)
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if w < 0.10 * W or h < 0.04 * H: continue
        n_raw = sum(1 for j in keep if x <= ce0[j][0] <= x + w and y <= ce0[j][1] <= y + h)   # jumlah komponen tinta mentah di dalam kandidat
        if n_raw == 0: continue
        pix = int((raw[y:y + h, x:x + w] > 0).sum()); fill = pix / float(w * h)
        s_size = min(w / (0.18 * W), 1) * min(h / (0.07 * H), 1)
        s_fill = 1.0 if fill < 0.20 else max(0.0, 1 - (fill - 0.20) / 0.30)
        s_pos = 0.4 + 0.6 * (y + h / 2) / H
        s_iso = 1 / (1 + max(n_raw - 3, 0) / 2.0)      # tanda tangan: sedikit komponen; blok teks: banyak komponen huruf
        score = 0.30 * s_size + 0.25 * s_fill + 0.10 * s_pos + 0.35 * s_iso
        if score > best["score"]:
            best = dict(score=float(score), bbox=[int(x), int(y), int(x + w), int(y + h)],
                        detail=dict(size=round(s_size, 2), fill=round(fill, 3), pos=round(s_pos, 2), n_raw=n_raw, isolation=round(s_iso, 2)))
    sc = best["score"]
    status = "present" if sc >= PRESENT_T else ("uncertain" if sc >= UNCERTAIN_T else "not_detected")
    reason = {"present": "Area goresan besar & terisolasi terdeteksi", "uncertain": "Ada area kandidat, bukti kurang kuat",
              "not_detected": "Tidak ada area goresan yang memenuhi kriteria"}[status]
    return dict(status=status, score=round(sc, 3), bbox=best["bbox"] if status != "not_detected" else None, reason=reason)
