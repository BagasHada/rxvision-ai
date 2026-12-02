"""Metrik evaluasi: CER, WER, exact match, P/R/F1 per field, deteksi tanda tangan, kelengkapan dokumen."""
import re
import numpy as np
from rapidfuzz.distance import Levenshtein

FIELDS = ["doctor_name", "sip", "signature", "patient_name", "patient_age", "prescription_date", "patient_gender"]
TEXT_FIELDS = [f for f in FIELDS if f != "signature"]

def norm(field, s):
    s = (s or "").strip()
    if field in ("doctor_name", "patient_name"):
        s = re.sub(r"^(dr|drg)\b\.?\s*", "", s, flags=re.I); s = re.sub(r"[^a-z ]", "", s.lower()); return re.sub(r"\s+", " ", s).strip()
    if field == "sip": return re.sub(r"\s+", "", s).upper()
    if field == "patient_age": return re.sub(r"\D", "", s)
    return s.upper() if field == "patient_gender" else s

def cer(refs, hyps):
    e = sum(Levenshtein.distance(r, h) for r, h in zip(refs, hyps)); n = sum(len(r) for r in refs)
    return e / n if n else float("nan")

def wer(refs, hyps):
    e = sum(Levenshtein.distance(r.split(), h.split()) for r, h in zip(refs, hyps)); n = sum(len(r.split()) for r in refs)
    return e / n if n else float("nan")

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p == p and r == r and p + r) else float("nan"); return p, r, f

def score_image(gt_fields, gt_present, pred_fields):
    """Per-field hasil satu citra: dict field -> dict(correct, tp, fp, fn, gt, pred, status)."""
    out = {}
    for f in FIELDS:
        pr = pred_fields[f]; present = gt_present[f]; det = pr["status"] == "detected"
        if f == "signature":
            ok = (present and det); gtv, pv = ("present" if present else ""), pr["value"]
        else:
            gtv = norm(f, gt_fields[f]["text"]); pv = norm(f, pr["value"]); ok = present and det and pv == gtv
        correct = ok if present else (not det)           # ekstraksi benar atau (field memang tidak ada & tidak diklaim terdeteksi)
        out[f] = dict(present=present, status=pr["status"], gt=gtv, pred=pv, conf=pr["confidence"], correct=bool(correct),
                      tp=int(ok), fp=int(det and not ok), fn=int(present and not ok))
    return out

def localization_coverage(gt_fields, line_boxes, M, thr=0.8):
    """Fraksi field (selain tanda tangan) yang bbox GT-nya tertutup >= thr oleh sebuah kotak baris prediksi."""
    hit = tot = 0
    for f in TEXT_FIELDS:
        b = gt_fields[f]["bbox"]
        if not b: continue
        poly = gt_fields[f].get("poly")
        P = np.hstack([np.array(poly, float), np.ones((4, 1))]) if poly else np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], float)
        pts = P @ np.asarray(M).T
        g = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()); ga = (g[2]-g[0]) * (g[3]-g[1]); tot += 1
        for (x0, y0, x1, y1) in line_boxes:
            iw = max(0, min(g[2], x1) - max(g[0], x0)); ih = max(0, min(g[3], y1) - max(g[1], y0))
            if ga > 0 and iw * ih / ga >= thr: hit += 1; break
    return hit, tot
