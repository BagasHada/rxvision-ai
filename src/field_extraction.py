"""Stage 6 - Ekstraksi 6 field teks dari baris hasil HTR (keyword fuzzy + regex + hubungan spasial).
Status: detected | uncertain | not_detected. Tidak menebak: bila tidak ada bukti, nilai dikosongkan."""
import re
from datetime import date
from rapidfuzz import fuzz

CONF_OK = 0.60       # di bawah ini => uncertain (dikalibrasi per backend di scripts/run_evaluation.py)
MONTHS = {"januari":1,"februari":2,"maret":3,"april":4,"mei":5,"juni":6,"juli":7,"agustus":8,"september":9,"oktober":10,"november":11,"desember":12}
LABELS = {"patient_name": ["pasien", "nama", "pt", "pas"], "patient_age": ["usia", "umur"],
          "patient_gender": ["jk", "jenis kelamin", "sex", "kelamin"], "doctor_name": ["dokter"]}
GENDER = {"l": "L", "p": "P", "laki-laki": "L", "laki": "L", "pria": "L", "perempuan": "P", "wanita": "P", "lk": "L", "pr": "P"}

def _strip(t): return re.sub(r"\s+", " ", t).strip()
def _label_split(line, labels, thr=80):
    """Jika token awal mirip label -> (True, sisa teks)."""
    m = re.match(r"^\W*([A-Za-z.]+(?: [A-Za-z]+)?)\W*[:.]?\s*(.*)$", line)
    if not m: return False, line
    for cand in (m.group(1).split(" ")[0], m.group(1)):
        c = cand.strip(".").lower()
        if any(fuzz.ratio(c, l) >= thr for l in labels):
            rest = line[len(cand):] if line.lower().startswith(cand.lower()) else m.group(2)
            return True, _strip(rest.lstrip(" :.-"))
    return False, line

def _res(status, value, conf, reason, idx=None, box=None):
    return dict(status=status, value=value, confidence=round(float(conf), 3), reason=reason, line_index=idx, bbox=box)

def parse_date(t):
    t = t.lower()
    m = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4}|\d{2})", t)
    if m: d, mo, y = int(m[1]), int(m[2]), int(m[3])
    else:
        m = re.search(r"(\d{1,2})\s+([a-z]{3,9})\s+(\d{4})", t)
        if not m: return None
        names = list(MONTHS); best = max(names, key=lambda n: fuzz.ratio(m[2], n))
        if fuzz.ratio(m[2], best) < 75: return None
        d, mo, y = int(m[1]), MONTHS[best], int(m[3])
    if y < 100: y += 2000
    try: return date(y, mo, d).isoformat()
    except ValueError: return None

SIP_FULL = re.compile(r"\b(\d{2,4})\s*/\s*(\d{3,5})\s*/\s*([A-Za-z]{3,12})\s*/\s*(\d{4})\b")

def extract_fields(lines, conf_ok=CONF_OK, sig=None):
    """lines: list[dict(text, conf, bbox)]; sig: hasil detect_signature. Return dict 7 field."""
    out, used = {}, set()
    # SIP (berbasis konten)
    for i, L in enumerate(lines):
        m = SIP_FULL.search(L["text"])
        if m or re.search(r"s\W?i\W?p", L["text"], re.I):
            if m:
                v = f"{m[1]}/{m[2]}/{m[3].upper()}/{m[4]}"
                out["sip"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", v, L["conf"],
                                  "Pola nomor SIP lengkap ditemukan" + ("" if L["conf"] >= conf_ok else " tetapi keyakinan HTR rendah"), i, L["bbox"])
            else:
                out["sip"] = _res("uncertain", "", L["conf"], "Kata 'SIP' terbaca tetapi nomor tidak utuh", i, L["bbox"])
            used.add(i); break
    # tanggal (berbasis konten)
    for i, L in enumerate(lines):
        if i in used: continue
        iso = parse_date(L["text"])
        if iso:
            out["prescription_date"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", iso, L["conf"],
                                            "Format tanggal valid" + ("" if L["conf"] >= conf_ok else "; keyakinan HTR rendah"), i, L["bbox"])
            used.add(i); break
    # dokter: awalan dr / dokter
    for i, L in enumerate(lines):
        if i in used: continue
        t = L["text"]; m = re.match(r"^\W*(dr|drg|dokter)\b[.:\s]*(.+)$", t, re.I)
        if not m:
            ok, rest = _label_split(t, ["dokter"]);  m = ok and re.match(r"^(.+)$", rest)
            name = rest if ok else None
        else: name = m.group(2)
        if name:
            name = re.split(r",|\bSp\b", name)[0]; name = re.sub(r"[^A-Za-z .'-]", "", name).strip(" .")
            if len(name.split()) >= 2:
                out["doctor_name"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", name, L["conf"], "Awalan 'dr/dokter' + nama", i, L["bbox"])
                used.add(i); break
    # usia
    for i, L in enumerate(lines):
        if i in used: continue
        ok, rest = _label_split(L["text"], LABELS["patient_age"]); m = None
        if ok: m = re.search(r"\b(\d{1,3})\b", rest)
        else:
            m = re.match(r"^\W*(\d{1,3})\s*(tahun|thn|th|yo)\b", L["text"], re.I)
        if m and 0 <= int(m.group(1)) <= 120:
            out["patient_age"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", str(int(m.group(1))), L["conf"],
                                      "Label usia + angka" if ok else "Angka + satuan tahun", i, L["bbox"]); used.add(i); break
    # jenis kelamin
    for i, L in enumerate(lines):
        if i in used: continue
        ok, rest = _label_split(L["text"], LABELS["patient_gender"])
        if ok:
            tok = rest.lower().strip(" .()")
            g = GENDER.get(tok) or GENDER.get(max(GENDER, key=lambda k: fuzz.ratio(tok, k)) if tok and max(fuzz.ratio(tok, k) for k in GENDER) >= 85 else "")
            if g:
                out["patient_gender"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", g, L["conf"], "Label jenis kelamin + nilai", i, L["bbox"]); used.add(i); break
    # nama pasien: label; fallback spasial (baris tepat di atas baris usia/gender)
    for i, L in enumerate(lines):
        if i in used: continue
        ok, rest = _label_split(L["text"], LABELS["patient_name"])
        rest = re.sub(r"[^A-Za-z .'-]", "", rest).strip()
        if ok and len(rest) >= 3:
            out["patient_name"] = _res("detected" if L["conf"] >= conf_ok else "uncertain", rest, L["conf"], "Label nama/pasien + teks", i, L["bbox"]); used.add(i); break
    if "patient_name" not in out:
        anchors = [out[k]["line_index"] for k in ("patient_age", "patient_gender") if k in out]
        if anchors:
            j = min(anchors) - 1
            while j >= 0 and j in used: j -= 1
            if j >= 0 and re.fullmatch(r"[A-Za-z .'-]{4,}", lines[j]["text"].strip()):
                L = lines[j]; out["patient_name"] = _res("uncertain", L["text"].strip(), min(L["conf"], 0.5),
                                                          "Disimpulkan dari posisi (tanpa label) — perlu verifikasi petugas", j, L["bbox"])
    for f in ("doctor_name", "sip", "patient_name", "patient_age", "prescription_date", "patient_gender"):
        out.setdefault(f, _res("not_detected", "", 0.0, "Tidak ada baris yang memenuhi pola/kata kunci"))
    s = sig or dict(status="not_detected", score=0, bbox=None, reason="Modul tanda tangan tidak dijalankan")
    out["signature"] = _res({"present": "detected", "uncertain": "uncertain", "not_detected": "not_detected"}[s["status"]],
                            "present" if s["status"] == "present" else "", s["score"], s["reason"], None, s["bbox"])
    return out
