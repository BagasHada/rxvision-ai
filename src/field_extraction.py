"""Conservative administrative field extraction for RxVision AI.

OCR confidence is not treated as semantic confidence. Values are only accepted
when an explicit label or a tightly constrained spatial relationship exists.
"""
from __future__ import annotations
import re
from datetime import date
from rapidfuzz import fuzz

CONF_OK = 0.60
MONTHS = {"januari":1,"februari":2,"maret":3,"april":4,"mei":5,"juni":6,"juli":7,"agustus":8,"september":9,"oktober":10,"november":11,"desember":12}

NAMES = {
    "doctor_name": "Nama dokter", "sip": "SIP dokter", "signature": "Tanda tangan dokter",
    "patient_name": "Nama pasien", "patient_age": "Usia pasien",
    "prescription_date": "Tanggal resep", "patient_gender": "Jenis kelamin pasien",
}

def _norm(s: str) -> str:
    s = (s or "").lower().replace("：", ":")
    s = re.sub(r"[^a-z0-9/.-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _bbox(line):
    b = line.get("bbox")
    if not b or len(b) != 4: return None
    try: return tuple(float(x) for x in b)
    except Exception: return None

def _res(status, value="", conf=0.0, reason="", idx=None, box=None, extraction_conf=None):
    return {"status":status, "value":value, "confidence":round(float(conf),3),
            "ocr_confidence":round(float(conf),3),
            "extraction_confidence":round(float(extraction_conf if extraction_conf is not None else conf),3),
            "reason":reason, "line_index":idx, "bbox":list(box) if box else None}

def _status(conf, conf_ok):
    return "detected" if conf >= conf_ok else "uncertain"

def _label_kind(text):
    n = _norm(text)
    # Exact/near-exact anchors; deliberately do not treat generic "nama" as a field label.
    if re.search(r"\bnama\s+pasien\b|\bpasien\b", n): return "patient_name"
    if re.fullmatch(r"pro", n): return "patient_name"
    if re.search(r"\bnama\s+dokter\b|\bdari\s+dokter\b", n): return "doctor_name"
    if re.search(r"\bsip\s*a\b", n): return "sipa"
    if re.search(r"\bsip\b", n): return "sip"
    if re.search(r"tanggal\s*(resep|pembuatan|dibuat)|\bdibuat\s*tanggal\b", n): return "prescription_date"
    if re.search(r"\b(usia|umur)\b", n): return "patient_age"
    if re.search(r"jenis\s*kelamin|\bkelamin\b|\bsex\b", n): return "patient_gender"
    if re.search(r"tanggal\s*lahir", n): return "dob"
    return None

def _parse_date(text):
    t = (text or "").lower()
    m = re.search(r"(?<!\d)(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{2,4})(?!\d)", t)
    if m:
        d, mo, y = map(int, m.groups())
        if y < 100: y += 2000
        try: return date(y,mo,d).isoformat()
        except ValueError: return None
    m = re.search(r"(?<!\d)(\d{1,2})\s+([a-z]{3,12})\s+(\d{4})(?!\d)", t)
    if m:
        d = int(m[1]); month = max(MONTHS, key=lambda x:fuzz.ratio(m[2],x))
        if fuzz.ratio(m[2],month) >= 82:
            try: return date(int(m[3]),MONTHS[month],d).isoformat()
            except ValueError: pass
    return None

def _near_value(lines, anchor_idx, field, max_dy=90):
    """Choose a separate value line to the right of or just below a label.
    Never jumps across a different field label. Returns (index, text, spatial_score).
    """
    a = lines[anchor_idx]; ab = _bbox(a)
    if not ab: return None
    ax0,ay0,ax1,ay1 = ab; ah=max(ay1-ay0,1); acy=(ay0+ay1)/2
    candidates=[]
    for j,L in enumerate(lines):
        if j==anchor_idx: continue
        b=_bbox(L)
        if not b: continue
        x0,y0,x1,y1=b; cy=(y0+y1)/2
        if _label_kind(L.get("text","")) not in (None, field): continue
        # Same row to the right, or immediately following row aligned to label/value column.
        right = x0 >= ax1-5 and abs(cy-acy) <= max(ah*1.25, 28)
        below = y0 >= ay1-2 and (y0-ay1) <= max_dy and x0 >= ax0-15
        if not (right or below): continue
        txt=(L.get("text") or "").strip()
        if not txt or len(txt) < 2: continue
        # Exclude obvious labels, headings and medicine area.
        if _label_kind(txt) is not None: continue
        dy=abs(cy-acy) if right else (y0-ay1)*1.4
        dx=max(0,x0-ax1) if right else abs(x0-ax0)*0.15
        score=1.0/(1.0+dy/max(ah,20)+dx/max(ax1-ax0,60))
        candidates.append((score,j,txt))
    if not candidates: return None
    candidates.sort(reverse=True)
    best=candidates[0]
    # Reject ambiguous candidates with near-identical spatial scores.
    if len(candidates)>1 and candidates[1][0] > best[0]*0.92: return None
    return best[1],best[2],best[0]

def extract_fields(lines, conf_ok=CONF_OK, sig=None):
    out={}; anchors={}
    for i,L in enumerate(lines):
        kind=_label_kind(L.get("text",""))
        if kind and kind not in anchors: anchors[kind]=i

    # Doctor name: explicit dr./drg. prefix or explicit doctor label + spatial value.
    doctor_candidates=[]
    for i,L in enumerate(lines):
        t=(L.get("text") or "").strip()
        m=re.match(r"^\s*(drg?|dokter)\.?\s*[:.-]?\s*(.{3,})$",t,re.I)
        if m:
            val=m.group(2).strip(" .,:;-")
            if len(val.split())>=2 and not re.search(r"\b(sip|sipa|apotek|farm)\b",val,re.I):
                doctor_candidates.append((i,val,float(L.get("conf",0)),_bbox(L)))
    if doctor_candidates:
        i,v,c,b=doctor_candidates[0]
        out["doctor_name"]=_res(_status(c,conf_ok),v,c,"Awalan dr/drg/dokter pada baris yang sama",i,b,0.75)
    elif "doctor_name" in anchors:
        got=_near_value(lines,anchors["doctor_name"],"doctor_name")
        if got:
            j,v,sp=got; c=float(lines[j].get("conf",0));
            if len(v.split())>=2 and not re.search(r"\b(sip|sipa|apotek|farm)\b",v,re.I):
                out["doctor_name"]=_res(_status(c,conf_ok),v,c,"Nilai dipasangkan secara spasial dengan label Nama Dokter",j,_bbox(lines[j]),sp)

    # SIP: explicit SIP (not SIPA), near the doctor's header/name; never use pharmacy SIPA.
    sip_hits=[]
    for i,L in enumerate(lines):
        t=L.get("text","")
        if re.search(r"\bSIPA\b",t,re.I): continue
        if re.search(r"\bSIP\b",t,re.I):
            m=re.search(r"\bSIP\b\s*[:.]?\s*([A-Za-z0-9./-]{8,})",t,re.I)
            if m: sip_hits.append((i,m.group(1),float(L.get("conf",0))))
            else:
                got=_near_value(lines,i,"sip",max_dy=65)
                if got: sip_hits.append((got[0],got[1],float(lines[got[0]].get("conf",0))))
    if sip_hits:
        i,v,c=sip_hits[0]
        # A complete SIP string must contain multiple separators and a year-like suffix.
        m=re.search(r"([0-9A-Za-z]{1,5}(?:/[0-9A-Za-z.-]{2,}){2,})",v)
        if m:
            value=m.group(1)
            out["sip"]=_res(_status(c,conf_ok),value,c,"Nomor ditemukan setelah label SIP (bukan SIPA); status izin tidak diverifikasi",i,_bbox(lines[i]),0.7)
        else: out["sip"]=_res("uncertain","",c,"Label SIP ditemukan tetapi nomor tidak terbaca lengkap",i,_bbox(lines[i]),0.2)
    elif "sip" in anchors:
        out["sip"]=_res("uncertain","",float(lines[anchors['sip']].get('conf',0)),"Label SIP ditemukan tetapi nomor belum dapat dipasangkan",anchors['sip'],_bbox(lines[anchors['sip']]),0.1)

    # Prescription date: date must be anchored to prescription/date-created label.
    date_anchor=anchors.get("prescription_date")
    if date_anchor is not None:
        i=date_anchor; v=_parse_date(lines[i].get("text","")); source=i
        if not v:
            got=_near_value(lines,i,"prescription_date",max_dy=65)
            if got: source,txt,_=got; v=_parse_date(txt)
        if v:
            c=float(lines[source].get("conf",0)); out["prescription_date"]=_res(_status(c,conf_ok),v,c,"Tanggal valid dipasangkan dengan label tanggal resep/pembuatan",source,_bbox(lines[source]),0.8)
        else: out["prescription_date"]=_res("uncertain","",float(lines[i].get("conf",0)),"Label tanggal resep ditemukan tetapi nilainya belum terbaca",i,_bbox(lines[i]),0.1)

    # Age: only explicit age label and a nearby numeric value with year unit or age field.
    age_anchor=anchors.get("patient_age")
    if age_anchor is not None:
        i=age_anchor; text=lines[i].get("text","")
        # A combined "Tanggal Lahir, Umur" label is ambiguous: a nearby date
        # must never be misread as an age (e.g. 06/10/1952 -> 6 years).
        combined_dob_age = bool(re.search(r"tanggal\s*lahir", _norm(text)))
        m=re.search(r"\b(\d{1,3})\s*(tahun|thn|th|yo)\b",text,re.I)
        source=i
        if not m and not combined_dob_age:
            got=_near_value(lines,i,"patient_age",max_dy=65)
            if got:
                source,txt,_=got
                m=re.search(r"\b(\d{1,3})\s*(tahun|thn|th|yo)\b",txt,re.I)
                if not m and re.fullmatch(r"\s*\d{1,3}\s*",txt):
                    m=re.search(r"\b(\d{1,3})\b",txt)
        if m and 0<=int(m.group(1))<=120:
            c=float(lines[source].get("conf",0)); out["patient_age"]=_res(_status(c,conf_ok),str(int(m.group(1))),c,"Angka usia dipasangkan dengan label usia/umur",source,_bbox(lines[source]),0.8)
        else: out["patient_age"]=_res("uncertain","",float(lines[i].get("conf",0)),"Label usia/umur ditemukan tetapi angka belum terbaca",i,_bbox(lines[i]),0.1)

    # Gender: only explicit label or a clear L/P marker in the patient identity block.
    gender_anchor=anchors.get("patient_gender")
    if gender_anchor is not None:
        i=gender_anchor; t=lines[i].get("text",""); m=re.search(r"\b(L|P|LK|PR|LAKI-LAKI|PEREMPUAN)\b",t,re.I); source=i
        if not m:
            got=_near_value(lines,i,"patient_gender",max_dy=55)
            if got: source,txt,_=got; m=re.search(r"\b(L|P|LK|PR|LAKI-LAKI|PEREMPUAN)\b",txt,re.I)
        if m:
            raw=m.group(1).upper(); val="L" if raw in ("L","LK","LAKI-LAKI") else "P"
            c=float(lines[source].get("conf",0)); out["patient_gender"]=_res(_status(c,conf_ok),val,c,"Penanda jenis kelamin pada area berlabel",source,_bbox(lines[source]),0.8)

    # Patient name: require explicit 'Nama Pasien' or 'Pasien' anchor and separate adjacent value.
    patient_anchor=anchors.get("patient_name")
    if patient_anchor is not None:
        i=patient_anchor; t=lines[i].get("text",""); tail=re.split(r"nama\s+pasien|pasien|^\s*pro\s*",t,flags=re.I,maxsplit=1)[-1].strip(" :.-")
        candidate=tail if len(tail)>=3 else ""
        source=i
        if not candidate:
            # Formulir resep: label "Pro" diikuti nilai tulisan tangan
            # di sebelah kanan. Kandidat dibatasi secara spasial.
            if re.fullmatch(r"pro", _norm(t)):
                ax = _bbox(lines[i])
                candidates = []
                if ax:
                    ax0, ay0, ax1, ay1 = ax
                    acy = (ay0 + ay1) / 2
                    for j, L in enumerate(lines):
                        if j == i:
                            continue
                        b = _bbox(L)
                        txt = (L.get("text") or "").strip()
                        if not b or len(txt) < 2:
                            continue
                        x0, y0, x1, y1 = b
                        cy = (y0 + y1) / 2
                        dx = x0 - ax1
                        dy = abs(cy - acy)
                        if 0 < dx <= 350 and dy <= 60:
                            if _label_kind(txt) is None:
                                score = 1 / (1 + dy / 60 + dx / 350)
                                candidates.append((score, j, txt))
                if candidates:
                    candidates.sort(reverse=True)
                    if len(candidates) == 1 or candidates[1][0] <= candidates[0][0] * 0.92:
                        _, source, candidate = candidates[0]
            else:
                got = _near_value(lines, i, "patient_name", max_dy=60)
                if got:
                    source, candidate, _ = got
        candidate=re.sub(r"[^A-Za-z .'-]","",candidate).strip(" .'-")
        # Reject role labels and common non-name tokens. No generic 'Nama' or 'Dokter' fallback.
        if len(candidate.split())>=2 and not re.search(r"\b(dokter|apotek|farmasi|pasien|nama|umur|usia)\b",candidate,re.I):
            c=float(lines[source].get("conf",0)); out["patient_name"]=_res(_status(c,conf_ok),candidate,c,"Nilai dipasangkan dengan label Nama Pasien/Pasien",source,_bbox(lines[source]),0.75)
        else: out["patient_name"]=_res("uncertain","",float(lines[i].get("conf",0)),"Label pasien ditemukan tetapi nilai nama tidak dapat dipastikan",i,_bbox(lines[i]),0.1)

    # Never infer prescription date from an unlabelled date or DOB from a prescription date.
    for f in ("doctor_name","sip","patient_name","patient_age","prescription_date","patient_gender"):
        out.setdefault(f,_res("not_detected","",0.0,"Tidak ada label/nilai yang cukup kuat untuk ekstraksi"))

    # Signature classification is intentionally conservative; detector output must be validated.
    s=sig or {"status":"uncertain","score":0.0,"bbox":None,"reason":"Belum ada bukti visual yang tervalidasi"}
    st={"present":"detected","uncertain":"uncertain","not_detected":"not_detected"}.get(s.get("status"),"uncertain")
    out["signature"]=_res(st,"present" if st=="detected" else "",s.get("score",0),s.get("reason","Perlu verifikasi petugas"),None,s.get("bbox"),0.0)
    return out
