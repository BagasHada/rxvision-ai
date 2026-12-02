"""Generator resep SINTETIS DIGITAL (font + jitter). BUKAN tulisan tangan manusia.
Semua identitas fiktif. Layout bebas (posisi/urutan/label acak), 25-30% dokumen sengaja
kehilangan satu elemen agar ada kasus negatif untuk screening.
Output: data/synthetic/clean/*.png + data/annotations/synthetic_docs.json
"""
import json, math, random, subprocess, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_IMG = ROOT / "data/synthetic/clean"; OUT_ANN = ROOT / "data/annotations"
W, H = 1000, 1400
FIRST = ["Adi","Budi","Citra","Dewi","Eka","Fajar","Gita","Hana","Indra","Joko","Kirana","Lestari","Maya","Nanda","Okta","Putri","Rangga","Sari","Tono","Wulan","Yuda","Zahra"]
LAST = ["Pratama","Wijaya","Santoso","Lestari","Nugroho","Hakim","Saputra","Permata","Kusuma","Rahman","Utami","Firmansyah"]
SPEC = ["Sp.PD","Sp.A","Sp.OG","Sp.KK","Sp.JP"]
MEDS = ["Paracetamol 500 mg","Amoxicillin 500 mg","Cetirizine 10 mg","Vitamin C 250 mg","Ibuprofen 400 mg","Omeprazole 20 mg","Loratadine 10 mg","Antasida DOEN","Salbutamol 2 mg","Ambroxol 30 mg"]
MONTHS = ["Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"]
FIELDS = ["doctor_name","sip","signature","patient_name","patient_age","prescription_date","patient_gender"]

def font_path(family, style=None):
    q = family + (":style=" + style if style else "")
    return subprocess.run(["fc-match","-f","%{file}",q],capture_output=True,text=True).stdout
FONT_FILES = {"comic": font_path("Comic Relief"), "serif_it": font_path("DejaVu Serif","Italic"),
              "sans_it": font_path("DejaVu Sans","Oblique"), "lib_serif_it": font_path("Liberation Serif","Italic"),
              "narrow_it": font_path("Liberation Sans Narrow","Italic")}
INKS = [(25,25,90),(20,20,20),(15,40,120),(50,30,30)]
# 12 profil gaya sintetis (bukan penulis manusia)
PROFILES = []
_rng = random.Random(7)
for i in range(12):
    f = list(FONT_FILES)[i % 5]
    PROFILES.append(dict(writer_id=f"SYN{i+1:02d}", font=f, size=_rng.randint(30,40), ink=INKS[i%4],
                         rot=_rng.uniform(2,7), base=_rng.uniform(1,5), space=_rng.uniform(0.95,1.1)))

def draw_text(paper, xy, text, prof, rng):
    font = ImageFont.truetype(FONT_FILES[prof["font"]], prof["size"])
    x, y = xy; x0 = x; ub = None
    for ch in text:
        adv = font.getlength(ch) * prof["space"]
        if ch != " ":
            m = Image.new("L", (int(prof["size"]*1.8), int(prof["size"]*1.8)), 0)
            ImageDraw.Draw(m).text((int(prof["size"]*0.4), int(prof["size"]*0.2)), ch, font=font, fill=255)
            m = m.rotate(rng.gauss(0, prof["rot"]), resample=Image.BICUBIC)
            dy = rng.gauss(0, prof["base"])
            px, py = int(x - prof["size"]*0.4), int(y + dy - prof["size"]*0.2)
            paper.paste(Image.new("RGB", m.size, prof["ink"]), (px, py), m)
            gb = m.getbbox()
            if gb:
                rr = (px + gb[0], py + gb[1], px + gb[2], py + gb[3])
                ub = rr if ub is None else (min(ub[0], rr[0]), min(ub[1], rr[1]), max(ub[2], rr[2]), max(ub[3], rr[3]))
        x += adv
    return [int(v) for v in ub] if ub else [int(x0), int(y), int(x0), int(y)]

def catmull(pts, n=12):
    pts = [pts[0]] + pts + [pts[-1]]; out = []
    for i in range(1, len(pts)-2):
        p0,p1,p2,p3 = [np.array(p, float) for p in pts[i-1:i+3]]
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(0.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    return np.array(out, np.int32)

def draw_signature(paper, xy, prof, rng):
    """Coretan acak sintetis (bukan tanda tangan siapa pun)."""
    w, h = rng.randint(200,300), rng.randint(90,140); x, y = xy
    n = rng.randint(6,9); pts = [(x + int(i*w/(n-1)) + rng.randint(-15,15), y + rng.randint(10,h-10)) for i in range(n)]
    k = rng.randint(1,3)
    for _ in range(k):  # loop
        i = rng.randint(1, n-2); cx, cy = pts[i]; r = rng.randint(18,35)
        loop = [(int(cx + r*math.cos(a)), int(cy + r*math.sin(a))) for a in np.linspace(0, 2*math.pi, 6)]
        pts[i:i+1] = loop
    path = catmull(pts)
    arr = np.array(paper); cv2.polylines(arr, [path.reshape(-1,1,2)], False, prof["ink"][::-1][::-1], rng.randint(2,3), cv2.LINE_AA)
    # tarik garis bawah
    if rng.random() < .5:
        cv2.line(arr, (x, y+h-5), (x+w, y+h-12), prof["ink"], 2, cv2.LINE_AA)
    paper.paste(Image.fromarray(arr))
    xs, ys = path[:,0], path[:,1]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(max(ys.max(), y+h-5))]

def make_paper(rng):
    base = rng.randint(238, 250)
    arr = np.full((H, W, 3), base, np.uint8)
    arr = np.clip(arr.astype(np.int16) + np.random.RandomState(rng.randint(0,9999)).randint(-3,4,(H,W,1)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr), base

def gen_doc(idx, prof, rng):
    paper, base = make_paper(rng); d = ImageDraw.Draw(paper)
    placed = []
    def hit(b, m=14): return any(not (b[2]+m < q[0] or b[0]-m > q[2] or b[3]+m < q[1] or b[1]-m > q[3]) for q in placed)
    doc = dict(document_id=f"SYN_{idx:03d}", writer_id=prof["writer_id"], source="synthetic_digital",
               paper_brightness=base, fields={}, field_present={})
    dname = f"{rng.choice(FIRST)} {rng.choice(LAST)}"; pname = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    age = rng.randint(2, 80); gender = rng.choice(["L","P"]); day, mon, yr = rng.randint(1,28), rng.randint(1,12), rng.choice([2025,2026])
    sip = f"{rng.randint(440,999)}/{rng.randint(1000,9999)}/DPMPTSP/{yr}"
    missing = rng.choice(FIELDS) if rng.random() < 0.3 else None
    # blok layout acak
    hx = rng.choice([60, 330, 560]); hy = rng.randint(70, 150)
    px = rng.choice([60, 120]); py = rng.randint(400, 560)
    sx = rng.choice([80, 560]); sy = rng.randint(1050, 1200)
    if rng.random() < .5:
        placed.append([250, 20, 650, 60]); draw_text(paper, (rng.randint(250,350), 25), "KLINIK FIKTIF SEHAT", dict(prof, font="sans_it", size=26, ink=(90,90,90), rot=0, base=0), rng)
    def put(name, label, value, pos, gt, norm_gt=None):
        lx, ly = pos
        _f = ImageFont.truetype(FONT_FILES[prof["font"]], prof["size"])
        _w = sum(_f.getlength(c) * prof["space"] for c in label + value) + 10
        lx = int(min(lx, W - 40 - _w)); lx = max(lx, 30)   # pastikan baris muat di halaman
        th_ = int(prof["size"] * 1.5)
        for dy in [0, LH, -LH, 2*LH, -2*LH, 3*LH, -3*LH, 4*LH, -4*LH, 5*LH]:   # hindari tumpang tindih
            c_ = (lx, ly + dy, lx + int(_w), ly + dy + th_)
            if c_[1] >= 20 and c_[3] <= H - 40 and not hit(c_): ly += dy; break
        lb = draw_text(paper, (lx, ly), label, prof, rng) if label else [lx, ly, lx, ly]
        vx = lb[2] + (10 if label else 0); vb = draw_text(paper, (vx, ly), value, prof, rng)
        lbx = [min(lx, vb[0]) if not label else lb[0], min(vb[1], lb[1]) if label else vb[1], vb[2], max(vb[3], lb[3]) if label else vb[3]]
        doc["fields"][name] = dict(text=gt, bbox=vb, raw=value, label=label, line_bbox=lbx); placed.append(lbx)
    LH = int(prof["size"]*1.9)
    # dokter + SIP
    if missing != "doctor_name":
        put("doctor_name", rng.choice(["","Dokter: "]), rng.choice([f"dr. {dname}", f"dr. {dname}, {rng.choice(SPEC)}"]), (hx, hy), dname)
    if missing != "sip":
        put("sip", rng.choice(["SIP. ","SIP: ","S.I.P "]), sip, (hx, hy + LH), sip)
    # tanggal
    dx, dy = rng.choice([(600, 200), (60, 1300), (620, 360)])
    if missing != "prescription_date":
        style = rng.randint(0,2)
        raw = [f"Jakarta, {day} {MONTHS[mon-1]} {yr}", f"{day:02d}/{mon:02d}/{yr}", f"Tgl. {day}-{mon}-{yr}"][style]
        put("prescription_date", "", raw, (dx, dy), f"{yr}-{mon:02d}-{day:02d}")
    # pasien
    if missing != "patient_name": put("patient_name", rng.choice(["Pasien: ","Nama: ","Pt. "]), pname, (px, py), pname)
    if missing != "patient_age":
        a = rng.randint(0,2); put("patient_age", ["Usia: ","Umur ",""][a], f"{age}{['',' tahun',' th'][a]}", (px, py + LH), str(age))
    if missing != "patient_gender":
        g = rng.randint(0,2); gw = {"L":["Laki-laki","L","Pria"],"P":["Perempuan","P","Wanita"]}[gender][g]
        put("patient_gender", rng.choice(["JK: ","Jenis kelamin: ","Sex: "]), gw, (px, py + 2*LH), gender)
    # badan resep (distraktor)
    my = py + 3*LH + 30
    for i in range(rng.randint(3,5)):
        cb = [px, my + i*LH, px + 640, my + i*LH + LH]
        if hit(cb) or cb[3] > H - 40: continue
        placed.append(cb)
        draw_text(paper, (px, my + i*LH), f"R/ {rng.choice(MEDS)}  No. {rng.choice(['X','XV','XX','X'])}", prof, rng)
        draw_text(paper, (px + 60, my + i*LH + 38), f"S {rng.randint(1,3)} dd {rng.randint(1,2)} pc", dict(prof, size=prof["size"]-6), rng)
    # tanda tangan
    if missing != "signature":
        for (cx_, cy_) in [(sx, sy), (80, sy), (560, sy), (80, sy - 130), (560, sy - 130), (320, sy - 260)]:
            if not hit([cx_, cy_, cx_ + 310, cy_ + 150]): sx, sy = cx_, cy_; break
        sb = draw_signature(paper, (sx, sy), prof, rng); placed.append(sb)
        doc["fields"]["signature"] = dict(text="present", bbox=sb, raw="", line_bbox=sb)
    for f in FIELDS: doc["field_present"][f] = f in doc["fields"]
    doc["complete"] = all(doc["field_present"].values())
    doc["missing_field"] = missing
    for f in FIELDS:
        if f not in doc["fields"]: doc["fields"][f] = dict(text="", bbox=None, raw="", line_bbox=None)
    return doc, paper

def main(n=48, seed=2026):
    OUT_IMG.mkdir(parents=True, exist_ok=True); OUT_ANN.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed); docs = []
    for i in range(n):
        prof = PROFILES[i % 12]
        doc, img = gen_doc(i+1, prof, rng)
        p = OUT_IMG / f"{doc['document_id']}.png"; img.save(p)
        doc["image_path"] = str(p.relative_to(ROOT)); docs.append(doc)
    (OUT_ANN / "synthetic_docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1))
    print(f"{n} dokumen, {sum(d['complete'] for d in docs)} lengkap, {sum(not d['complete'] for d in docs)} kehilangan 1 elemen")
if __name__ == "__main__": main(*(int(a) for a in sys.argv[1:]))
