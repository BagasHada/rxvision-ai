"""RxVision AI — prototype skrining administratif resep fisik. Bukan alat keputusan klinis."""
import io, json, time, csv
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, streamlit as st

ROOT = Path(__file__).resolve().parent
from src.pipeline import run_pipeline
from src.screening_engine import LOLOS, PERLU, ULANG, NAMES
from src.handwriting_recognition import TesseractBackend

st.set_page_config(page_title="RxVision AI", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1400px}
.rx-hero{background:linear-gradient(90deg,#0b5d7a,#13a3a8);color:#fff;padding:18px 24px;border-radius:14px;margin-bottom:14px}
.rx-hero h1{margin:0;font-size:1.7rem}.rx-hero p{margin:2px 0 0;opacity:.92}
.rx-card{border:1px solid #d9e2ec;border-radius:12px;padding:12px 16px;background:#fff;color:#102a43}
.rx-ok{background:#e3f9e5;border-left:6px solid #1f9d55;padding:14px 16px;border-radius:10px;color:#0b3d1f;font-size:1.15rem;font-weight:700}
.rx-warn{background:#fff4d6;border-left:6px solid #e0a100;padding:14px 16px;border-radius:10px;color:#5b4300;font-size:1.15rem;font-weight:700}
.rx-bad{background:#fde2e1;border-left:6px solid #d64545;padding:14px 16px;border-radius:10px;color:#5c1010;font-size:1.15rem;font-weight:700}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="rx-hero"><h1>🩺 RxVision AI</h1><p>Skrining informasi administratif foto resep fisik — Image Analytics &amp; Handwritten Text Recognition</p></div>', unsafe_allow_html=True)

STATUS_LABEL = {"detected": "✅ Terbaca", "uncertain": "⚠️ Tidak pasti", "not_detected": "❌ Tidak ditemukan"}
ORDER = ["doctor_name", "sip", "signature", "patient_name", "patient_age", "prescription_date", "patient_gender"]
MAX_MB = 15

def default_conf():
    p = ROOT / "outputs/evaluation/conf_threshold.json"
    try: return float(json.loads(p.read_text())["conf_ok"])
    except Exception: return 0.60

@st.cache_resource
def get_backend(name):
    if name.startswith("TrOCR"):
        from src.handwriting_recognition import TrOCRBackend
        return TrOCRBackend()
    return TesseractBackend(lang="ind+eng")

def trocr_available():
    try:
        import torch, transformers  # noqa
        return True
    except Exception: return False

def draw_overlay(gray, res, show_lines=True):
    im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if show_lines:
        for L in res["lines"]:
            x0, y0, x1, y1 = L["bbox"]; cv2.rectangle(im, (x0, y0), (x1, y1), (200, 120, 0), 2)
    sb = res["signature"]["bbox"]
    if sb: cv2.rectangle(im, tuple(sb[:2]), tuple(sb[2:]), (0, 160, 0), 3)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Pengaturan")
    opts = ["Tesseract Indonesia + Inggris (baseline teks cetak)"] + (["TrOCR handwritten (pretrained, eksperimental)"] if trocr_available() else [])
    backend_name = st.selectbox("Mesin pengenal teks", opts, key="backend")
    if len(opts) == 1: st.caption("TrOCR belum terpasang. Tesseract digunakan untuk baseline teks cetak, bukan pengenal tulisan tangan bebas.")
    conf_ok = st.slider("Ambang keyakinan 'terbaca'", 0.10, 0.99, float(default_conf()), 0.01, key="conf",
                        help="Di bawah ambang ini field dinyatakan 'tidak pasti'. Nilai awal dipilih dari evaluasi val sintetis (false-pass minimum).")
    use_pre = st.toggle("Preprocessing adaptif", value=True, key="use_pre")
    ignore_gate = st.toggle("Tetap proses meski kualitas rendah (demo)", value=False, key="ignore_gate")
    st.divider()
    samples = sorted((ROOT / "data/synthetic/images").glob("SYN_01[1-2]_*.jpg"))
    sample_name = st.selectbox("Atau pakai contoh sintetis digital", ["—"] + [p.name for p in samples], key="sample")
    st.caption("Contoh = dokumen sintetis digital (font), bukan tulisan tangan manusia.")
    st.divider()
    st.info("Hasil 'Lolos' hanya berarti informasi administratif terdeteksi dan terbaca. Bukan persetujuan klinis atau keputusan akhir apoteker. Sistem tidak memverifikasi keaslian tanda tangan maupun SIP.")

# ---------------- Input ----------------
up = st.file_uploader("Unggah foto resep (JPG / JPEG / PNG, maks. 15 MB)", type=["jpg", "jpeg", "png"], key="upload")
img, fname = None, None
if up is not None:
    data = up.getvalue()
    if len(data) > MAX_MB * 1024 * 1024: st.error(f"Berkas terlalu besar (> {MAX_MB} MB).")
    else:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR); fname = up.name
        if img is None: st.error("Berkas tidak dapat dibaca sebagai gambar. Unggah JPG/PNG yang valid.")
elif sample_name != "—":
    img = cv2.imread(str(ROOT / "data/synthetic/images" / sample_name)); fname = sample_name

if img is None:
    st.markdown('<div class="rx-card">Unggah foto resep atau pilih contoh di sidebar untuk memulai. Alur: kualitas gambar → preprocessing adaptif → lokalisasi tulisan → pengenalan teks → ekstraksi 7 elemen → skrining.</div>', unsafe_allow_html=True)
    st.stop()

key = (fname, img.shape, backend_name, round(conf_ok, 2), use_pre, ignore_gate)
if st.session_state.get("key") != key:
    with st.spinner("Memproses..."):
        t0 = time.time()
        st.session_state["res"] = run_pipeline(img, get_backend(backend_name), use_preproc=use_pre, ignore_gate=ignore_gate, conf_ok=conf_ok)
        st.session_state["elapsed"] = time.time() - t0; st.session_state["key"] = key
res = st.session_state["res"]; q = res["quality"]; fields = res["fields"]; scr = res["screening"]
# Nama dokter dan pasien wajib dikonfirmasi petugas: hasil otomatis tidak boleh langsung LOLOS.
decision_auto = scr["decision"]
decision = PERLU if decision_auto == LOLOS else decision_auto

# ---------------- Layout utama ----------------
left, right = st.columns([1.05, 1])
with left:
    view = st.radio("Tampilan gambar", ["Asli", "Hasil preprocessing + lokalisasi"], horizontal=True, key="view")
    if view == "Asli": st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Gambar asli — {fname}", width="stretch")
    else:
        st.image(draw_overlay(res["pre"].gray, res), caption="Biru: baris teks terlokalisasi · Hijau: area tanda tangan", width="stretch")
        st.caption("Langkah: " + " → ".join(res["preprocessing"]))
    sb = res["signature"]["bbox"]
    if sb:
        x0, y0, x1, y1 = sb; st.image(cv2.cvtColor(res["pre"].gray[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB), caption=f"Area tanda tangan terdeteksi (skor {res['signature']['score']}) — hanya keberadaan, bukan keaslian", width=260)
with right:
    css = {LOLOS: "rx-ok", PERLU: "rx-warn", ULANG: "rx-bad"}[decision]
    st.markdown(f'<div class="{css}">{decision}</div>', unsafe_allow_html=True)
    for r_ in scr["reasons"]: st.markdown(f"- {r_}")
    if decision_auto == LOLOS:
        st.markdown("- Nama dokter dan nama pasien tetap wajib dikonfirmasi petugas sebelum hasil akhir dinyatakan lolos.")
    st.caption(scr["disclaimer"])
    st.subheader("Kualitas gambar")
    c1, c2, c3 = st.columns(3); c1.metric("Skor (provisional)", q["quality_score"]); c2.metric("Kondisi", ", ".join(q["conditions"])); c3.metric("Layak diproses", "Ya" if q["processable"] else "Tidak")
    st.caption("Rekomendasi preprocessing: " + (", ".join(q["recommendation"]) or "tidak ada") + f" · waktu proses {st.session_state['elapsed']:.1f} dtk")
    if not q["processable"] and ignore_gate: st.warning("Mode demo: kualitas rendah diabaikan; hasil tidak dapat diandalkan.")

st.subheader("Checklist administratif & hasil ekstraksi")
rows = [{"Elemen": NAMES[f], "Status": STATUS_LABEL[fields[f]["status"]], "Nilai terbaca": fields[f]["value"] or "—",
         "Keyakinan": fields[f]["confidence"], "Alasan": fields[f]["reason"]} for f in ORDER]
st.dataframe(rows, width="stretch", hide_index=True)
with st.expander("Teks mentah hasil pengenalan per baris"):
    st.table([{"Baris": i + 1, "Teks": L["text"], "Keyakinan": round(L["conf"], 2)} for i, L in enumerate(res["lines"])] or [{"Baris": "-", "Teks": "(tidak ada teks terbaca)", "Keyakinan": 0}])

# ---------------- Koreksi manual ----------------
st.subheader("Koreksi manual oleh petugas")
st.caption("Isi/ubah nilai yang salah. Tanda tangan: centang bila memang ada. Koreksi dicatat terpisah dari hasil otomatis.")
corr = {}
cc = st.columns(3)
for i, f in enumerate([x for x in ORDER if x != "signature"]):
    corr[f] = cc[i % 3].text_input(NAMES[f], value=fields[f]["value"], key=f"corr_{f}_{key}")
corr["signature"] = "present" if cc[0].checkbox("Tanda tangan ada", value=fields["signature"]["status"] == "detected", key=f"corr_sig_{key}") else ""
officer = st.text_input("Nama petugas pemeriksa", key=f"officer_{key}")
verified = st.checkbox("Saya telah memeriksa gambar dan nilai di atas", key=f"verified_{key}")
complete_corr = all(corr[f].strip() for f in ORDER)
decision_review = PERLU
if verified and officer.strip():
    if complete_corr and q["processable"]:
        decision_review = LOLOS
        st.success("Hasil akhir setelah konfirmasi petugas: LOLOS SKRINING ADMINISTRASI. Semua 7 elemen telah diperiksa dan terisi.")
    else:
        st.warning("Hasil setelah koreksi petugas: masih ada elemen kosong atau kualitas gambar tidak memadai → perlu tindak lanjut.")
else:
    st.caption("Centang verifikasi dan isi nama petugas untuk mengunci hasil koreksi.")

# ---------------- Ekspor ----------------
export = dict(timestamp=datetime.now().isoformat(timespec="seconds"), file=fname, htr_backend=backend_name, conf_ok=conf_ok,
              quality=q, preprocessing=res["preprocessing"], screening=dict(decision_automatic=decision_auto, decision_display=decision, decision_after_officer_review=decision_review, reasons=scr["reasons"]),
              fields_auto={f: {k: fields[f][k] for k in ("status", "value", "confidence", "reason")} for f in ORDER},
              fields_corrected=corr, officer=officer if verified else "", verified=bool(verified and officer.strip()),
              corrected_complete=bool(complete_corr))
cj, cc_ = st.columns(2)
cj.download_button("⬇️ Unduh JSON", json.dumps(export, ensure_ascii=False, indent=2), file_name=f"rxvision_{Path(fname).stem}.json", mime="application/json", key="dl_json")
buf = io.StringIO(); w = csv.writer(buf); w.writerow(["elemen", "status_otomatis", "nilai_otomatis", "keyakinan", "nilai_koreksi_petugas"])
for f in ORDER: w.writerow([f, fields[f]["status"], fields[f]["value"], fields[f]["confidence"], corr[f]])
w.writerow(["keputusan_otomatis", decision_auto, "", "", ""])
w.writerow(["keputusan_tampilan", decision, "", "", ""])
w.writerow(["keputusan_setelah_konfirmasi_petugas", decision_review, "", "", ""])
cc_.download_button("⬇️ Unduh CSV", buf.getvalue(), file_name=f"rxvision_{Path(fname).stem}.csv", mime="text/csv", key="dl_csv")
