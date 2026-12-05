"""RxVision AI — administrative prescription screening prototype.
This application is decision support only; all extracted fields require staff review.
Uploaded images are processed in memory and are not written to disk.
"""
from __future__ import annotations
import csv, io, json, time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.pipeline import run_pipeline
from src.screening_engine import LOLOS, PERLU, ULANG, NAMES
from src.handwriting_recognition import TesseractBackend

st.set_page_config(page_title="RxVision AI", page_icon="🩺", layout="wide")
ROOT = Path(__file__).resolve().parent
ORDER = ["doctor_name", "sip", "signature", "patient_name", "patient_age", "prescription_date", "patient_gender"]
MAX_MB = 15
STATUS = {"detected":"Terbaca", "uncertain":"Tidak pasti", "not_detected":"Tidak ditemukan"}

st.markdown("""<style>
.block-container{max-width:1450px;padding-top:1.3rem}
.rxhero{padding:20px 24px;border-radius:14px;background:linear-gradient(100deg,#0b526b,#168c91);color:white;margin-bottom:1rem}
.rxhero h1{margin:0}.rxhero p{margin:.2rem 0 0;opacity:.9}
.smallnote{color:#52606d;font-size:.88rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="rxhero"><h1>🩺 RxVision AI</h1><p>Skrining informasi administratif resep fisik — OCR, HTR eksperimental, dan verifikasi petugas</p></div>', unsafe_allow_html=True)
st.warning("Prototipe penelitian. Bukan alat keputusan klinis, bukan autentikasi tanda tangan, dan bukan verifikasi aktif SIP. Semua nilai wajib diperiksa petugas. Jangan unggah resep pasien tanpa izin dan de-identifikasi yang sesuai.")

@st.cache_resource
def get_backend(kind):
    if kind == "TrOCR handwritten (eksperimental)":
        from src.handwriting_recognition import TrOCRBackend
        return TrOCRBackend()
    return TesseractBackend(lang="ind+eng")

def trocr_ready():
    try:
        import torch, transformers
        return True
    except Exception:
        return False

def render_overlay(img, result):
    base = cv2.cvtColor(result["pre"].gray, cv2.COLOR_GRAY2BGR)
    for line in result.get("lines", []):
        b = line.get("bbox")
        if b:
            x0,y0,x1,y1 = map(int,b)
            cv2.rectangle(base,(x0,y0),(x1,y1),(210,120,0),2)
    sb = result.get("signature",{}).get("bbox")
    if sb:
        x0,y0,x1,y1 = map(int,sb)
        cv2.rectangle(base,(x0,y0),(x1,y1),(0,150,0),3)
    return cv2.cvtColor(base,cv2.COLOR_BGR2RGB)

def run_one(upload, backend_name, conf, use_pre):
    raw = upload.getvalue()
    if len(raw) > MAX_MB*1024*1024:
        return None, f"Ukuran berkas melebihi {MAX_MB} MB."
    img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if img is None:
        return None,"Berkas bukan gambar JPG/PNG yang valid."
    backend = get_backend(backend_name)
    t0=time.time()
    result=run_pipeline(img,backend,use_preproc=use_pre,ignore_gate=False,conf_ok=conf)
    return (img,result,time.time()-t0),None

with st.sidebar:
    st.header("Pengaturan")
    choices=["Tesseract Indonesia + Inggris (baseline OCR)"]
    if trocr_ready(): choices.append("TrOCR handwritten (eksperimental)")
    backend_name=st.selectbox("Mesin pengenal teks",choices)
    if len(choices)==1:
        st.caption("Tesseract adalah OCR teks cetak, bukan HTR tulisan tangan bebas. TrOCR belum terpasang.")
    conf=st.slider("Ambang confidence OCR",0.10,0.99,0.60,0.01)
    use_pre=st.toggle("Preprocessing adaptif",value=True)
    st.caption("Confidence OCR tidak sama dengan kepastian isi field. Validasi label dan petugas tetap diperlukan.")

uploads=st.file_uploader("Unggah satu atau beberapa foto resep",type=["jpg","jpeg","png"],accept_multiple_files=True)
if not uploads:
    st.info("Unggah foto resep fiktif atau data yang telah diizinkan dan dide-identifikasi untuk memulai.")
    st.stop()

exports=[]
for doc_no,up in enumerate(uploads,1):
    st.divider()
    st.subheader(f"Dokumen {doc_no}: {up.name}")
    try:
        processed,error=run_one(up,backend_name,conf,use_pre)
    except Exception as e:
        st.error(f"Gagal memproses dokumen: {type(e).__name__}: {e}")
        continue
    if error:
        st.error(error); continue
    img,res,elapsed=processed
    q=res["quality"]; fields=res["fields"]; scr=res["screening"]
    # Never allow an automatic pass: signature classifier is intentionally disabled pending validation.
    auto_decision=scr["decision"]
    if auto_decision==LOLOS: auto_decision=PERLU
    left,right=st.columns([1,1])
    with left:
        view=st.radio("Tampilan",["Asli","Preprocessing + lokalisasi"],horizontal=True,key=f"view_{doc_no}_{up.name}")
        if view=="Asli": st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption="Gambar asli",use_container_width=True)
        else: st.image(render_overlay(img,res),caption="Kotak biru: baris teks. Deteksi tanda tangan otomatis dinonaktifkan.",use_container_width=True)
        st.caption("Tahapan: "+" → ".join(res.get("preprocessing",[])))
    with right:
        if not q["processable"]: st.error(ULANG)
        else: st.warning(auto_decision)
        for reason in scr.get("reasons",[]): st.write("• "+reason)
        c1,c2,c3=st.columns(3)
        c1.metric("Skor kualitas (provisional)",q["quality_score"])
        c2.metric("Kondisi",", ".join(q["conditions"]))
        c3.metric("Waktu",f"{elapsed:.1f} dtk")
        st.caption("Skor kualitas adalah indikator gambar, bukan akurasi OCR.")
    st.markdown("#### Checklist otomatis")
    table=[]
    for f in ORDER:
        v=fields[f]
        table.append({"Elemen":NAMES[f],"Status":STATUS.get(v["status"],v["status"]),"Nilai otomatis":v.get("value") or "—",
                      "Confidence OCR":v.get("ocr_confidence",v.get("confidence",0)),
                      "Confidence ekstraksi":v.get("extraction_confidence",0),"Alasan":v.get("reason","")})
    st.dataframe(table,use_container_width=True,hide_index=True)
    with st.expander("Teks mentah OCR per baris"):
        st.dataframe([{"Baris":i+1,"Teks":x.get("text",""),"Confidence":round(float(x.get("conf",0)),3),"Kotak":x.get("bbox")} for i,x in enumerate(res.get("lines",[]))],use_container_width=True,hide_index=True)

    st.markdown("#### Koreksi dan konfirmasi petugas")
    st.caption("Nilai otomatis tidak diubah. Koreksi disimpan sebagai hasil terpisah.")
    corrected={}
    cols=st.columns(3)
    for idx,f in enumerate([x for x in ORDER if x!="signature"]):
        corrected[f]=cols[idx%3].text_input(NAMES[f],value=fields[f].get("value", ""),key=f"corr_{doc_no}_{f}_{up.name}")
    corrected["signature"]="present" if st.checkbox("Saya memeriksa gambar dan memastikan tanda tangan/paraf terlihat",value=False,key=f"sig_{doc_no}_{up.name}") else ""
    officer=st.text_input("Nama petugas pemeriksa",key=f"officer_{doc_no}_{up.name}")
    verified=st.checkbox("Saya telah memeriksa seluruh tujuh elemen pada gambar asli",key=f"verified_{doc_no}_{up.name}")
    all_filled=all(str(corrected.get(f,"")).strip() for f in ORDER)
    if verified and officer.strip() and all_filled and q["processable"]:
        review_decision=LOLOS
        st.success("Konfirmasi petugas lengkap. Hasil administratif: LOLOS SKRINING ADMINISTRASI. Bukan persetujuan klinis.")
    else:
        review_decision=PERLU
        st.info("Status akhir tetap PERLU PEMERIKSAAN PETUGAS sampai semua field diperiksa, diisi, dan dikonfirmasi.")
    record={"timestamp":datetime.now().isoformat(timespec="seconds"),"file_name":up.name,"backend":backend_name,
            "quality":q,"preprocessing":res.get("preprocessing",[]),"automatic_decision":auto_decision,
            "review_decision":review_decision,"fields_automatic":{f:fields[f] for f in ORDER},
            "fields_corrected":corrected,"officer":officer if verified else "","officer_verified":bool(verified and officer.strip()),
            "disclaimer":"Bukan keputusan klinis; SIP tidak diverifikasi aktif; tanda tangan tidak diautentikasi."}
    exports.append(record)

if exports:
    st.divider(); st.subheader("Ekspor hasil seluruh dokumen")
    st.download_button("Unduh JSON",json.dumps(exports,ensure_ascii=False,indent=2),file_name="rxvision_results.json",mime="application/json")
    out=io.StringIO(); writer=csv.writer(out)
    writer.writerow(["file","field","automatic_status","automatic_value","ocr_confidence","extraction_confidence","corrected_value","review_decision"])
    for rec in exports:
        for f in ORDER:
            a=rec["fields_automatic"][f]; writer.writerow([rec["file_name"],f,a.get("status"),a.get("value"),a.get("ocr_confidence",a.get("confidence")),a.get("extraction_confidence"),rec["fields_corrected"].get(f),rec["review_decision"]])
    st.download_button("Unduh CSV",out.getvalue(),file_name="rxvision_results.csv",mime="text/csv")
