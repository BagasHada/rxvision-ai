"""Visualisasi: preprocessing, HTR (Tesseract), kinerja per field, ringkasan error."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.image_quality import assess_quality
from src.preprocessing import preprocess
FIG = ROOT / "outputs/figures"; EV = ROOT / "outputs/evaluation"
recs = {r["image_id"]: r for r in json.load(open(ROOT / "data/annotations/synthetic_images.json"))}
doc = sorted({r["document_id"] for r in recs.values() if r["split"] == "test"})[0]
conds = ["low_illumination", "skew", "noise", "uneven_lighting", "low_contrast", "blur"]
fig, ax = plt.subplots(2, 6, figsize=(18, 7.5))
for j, c in enumerate(conds):
    img = cv2.imread(str(ROOT / recs[f"{doc}_{c}"]["image_path"])); q = assess_quality(img); p = preprocess(img, q)
    ax[0, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[0, j].set_title(f"Asli: {c}", fontsize=10)
    ax[1, j].imshow(p.gray, cmap="gray", vmin=0, vmax=255); ax[1, j].set_title("→ " + ", ".join(s.split("(")[0] for s in p.steps[1:-1]) or "tanpa perubahan", fontsize=8)
    for a in (ax[0, j], ax[1, j]): a.axis("off")
plt.suptitle(f"Preprocessing adaptif per kondisi ({doc}, sintetis digital)"); plt.tight_layout(); plt.savefig(FIG / "preprocessing_comparison.png", dpi=110); plt.close()
# HTR
cache = pickle.load(open(EV / "ocr_cache.pkl", "rb")); iid = f"{doc}_normal"; c = cache[("tesseract_adaptive", iid)]
img = cv2.imread(str(ROOT / recs[iid]["image_path"])); im = img.copy()
for k, L in enumerate(c["lines"]):
    x0, y0, x1, y1 = L["bbox"]; cv2.rectangle(im, (x0, y0), (x1, y1), (200, 100, 0), 2); cv2.putText(im, str(k + 1), (x0 - 28, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
fig, ax = plt.subplots(1, 2, figsize=(13, 8), gridspec_kw={"width_ratios": [1, 0.9]}); ax[0].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax[0].axis("off")
ax[1].axis("off"); ax[1].text(0, 1, "Hasil Tesseract (baseline, BUKAN HTR) per baris\n\n" + "\n".join(f"{k+1:2d}. [{L['conf']:.2f}] {L['text'][:46]}" for k, L in enumerate(c["lines"])), va="top", family="monospace", fontsize=9)
plt.suptitle(f"Lokalisasi baris & pengenalan teks — {iid}"); plt.tight_layout(); plt.savefig(FIG / "htr_visualization.png", dpi=110); plt.close()
# kinerja per field
fm = {n: pd.read_csv(EV / f"test_field_metrics_{n}.csv").set_index("field") for n in ("tesseract_nopreproc", "tesseract_adaptive", "oracle_adaptive")}
d = pd.DataFrame({n: m["exact_match_present"] for n, m in fm.items()}); d.plot.bar(figsize=(9, 4)); plt.ylabel("Exact match (field hadir)"); plt.title("Exact match per field — test sintetis digital"); plt.xticks(rotation=30, ha="right"); plt.ylim(0, 1.05); plt.tight_layout(); plt.savefig(FIG / "field_performance.png", dpi=130); plt.close()
# analisis error (tesseract_adaptive)
e = pd.read_csv(EV / "error_analysis_tesseract_adaptive.csv"); rows = []
for f, g in e.groupby("field"):
    rows.append(dict(field=f, n_error=len(g), tidak_ditemukan=int((g.status == "not_detected").sum()), tidak_pasti=int((g.status == "uncertain").sum()),
                     salah_baca_tapi_detected=int((g.status == "detected").sum()), conf_rata2_salah_detected=round(float(g[g.status == "detected"].conf.mean()), 2) if (g.status == "detected").any() else np.nan))
es = pd.DataFrame(rows); es.to_csv(EV / "error_summary_tesseract_adaptive.csv", index=False); print(es.to_string(index=False))
ex = e[(e.status == "detected") & (e.field != "signature")].sample(12, random_state=0)[["image_id", "field", "gt", "pred", "conf"]]; print(ex.to_string(index=False))
