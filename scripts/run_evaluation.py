"""Evaluasi end-to-end pada data SINTETIS DIGITAL (split val untuk memilih ambang, split test untuk pelaporan).
Hasil BUKAN representatif untuk tulisan tangan manusia. Dataset publik & tulisan tangan: belum tersedia (lihat laporan)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline import run_pipeline
from src.field_extraction import extract_fields
from src.screening_engine import screen, LOLOS, PERLU, ULANG
from src.handwriting_recognition import TesseractBackend, OracleBackend
from src.image_quality import QualityReport
from src.evaluation import *
OUT = ROOT / "outputs/evaluation"; FIG = ROOT / "outputs/figures"; OUT.mkdir(parents=True, exist_ok=True)
recs = [r for r in json.load(open(ROOT / "data/annotations/synthetic_images.json")) if r["split"] in ("val", "test")]
CONFIGS = {"tesseract_adaptive": dict(use_preproc=True), "tesseract_nopreproc": dict(use_preproc=False), "oracle_adaptive": dict(use_preproc=True)}
import pickle
CP = OUT / "ocr_cache.pkl"
cache, t0 = (pickle.load(open(CP, "rb")) if CP.exists() else {}), time.time()
tess = TesseractBackend()
for cname, kw in ({} if cache else CONFIGS).items():
    for i, r in enumerate(recs):
        img = cv2.imread(str(ROOT / r["image_path"]))
        be = OracleBackend(r["fields"]) if cname.startswith("oracle") else tess
        o = run_pipeline(img, be, ignore_gate=True, **kw)
        if i % 32 == 0: print(cname, i, "/", len(recs), round(time.time() - t0), "s", flush=True)
        cache[(cname, r["image_id"])] = dict(q=o["quality"], lines=o["lines"], sig=o["signature"], boxes=o["line_boxes"], M=o["pre"].matrix, steps=o["preprocessing"])
    print(cname, "selesai", round(time.time() - t0), "s", flush=True)
if not CP.exists(): pickle.dump(cache, open(CP, "wb"))

def evaluate(cname, conf_ok, split):
    rows = []; docs = []
    for r in recs:
        if r["split"] != split: continue
        c = cache[(cname, r["image_id"])]; pf = extract_fields(c["lines"], conf_ok=conf_ok, sig=c["sig"])
        sc = score_image(r["fields"], r["field_present"], pf); q = QualityReport(**c["q"])
        dec = ULANG if not q.processable else screen(q, pf)["decision"]
        allok = all(v["correct"] for v in sc.values())
        docs.append(dict(image_id=r["image_id"], condition=r["image_condition"], gt_complete=r["complete"], decision=dec,
                         gate_rejected=not q.processable, all_fields_correct=allok, pred_pass=dec == LOLOS))
        hit, tot = localization_coverage(r["fields"], c["boxes"], c["M"]) if cname != "oracle_adaptive" else (0, 0)
        docs[-1].update(loc_hit=hit, loc_tot=tot)
        for f, v in sc.items(): rows.append(dict(image_id=r["image_id"], condition=r["image_condition"], field=f, **v))
    return pd.DataFrame(rows), pd.DataFrame(docs)

def field_table(df):
    t = []
    for f in FIELDS:
        d = df[df.field == f]; p, rc, f1 = prf(d.tp.sum(), d.fp.sum(), d.fn.sum())
        pres = d[d.present]; row = dict(field=f, n_present=len(pres), exact_match_present=round(float(pres.tp.mean()), 3) if len(pres) else np.nan,
                                        precision=round(p, 3), recall=round(rc, 3), f1=round(f1, 3))
        if f != "signature":
            row["CER"] = round(cer(list(pres["gt"]), [x if s != "not_detected" else "" for x, s in zip(pres["pred"], pres["status"])]), 3)
            row["WER"] = round(wer(list(pres["gt"]), [x if s != "not_detected" else "" for x, s in zip(pres["pred"], pres["status"])]), 3)
        t.append(row)
    return pd.DataFrame(t)

# 1) pilih ambang konfidensi pada VAL: prioritas utama MINIMALKAN false-pass (LOLOS padahal ada field salah/hilang), lalu maksimalkan LOLOS yang benar
sweep = []
for c in np.arange(0.30, 0.99, 0.05):
    _, dv = evaluate("tesseract_adaptive", c, "val")
    fpv = int((dv.pred_pass & ~dv.all_fields_correct).sum()); okv = int((dv.pred_pass & dv.all_fields_correct).sum())
    sweep.append(dict(conf_ok=round(float(c), 2), false_pass=fpv, true_pass=okv))
sw = pd.DataFrame(sweep); sw.to_csv(OUT / "conf_sweep_val.csv", index=False)
bst = sw.sort_values(["false_pass", "true_pass", "conf_ok"], ascending=[True, False, True]).iloc[0]; CONF = float(bst.conf_ok)
(OUT / "conf_threshold.json").write_text(json.dumps(dict(conf_ok=CONF, val_false_pass=int(bst.false_pass), val_true_pass=int(bst.true_pass), backend="tesseract", note="dipilih di split val sintetis; kriteria: false-pass minimum")))
print("conf_ok =", CONF, "| val false_pass =", int(bst.false_pass), "true_pass =", int(bst.true_pass)); print(sw.to_string(index=False))

results = {"synthetic_digital": {}, "public_dataset": dict(status="TIDAK DIJALANKAN: dataset tidak dapat diunduh dari sandbox (domain diblokir). Lihat scripts/colab_pilot.py / notebook."),
           "handwritten_human_indonesia": dict(status="TIDAK TERSEDIA: belum ada data tulisan tangan manusia terkumpul.")}
for cname in CONFIGS:
    df, dd = evaluate(cname, CONF, "test"); ft = field_table(df)
    ft.to_csv(OUT / f"test_field_metrics_{cname}.csv", index=False)
    byc = df.groupby("condition").agg(field_correct=("correct", "mean"), exact_present=("tp", lambda s: s.sum() / max(df.loc[s.index, "present"].sum(), 1))).round(3)
    bd = dd.groupby("condition").agg(n=("image_id", "count"), gate_rejected=("gate_rejected", "sum"), pass_rate=("pred_pass", "mean"),
                                    doc_all_correct=("all_fields_correct", "mean"), loc_hit=("loc_hit", "sum"), loc_tot=("loc_tot", "sum"))
    bd["loc_coverage"] = (bd.loc_hit / bd.loc_tot.replace(0, np.nan)).round(3); byc = byc.join(bd); byc.to_csv(OUT / f"test_condition_metrics_{cname}.csv")
    fp = int(((dd.pred_pass) & ((~dd.gt_complete) | (~dd.all_fields_correct))).sum()); passes = int(dd.pred_pass.sum())
    cm = pd.crosstab(dd.gt_complete.map({True: "GT lengkap", False: "GT tidak lengkap"}), dd.decision); cm.to_csv(OUT / f"test_doc_confusion_{cname}.csv")
    results["synthetic_digital"][cname] = dict(n_images=len(dd), micro_field_exact_match=round(float(df.correct.mean()), 3), pass_count=passes, false_pass_count=fp,
                                               gate_rejected=int(dd.gate_rejected.sum()), doc_all_fields_correct=round(float(dd.all_fields_correct.mean()), 3))
    print("\n=====", cname, "(TEST, sintetis digital)\n", ft.to_string(index=False), "\n", byc.to_string(), "\n", cm.to_string(), "\nPASS:", passes, "FALSE PASS:", fp)
    if cname == "tesseract_adaptive":
        fig, ax = plt.subplots(figsize=(5.5, 3.8)); cmm = cm.reindex(columns=[LOLOS, PERLU, ULANG], fill_value=0); im = ax.imshow(cmm.values, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(["LOLOS", "PERLU\nPETUGAS", "UNGGAH\nULANG"]); ax.set_yticks(range(len(cmm))); ax.set_yticklabels(cmm.index)
        for (i, j), v in np.ndenumerate(cmm.values): ax.text(j, i, int(v), ha="center", va="center")
        ax.set_title("Keputusan screening vs kelengkapan GT\n(test, sintetis digital, Tesseract)"); plt.tight_layout(); plt.savefig(FIG / "confusion_screening.png", dpi=150); plt.close()
        err = df[(df['present']) & (~df.tp.astype(bool))][["image_id", "condition", "field", "status", "gt", "pred", "conf"]]; err.to_csv(OUT / "error_analysis_tesseract_adaptive.csv", index=False)
# ablasi preprocessing per kondisi
a = pd.read_csv(OUT / "test_condition_metrics_tesseract_adaptive.csv", index_col=0)[["exact_present"]].rename(columns={"exact_present": "adaptive"})
b = pd.read_csv(OUT / "test_condition_metrics_tesseract_nopreproc.csv", index_col=0)[["exact_present"]].rename(columns={"exact_present": "no_preproc"})
abl = a.join(b); abl["delta"] = (abl.adaptive - abl.no_preproc).round(3); abl.to_csv(OUT / "ablation_preprocessing.csv"); print("\nABLASI (exact match field hadir, test):\n", abl.to_string())
fig, ax = plt.subplots(figsize=(8, 3.8)); abl[["no_preproc", "adaptive"]].plot.bar(ax=ax); ax.set_ylabel("Exact match (field hadir)"); ax.set_title("Dampak preprocessing adaptif (Tesseract, test, sintetis digital)"); plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.savefig(FIG / "ablation_preprocessing.png", dpi=150); plt.close()
(OUT / "results_summary.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
print("\nTotal", round(time.time() - t0), "s")
