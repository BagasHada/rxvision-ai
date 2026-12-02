"""Kalibrasi ambang IQA: dicari pada split TRAIN, dievaluasi pada VAL+TEST (data sintetis digital)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.image_quality import compute_features
OUT = ROOT / "outputs/evaluation"; OUT.mkdir(parents=True, exist_ok=True)
recs = json.load(open(ROOT / "data/annotations/synthetic_images.json"))
rows = []
for r in recs:
    f = compute_features(cv2.imread(str(ROOT / r["image_path"])))
    rows.append(dict(image_id=r["image_id"], split=r["split"], condition=r["image_condition"], degradations="|".join(r["degradations"]), **f))
df = pd.DataFrame(rows); df.to_csv(OUT / "iqa_features.csv", index=False)
# (kondisi, fitur, arah: True = flag jika fitur < ambang)
SPEC = {"blur": ("blur_lapnorm", True, "blur_lapnorm"), "low_illumination": ("paper_brightness", True, "dark_paper"),
        "low_contrast": ("contrast_rel", True, "low_contrast_rel"), "noise": ("noise_rel", False, "noise_rel"),
        "uneven_lighting": ("uneven_ratio", False, "uneven_ratio")}
def prf(y, p):
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
th, report = {}, {}
tr = df[df.split == "train"]; ho = df[df.split != "train"]
def flag(vals, t, low): return vals < t if low else vals > t
for cond, (feat, low, key) in SPEC.items():
    y = tr.degradations.str.contains(cond).values
    vals = np.sort(tr[feat].unique()); cands = (vals[:-1] + vals[1:]) / 2
    f1s = np.array([prf(y, flag(tr[feat].values, t, low))[2] for t in cands])
    plateau = cands[f1s >= f1s.max() - 1e-9]; best = float(np.median(plateau))   # titik tengah dataran F1 maksimum (lebih stabil daripada argmax pertama)
    th[key] = float(best)
    yh = ho.degradations.str.contains(cond).values
    report[cond] = dict(feature=feat, threshold=float(best), train_prf=prf(y, flag(tr[feat].values, best, low)),
                        heldout_prf=prf(yh, flag(ho[feat].values, best, low)))
# skew: ambang tetap 2 derajat (toleransi OCR umum, belum dioptimalkan); evaluasi + galat sudut
yk = ho.degradations.str.contains("skew").values; pk = ho.skew_deg.abs().values > 2.0
report["skew"] = dict(feature="skew_deg", threshold=2.0, heldout_prf=prf(yk, pk))
clean = df[~df.degradations.str.contains("skew")]
report["skew"]["mean_abs_angle_on_unskewed"] = float(clean.skew_deg.abs().mean())
th["skew_deg"] = 2.0
(ROOT / "src/iqa_thresholds.json").write_text(json.dumps({"thresholds": th, "note": "dikalibrasi pada sintetis digital split train; BELUM divalidasi pada foto resep nyata"}, indent=1))
(OUT / "iqa_calibration.json").write_text(json.dumps(report, indent=1))
for c, v in report.items():
    print(f"{c:17s} thr={v['threshold']:.4f} heldout P/R/F1 = {tuple(round(x,3) for x in v['heldout_prf'])}")
print("rerata |sudut| pada citra tanpa skew:", round(report['skew']['mean_abs_angle_on_unskewed'], 2))
print(df.groupby("condition")[["blur_lapnorm","paper_brightness","contrast_rel","noise_rel","uneven_ratio","skew_deg"]].mean().round(3).to_string())
