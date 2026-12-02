"""Uji detektor tanda tangan pada val+test sintetis (hanya keberadaan)."""
import json, sys, collections
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.image_quality import assess_quality
from src.preprocessing import preprocess
from src.signature_detection import detect_signature
recs = json.load(open(ROOT / "data/annotations/synthetic_images.json"))
tp = fp = fn = tn = 0; err = collections.Counter(); unc = 0
for r in recs:
    if r["split"] == "train": continue
    img = cv2.imread(str(ROOT / r["image_path"])); q = assess_quality(img); pre = preprocess(img, q); s = detect_signature(pre.binary)
    pos = s["status"] == "present"; gt = r["field_present"]["signature"]; unc += s["status"] == "uncertain"
    tp += pos and gt; fp += pos and not gt; fn += (not pos) and gt; tn += (not pos) and not gt
    if pos != gt: err[(r["image_condition"], "FP" if pos else "FN")] += 1
print("signature val+test: TP", tp, "FP", fp, "FN", fn, "TN", tn, "uncertain", unc, "| P", round(tp / max(tp + fp, 1), 3), "R", round(tp / max(tp + fn, 1), 3))
print(dict(err))
