"""Split berdasarkan PENULIS (profil) -> tidak ada kebocoran antar dokumen sumber/augmentasi.
Menghasilkan annotations/synthetic_annotations.csv (flat) + split pada JSON."""
import json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SPLIT = {**{f"SYN{i:02d}": "train" for i in range(1, 9)}, "SYN09": "val", "SYN10": "val", "SYN11": "test", "SYN12": "test"}
FIELDS = ["doctor_name","sip","signature","patient_name","patient_age","prescription_date","patient_gender"]
recs = json.load(open(ROOT / "data/annotations/synthetic_images.json"))
rows = []
for r in recs:
    r["split"] = SPLIT[r["writer_id"]]
    row = dict(document_id=r["document_id"], image_id=r["image_id"], image_path=r["image_path"], writer_id=r["writer_id"],
               source=r["source"], split=r["split"], image_condition=r["image_condition"], complete=r["complete"])
    for f in FIELDS:
        row[f if f != "signature" else "signature_presence"] = r["fields"][f]["text"] if f != "signature" else r["field_present"]["signature"]
        row[f"bbox_{f}"] = json.dumps(r["fields"][f]["bbox"])
    rows.append(row)
(ROOT / "data/annotations/synthetic_images.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1))
with open(ROOT / "data/annotations/synthetic_annotations.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print(collections.Counter(r["split"] for r in recs))
for s in ("train","val","test"):
    print(s, "dokumen sumber:", len({r["document_id"] for r in recs if r["split"]==s}), "writer:", sorted({r["writer_id"] for r in recs if r["split"]==s}))
a = {r["document_id"]: r["split"] for r in recs}; assert all(a[r["document_id"]] == r["split"] for r in recs)
print("cek kebocoran: OK (1 dokumen sumber = 1 split)")
