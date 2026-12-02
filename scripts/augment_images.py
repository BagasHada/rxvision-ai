"""Augmentasi OpenCV: 8 kondisi per dokumen sumber. Ground truth dokumen sumber dipertahankan;
bbox ditransformasi untuk skew. image_condition = label multi-degradasi (ground truth IQA)."""
import json, random
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/synthetic/images"

def skew(img, rng):
    a = rng.choice([-1, 1]) * rng.uniform(4, 10); h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), a, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(240,240,240)), M
def low_light(img, rng):
    f = rng.uniform(0.30, 0.45); out = (255*((img/255.0)**1.4)*f).astype(np.uint8); return out
def blur(img, rng): return cv2.GaussianBlur(img, (0,0), rng.uniform(2.0, 3.2))
def noise(img, rng):
    n = np.random.RandomState(rng.randint(0,9999)).normal(0, rng.uniform(12, 20), img.shape)
    return np.clip(img.astype(np.float32)+n, 0, 255).astype(np.uint8)
def low_contrast(img, rng):
    a = rng.uniform(0.30, 0.42); return np.clip(190 + a*(img.astype(np.float32)-190), 0, 255).astype(np.uint8)
def uneven(img, rng):
    h, w = img.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h); d = np.sqrt((xx-cx)**2 + (yy-cy)**2) / np.hypot(w, h)
    g = np.clip(1.0 - rng.uniform(0.9, 1.3) * d, 0.25, 1.0)[..., None]
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)

CONDS = {  # nama -> daftar degradasi (ground truth multi-label)
    "normal": [], "skew": ["skew"], "low_illumination": ["low_illumination"], "blur": ["blur"],
    "noise": ["noise"], "low_contrast": ["low_contrast"], "uneven_lighting": ["uneven_lighting"],
    "combined": ["skew", "low_illumination", "noise"]}
FN = {"skew": skew, "low_illumination": low_light, "blur": blur, "noise": noise,
      "low_contrast": low_contrast, "uneven_lighting": uneven}

def poly_of(b, M=None):
    x0, y0, x1, y1 = b; P = np.array([[x0,y0,1],[x1,y0,1],[x1,y1,1],[x0,y1,1]], float)
    return (P @ M.T if M is not None else P)[:, :2].round(1).tolist()

def rot_bbox(b, M):
    x0, y0, x1, y1 = b; pts = np.array([[x0,y0,1],[x1,y0,1],[x1,y1,1],[x0,y1,1]], float) @ M.T
    return [int(pts[:,0].min()), int(pts[:,1].min()), int(pts[:,0].max()), int(pts[:,1].max())]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = json.load(open(ROOT / "data/annotations/synthetic_docs.json")); recs = []
    for d in docs:
        src = cv2.imread(str(ROOT / d["image_path"]))
        for cond, steps in CONDS.items():
            rng = random.Random(f"{d['document_id']}-{cond}"); img = src.copy(); M = None
            for s in ["skew", "low_illumination", "uneven_lighting", "low_contrast", "blur", "noise"]:
                if s in steps:
                    if s == "skew": img, M = skew(img, rng)
                    else: img = FN[s](img, rng)
            fields = json.loads(json.dumps(d["fields"]))
            if M is not None:
                pass
            for f in fields.values():
                for k, pk in (("bbox", "poly"), ("line_bbox", "line_poly")):
                    if f[k]:
                        f[pk] = poly_of(f[k], M)                      # poligon GT di frame citra (rotasi tepat, tidak membengkak)
                        if M is not None: f[k] = rot_bbox(f[k], M)    # bbox enclosing (aksesibilitas CSV)
            p = OUT / f"{d['document_id']}_{cond}.jpg"; cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            recs.append(dict(document_id=d["document_id"], image_id=f"{d['document_id']}_{cond}", image_path=str(p.relative_to(ROOT)),
                             writer_id=d["writer_id"], source="synthetic_digital", image_condition=cond, degradations=steps,
                             field_present=d["field_present"], complete=d["complete"], fields=fields))
    (ROOT / "data/annotations/synthetic_images.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1))
    print(len(recs), "citra")
if __name__ == "__main__": main()
