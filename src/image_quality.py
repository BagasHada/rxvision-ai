"""Stage 2 - Image Quality Assessment (OpenCV + NumPy).
Ambang dimuat dari src/iqa_thresholds.json (hasil scripts/calibrate_thresholds.py).
Konvensi: skew_deg = sudut koreksi (derajat, arah cv2: positif = CCW) yang harus diterapkan pada citra."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import cv2
import numpy as np

_TH_FILE = Path(__file__).with_name("iqa_thresholds.json")
DEFAULTS = {"min_side_px": 600, "blur_lapnorm": 0.02, "dark_paper": 150.0, "low_contrast_rel": 0.45,
            "skew_deg": 2.0, "noise_rel": 0.05, "uneven_ratio": 0.12,
            "reject_blur_factor": 0.25, "reject_paper": 40.0}

def load_thresholds():
    th = dict(DEFAULTS)
    if _TH_FILE.exists():
        th.update(json.loads(_TH_FILE.read_text()).get("thresholds", {}))
    return th

THRESHOLDS = load_thresholds()

@dataclass
class QualityReport:
    width: int; height: int
    blur_lapnorm: float; paper_brightness: float; contrast_rel: float
    skew_deg: float; noise_rel: float; uneven_ratio: float
    quality_score: float; conditions: list; processable: bool; recommendation: list
    def to_dict(self): return asdict(self)

def _norm(gray, long_side=1400):
    s = long_side / max(gray.shape)
    return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

def estimate_skew(gray):
    """Sudut koreksi via profil proyeksi horizontal (maks. ketajaman baris teks)."""
    s = 700 / max(gray.shape)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(small, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 15)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    h, w = ink.shape
    def score(a):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR)
        p = r.sum(1).astype(np.float64)
        return float(np.sum(np.diff(p) ** 2))
    coarse = max(np.arange(-15, 15.1, 1.0), key=score)
    return float(max(np.arange(coarse - 1, coarse + 1.01, 0.25), key=score))

def estimate_noise(gray):
    h, w = gray.shape
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6 * (w - 2) * (h - 2)))

def estimate_uneven(gray, grid=4):
    h, w = gray.shape
    v = [np.percentile(gray[i*h//grid:(i+1)*h//grid, j*w//grid:(j+1)*w//grid], 90) for i in range(grid) for j in range(grid)]
    m = float(np.mean(v)); return float(np.std(v) / m) if m > 0 else 0.0

def compute_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h0, w0 = gray.shape; g = _norm(gray)
    p90, p98, p2 = (float(np.percentile(g, q)) for q in (90, 98, 2))
    cabs = max(p98 - p2, 1.0)
    return dict(width=w0, height=h0, paper_brightness=p90, contrast_rel=cabs / max(p90, 1.0),
                blur_lapnorm=float(cv2.Laplacian(g, cv2.CV_64F).var()) / cabs ** 2,
                noise_rel=estimate_noise(g) / cabs, uneven_ratio=estimate_uneven(g), skew_deg=estimate_skew(g))

def assess_quality(img_bgr, th=None) -> QualityReport:
    th = th or THRESHOLDS; f = compute_features(img_bgr)
    cond, rec = [], []
    if f["blur_lapnorm"] < th["blur_lapnorm"]: cond.append("blur"); rec.append("sharpen")
    if f["paper_brightness"] < th["dark_paper"]: cond.append("low_illumination"); rec.append("gamma")
    if f["contrast_rel"] < th["low_contrast_rel"]: cond.append("low_contrast"); rec.append("clahe")
    if abs(f["skew_deg"]) > th["skew_deg"]: cond.append("skew"); rec.append("deskew")
    if f["noise_rel"] > th["noise_rel"]: cond.append("noise"); rec.append("denoise")
    if f["uneven_ratio"] > th["uneven_ratio"]: cond.append("uneven_lighting"); rec.append("background_normalize")
    if not cond: cond = ["normal"]
    processable = (min(f["width"], f["height"]) >= th["min_side_px"]
                   and f["blur_lapnorm"] >= th["reject_blur_factor"] * th["blur_lapnorm"]
                   and f["paper_brightness"] >= th["reject_paper"])
    if not processable: rec = ["reupload"]
    # skor 0-100: PROVISIONAL (bobot sama rata, belum divalidasi terhadap akurasi OCR)
    comp = [min(f["blur_lapnorm"] / (2 * th["blur_lapnorm"]), 1), min(f["paper_brightness"] / th["dark_paper"], 1),
            min(f["contrast_rel"] / th["low_contrast_rel"], 1), 1 - min(abs(f["skew_deg"]) / 10, 1),
            1 - min(f["noise_rel"] / (2 * th["noise_rel"]), 1), 1 - min(f["uneven_ratio"] / (2 * th["uneven_ratio"]), 1)]
    return QualityReport(f["width"], f["height"], round(f["blur_lapnorm"], 4), round(f["paper_brightness"], 1),
                         round(f["contrast_rel"], 3), round(f["skew_deg"], 2), round(f["noise_rel"], 4),
                         round(f["uneven_ratio"], 3), round(100 * float(np.mean(comp)), 1), cond, processable, rec)
