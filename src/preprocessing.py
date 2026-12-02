"""Stage 3 - Adaptive Preprocessing. Hanya langkah yang direkomendasikan IQA yang dijalankan."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from .image_quality import QualityReport


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def deskew(gray, angle_deg):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def background_normalize(gray):
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((15, 15), np.uint8)), 51)
    diff = 255 - cv2.absdiff(gray, bg)
    return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)


def gamma_correct(gray, target=150.0):
    m = max(float(gray.mean()), 1.0)
    gamma = np.clip(np.log(target / 255.0) / np.log(m / 255.0), 0.4, 2.5)
    lut = np.array([(i / 255.0) ** gamma * 255 for i in range(256)], np.uint8)
    return cv2.LUT(gray, lut)


def perspective_correct(img):
    """Koreksi perspektif jika kontur dokumen 4 titik ditemukan (>=30% area); jika tidak, kembalikan apa adanya."""
    gray = to_gray(img)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_img = gray.shape[0] * gray.shape[1]
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < 0.3 * area_img:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(c) < 0.97 * area_img:
            pts = approx.reshape(4, 2).astype(np.float32)
            s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
            rect = np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                             pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)
            w = int(max(np.linalg.norm(rect[0]-rect[1]), np.linalg.norm(rect[3]-rect[2])))
            h = int(max(np.linalg.norm(rect[0]-rect[3]), np.linalg.norm(rect[1]-rect[2])))
            dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
            return cv2.warpPerspective(img, cv2.getPerspectiveTransform(rect, dst), (w, h)), True
    return img, False


@dataclass
class PreprocResult:
    gray: np.ndarray
    binary: np.ndarray            # teks hitam di latar putih
    steps: list
    matrix: np.ndarray            # 2x3: koordinat asli -> koordinat hasil (hanya deskew)
    perspective_applied: bool = False


def preprocess(img_bgr, report: QualityReport, enabled=True) -> PreprocResult:
    """enabled=False: baseline tanpa preprocessing adaptif (grayscale + threshold saja) untuk ablasi."""
    M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    if not enabled:
        g = to_gray(img_bgr)
        b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 12)
        return PreprocResult(g, b, ["grayscale", "adaptive_threshold"], M)
    steps, img, persp = [], img_bgr, False
    if "deskew" in report.recommendation or "background_normalize" in report.recommendation:
        pass
    img, warped = perspective_correct(img_bgr)
    if warped:
        steps.append("perspective_correction"); persp = True
    g = to_gray(img); steps.insert(0, "grayscale")
    rec = set(report.recommendation)
    if "deskew" in rec:
        h, w = g.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), report.skew_deg, 1.0)
        g = deskew(g, report.skew_deg); steps.append(f"deskew({report.skew_deg:.1f}deg)")
    if "gamma" in rec:
        g = gamma_correct(g); steps.append("gamma")
    if "background_normalize" in rec:
        g = background_normalize(g); steps.append("background_normalize")
    if "denoise" in rec:
        g = cv2.fastNlMeansDenoising(g, None, 10, 7, 21); steps.append("denoise_nlm")
    if "clahe" in rec or "gamma" in rec:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g); steps.append("clahe")
    if "sharpen" in rec:
        blur = cv2.GaussianBlur(g, (0, 0), 2)
        g = cv2.addWeighted(g, 1.5, blur, -0.5, 0); steps.append("unsharp_mask")
    b = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (0, 0), 1.6), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 12)
    steps.append("gaussian_preblur+adaptive_threshold")
    return PreprocResult(g, b, steps, M, persp)
