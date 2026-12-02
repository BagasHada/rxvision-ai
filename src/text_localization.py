"""Stage 4 - Lokalisasi teks pada layout BEBAS (tanpa template/kotak tetap): grouping komponen tinta menjadi baris."""
import cv2, numpy as np

def _ink(binary, exclude=(), margin=6):
    ink = 255 - binary
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 12
    ink = np.where(keep[lab], 255, 0).astype(np.uint8)
    for (x0, y0, x1, y1) in exclude:
        ink[max(y0 - margin, 0):y1 + margin, max(x0 - margin, 0):x1 + margin] = 0
    return ink

def localize_lines(binary, exclude=(), min_h=14, min_w=20):
    """Return list[(x0,y0,x1,y1)] diurut atas->bawah, kiri->kanan."""
    ink = _ink(binary, exclude)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    hmed = float(np.median(hs)) if len(hs) else 20.0
    kw = int(max(20, 1.8 * hmed))
    dil = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
    n2, lab2, _, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    boxes = []
    for j in range(1, n2):
        ys, xs = np.where((lab2 == j) & (ink > 0))
        if len(xs) == 0: continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if (y1 - y0) >= min_h and (x1 - x0) >= min_w:
            boxes.append((int(x0), int(y0), int(x1), int(y1)))
    # urut baris: kelompokkan pusat-y, lalu x
    boxes.sort(key=lambda b: ((b[1] + b[3]) // 2 // 25, b[0]))
    return sorted(boxes, key=lambda b: (b[1], b[0]))

def crop(gray, box, pad=10):
    x0, y0, x1, y1 = box; h, w = gray.shape
    c = gray[max(y0 - pad, 0):min(y1 + pad, h), max(x0 - pad, 0):min(x1 + pad, w)]
    return cv2.copyMakeBorder(c, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=int(np.median(gray)))
