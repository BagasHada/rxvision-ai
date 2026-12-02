"""Pipeline terpadu RxVision AI: IQA -> preprocessing -> tanda tangan -> lokalisasi -> HTR -> ekstraksi -> screening."""
import cv2
from .image_quality import assess_quality
from .preprocessing import preprocess
from .text_localization import localize_lines, crop
from .signature_detection import detect_signature
from .field_extraction import extract_fields, CONF_OK
from .screening_engine import screen

def run_pipeline(img, backend, use_preproc=True, ignore_gate=False, conf_ok=CONF_OK):
    q = assess_quality(img)
    pre = preprocess(img, q, enabled=use_preproc)
    sig = detect_signature(pre.binary)
    excl = [sig["bbox"]] if sig["bbox"] else []
    boxes = localize_lines(pre.binary, exclude=excl)
    lines = []
    if hasattr(backend, "set_matrix"): backend.set_matrix(pre.matrix)
    for b in boxes:
        if hasattr(backend, "set_box"): backend.set_box(b)   # khusus OracleBackend (uji logika ekstraksi)
        t, c = backend.recognize(crop(pre.gray, b))
        if t.strip(): lines.append(dict(text=t.strip(), conf=c, bbox=b))
    fields = extract_fields(lines, conf_ok=conf_ok, sig=sig)
    s = screen(q, fields) if not ignore_gate or q.processable else screen(type(q)(**{**q.to_dict(), "processable": True}), fields)
    return dict(quality=q.to_dict(), preprocessing=pre.steps, pre=pre, signature=sig, line_boxes=boxes, lines=lines, fields=fields, screening=s)
