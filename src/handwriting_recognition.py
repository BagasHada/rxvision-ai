"""Stage 5 - Backend HTR yang dapat ditukar. recognize(gray_crop) -> (teks, confidence 0..1).
- TesseractBackend : baseline yang berjalan di sandbox (BUKAN HTR; dilatih untuk teks cetak).
- TrOCRBackend     : pretrained microsoft/trocr-base-handwritten; membutuhkan torch+transformers+HuggingFace (jalankan di Colab).
- OracleBackend    : mengembalikan teks ground truth; HANYA untuk menguji logika ekstraksi (batas atas), bukan HTR."""
import numpy as np, cv2

class HTRBackend:
    name = "base"
    def recognize(self, gray_crop): raise NotImplementedError

class TesseractBackend(HTRBackend):
    """OCR teks cetak. Mengutamakan traineddata Indonesia + Inggris bila tersedia.

    Catatan: Tesseract bukan HTR; hasil tulisan tangan bebas tidak dijamin.
    """
    name = "tesseract-indonesian"
    def __init__(self, lang="ind+eng", psm=7):
        import pytesseract
        self.pt = pytesseract
        self.cfg = f"--oem 1 --psm {psm}"
        try:
            available = set(self.pt.get_languages(config=""))
        except Exception:
            available = set()
        requested = lang.split("+")
        self.lang = "+".join(x for x in requested if x in available) or ("eng" if "eng" in available else (next(iter(available)) if available else lang))
        self.available_languages = sorted(available)
        self.indonesian_available = "ind" in available
    def recognize(self, gray_crop):
        d = self.pt.image_to_data(gray_crop, lang=self.lang, config=self.cfg, output_type=self.pt.Output.DICT)
        words = [(t, float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
        if not words: return "", 0.0
        return " ".join(w for w, _ in words), float(np.mean([c for _, c in words])) / 100.0

class TrOCRBackend(HTRBackend):
    name = "trocr-base-handwritten"
    def __init__(self, model_id="microsoft/trocr-base-handwritten", device=None):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch; self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self.device).eval()
    def recognize(self, gray_crop):
        rgb = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2RGB) if gray_crop.ndim == 2 else gray_crop
        pv = self.proc(images=rgb, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(pv, max_new_tokens=48, num_beams=3, output_scores=True, return_dict_in_generate=True)
        text = self.proc.batch_decode(out.sequences, skip_special_tokens=True)[0]
        conf = float(self.torch.exp(out.sequences_scores[0] / max(out.sequences.shape[1] - 1, 1))) if getattr(out, "sequences_scores", None) is not None else 0.0
        return text.strip(), max(0.0, min(conf, 1.0))

class OracleBackend(HTRBackend):
    """Dipakai hanya pada evaluasi logika ekstraksi: cocokkan kotak baris -> teks GT berdasarkan overlap."""
    name = "oracle(GT)"
    def __init__(self, gt_fields): self.gt = gt_fields; self.box = None; self.M = None
    def set_matrix(self, M): self.M = M
    def _tx(self, f):
        poly = f.get("line_poly"); b = f["line_bbox"]
        P = np.hstack([np.array(poly, float), np.ones((4, 1))]) if poly else np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[2], b[3], 1], [b[0], b[3], 1]], float)
        pts = P @ (np.asarray(self.M).T if self.M is not None else np.array([[1, 0], [0, 1], [0, 0]], float))
        return [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
    def set_box(self, box): self.box = box
    def recognize(self, gray_crop):
        best, bt = 0.0, ""
        for f in self.gt.values():
            if f.get("line_bbox") and f.get("raw"):
                lb = self._tx(f); x0, y0 = max(lb[0], self.box[0]), max(lb[1], self.box[1]); x1, y1 = min(lb[2], self.box[2]), min(lb[3], self.box[3])
                inter = max(0, x1 - x0) * max(0, y1 - y0); u = (lb[2]-lb[0])*(lb[3]-lb[1]) + (self.box[2]-self.box[0])*(self.box[3]-self.box[1]) - inter
                iou = inter / u if u else 0
                if iou > best: best, bt = iou, (f.get("label", "") + f["raw"])
        return (bt, 0.99) if best > 0.4 else ("", 0.0)
