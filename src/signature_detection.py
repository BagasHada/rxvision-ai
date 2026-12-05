"""Conservative signature-presence handling.

The previous connected-component heuristic produced false positives on binder
rings, form rules, shadows and patient handwriting. Until a representative,
annotated signature dataset and ROI-aware classifier are validated, automatic
positive/negative decisions are disabled. The UI must request human review.
This module does NOT authenticate a signature.
"""

def detect_signature(binary, roi=None):
    return {
        "status": "uncertain",
        "score": 0.0,
        "bbox": None,
        "reason": (
            "Deteksi otomatis tanda tangan dinonaktifkan sementara karena false positive; "
            "petugas harus memeriksa area tanda tangan secara visual"
        ),
        "method": "manual_review_required",
    }
