import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.signature_detection import detect_signature

def test_signature_never_auto_positive_without_validated_model():
    import numpy as np
    result=detect_signature(np.full((300,200),255,dtype=np.uint8))
    assert result["status"] == "uncertain"
    assert result["bbox"] is None
    assert result["method"] == "manual_review_required"
