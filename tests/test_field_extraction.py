import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.field_extraction import extract_fields

def line(text, conf=.95, box=(0,0,100,20)):
    return {"text":text,"conf":conf,"bbox":box}

def test_patient_name_does_not_capture_doctor_label():
    rows=[line("Nama Pasien",.95,(10,100,120,120)),line("Dokter",.99,(140,100,220,120))]
    out=extract_fields(rows)
    assert out["patient_name"]["value"] == ""
    assert out["patient_name"]["status"] == "uncertain"

def test_explicit_patient_name_spatial_pair():
    rows=[line("Nama Pasien",.95,(10,100,120,120)),line("Fanny NY",.75,(140,100,220,120))]
    out=extract_fields(rows)
    assert out["patient_name"]["value"] == "Fanny NY"

def test_sipa_not_used_as_doctor_sip():
    rows=[line("SIPA: 123/ABC/2024",.99,(10,10,250,30))]
    out=extract_fields(rows)
    assert out["sip"]["value"] == ""

def test_unlabelled_date_not_used():
    rows=[line("02/08/2026",.99,(10,200,120,220))]
    out=extract_fields(rows)
    assert out["prescription_date"]["value"] == ""

def test_date_requires_prescription_anchor():
    rows=[line("Tanggal Resep",.95,(10,100,120,120)),line("02/08/2026",.85,(140,100,250,120))]
    out=extract_fields(rows)
    assert out["prescription_date"]["value"] == "2026-08-02"

def test_birth_date_is_not_misread_as_age():
    rows=[line("Tanggal Lahir, Umur",.95,(10,100,170,120)),line("06/10/1952",.85,(190,100,300,120))]
    out=extract_fields(rows)
    assert out["patient_age"]["value"] == ""
    assert out["patient_age"]["status"] == "uncertain"
