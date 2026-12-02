"""Unduh dataset publik ke data/public/. TIDAK TERUJI di sandbox (domain Mendeley diblokir) — jalankan di Colab/lokal.
Jika endpoint API gagal, unduh manual dari halaman dataset (tombol 'Download All') dan letakkan ZIP di data/public/<nama>/."""
import sys, json, zipfile, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # nama: (id, versi, lisensi)
    "rxhandbd": ("dsb5r6vskg", 3, "CC BY 4.0"),
    "bilingual_prescriptions": ("tg2hm7n2bs", 2, "CC BY 4.0"),
    "bangladesh_curated": ("k62rfd23kz", 2, "CC BY 4.0"),
}
def fetch(name):
    did, ver, lic = DATASETS[name]; dest = ROOT / "data/public" / name; dest.mkdir(parents=True, exist_ok=True)
    api = f"https://data.mendeley.com/public-api/datasets/{did}/files?folder_id=root&version={ver}"
    try:
        files = json.load(urllib.request.urlopen(api, timeout=60))
        for f in files:
            url = f["content_details"]["download_url"]; out = dest / f["filename"]
            print("unduh", f["filename"]); urllib.request.urlretrieve(url, out)
            if out.suffix == ".zip": zipfile.ZipFile(out).extractall(dest)
        (dest / "SOURCE.txt").write_text(f"https://data.mendeley.com/datasets/{did}/{ver}\nLisensi: {lic} (wajib atribusi)\n")
    except Exception as e:
        print(f"[GAGAL] {name}: {e}\nUnduh manual: https://data.mendeley.com/datasets/{did}/{ver} -> simpan di {dest}")
if __name__ == "__main__":
    for n in (sys.argv[1:] or DATASETS): fetch(n)
