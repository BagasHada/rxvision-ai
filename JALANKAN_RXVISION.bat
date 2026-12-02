@echo off
cd /d "%~dp0"
echo ==========================================
echo        RxVision AI - Demo Lokal
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher tidak ditemukan. Pasang Python 3.10/3.11 dan centang Add to PATH.
  pause
  exit /b 1
)
if not exist .venv (
  py -3.11 -m venv .venv
  if errorlevel 1 py -3.10 -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Gagal memasang dependensi. Periksa koneksi internet dan versi Python.
  pause
  exit /b 1
)
streamlit run app.py
pause
