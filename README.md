# Nayowa VTO — Backend API (DensePose)

Backend Virtual Try-On Batik Papua berbasis **DensePose** dan **OpenCV Normal Mapping**.

## Struktur Direktori

- `server.py` — HTTP server built-in Python (tanpa dependensi web tambahan, port `8000`)
- `main.py` — Alternatif server berbasis FastAPI + Uvicorn
- `vto_core.py` — Modul inti pemrosesan DensePose, *normal mapping*, dan *auto-download* bobot model
- `densepose/` & `configs/` — Modul dan konfigurasi DensePose
- `papua/` — Tekstur motif batik Papua (`cendrawasih`, `tifa`, `asmat`, `komoro`)
- `models/` — Folder penyimpanan bobot model `model_final_162be9.pkl` (di-ignore oleh Git)

## Instalasi

1. Buat dan aktifkan virtual environment Python (disarankan Python 3.10–3.12):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependensi utama:
   ```bash
   pip install -r requirements.txt
   ```

3. Install `detectron2`:
   ```bash
   pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
   ```

## Menjalankan Server

```bash
./start.sh
```

Atau langsung dengan Python:
```bash
python server.py
```

Atau menggunakan FastAPI/Uvicorn (jika `fastapi` & `uvicorn` terpasang):
```bash
python -m uvicorn main:app --reload --port 8000
```

> **Catatan Model AI (~244 MB):** File `model_final_162be9.pkl` tidak disertakan di Git karena melebihi batas ukuran file GitHub. Saat server pertama kali dijalankan, `vto_core.py` akan mengunduhnya otomatis ke `models/model_final_162be9.pkl`. Anda juga dapat mengunduhnya manual dari:
> https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl

## Endpoint API

- `GET /api/health` — Cek status kesiapan model & daftar motif batik
- `POST /api/process` — Kirim `{ "image": "<base64>", "batik": "cendrawasih" }` untuk memproses frame
