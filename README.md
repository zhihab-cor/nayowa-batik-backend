# Nayowa Batik Papua — Backend API & AI Engine (DensePose)

Layanan Backend REST API dan mesin *Computer Vision* untuk fitur **Real-Time Virtual Try-On (Coba AR)** pada platform **Nayowa Batik Papua**, dibangun menggunakan **Python**, **PyTorch**, **Detectron2 / DensePose**, dan **OpenCV Normal Mapping**.

## Repositori Terkait (Sistem Lengkap)

Proyek **Nayowa Batik Papua** terdiri dari dua repositori publik yang saling terintegrasi:
- **Backend API & AI Virtual Try-On (Repositori ini):** https://github.com/zhihab-cor/nayowa-batik-backend
- **Frontend Website (React + Vite):** https://github.com/zhihab-cor/nayowa-batik-frontend

> **Catatan Database & Model AI:**
> - Sistem ini **tidak memerlukan database eksternal** (SQL/NoSQL). Seluruh aset tekstur motif batik Papua sudah disertakan langsung di dalam direktori `papua/`.
> - File bobot model AI DensePose (`model_final_162be9.pkl`, ukuran ~244 MB) tidak disimpan di dalam Git karena melebihi batas ukuran file GitHub, namun **akan diunduh secara otomatis** ke folder `models/` saat server pertama kali dijalankan.

---

## Prasyarat Sistem

- **Python** versi `3.10`, `3.11`, atau `3.12`
- **Git** serta *build tools* C/C++ standar (Xcode Command Line Tools di macOS / `build-essential` di Linux) untuk kompilasi `detectron2`
- Koneksi internet pada saat pertama kali menjalankan server (untuk pengunduhan otomatis bobot model ~244 MB jika belum tersedia di `models/`)
- Mendukung akselerasi perangkat keras **Apple Silicon (MPS)**, **NVIDIA GPU (CUDA)**, maupun fallback **CPU** secara otomatis

---

## Petunjuk Instalasi & Menjalankan Secara Lokal

1. **Clone repositori backend:**
   ```bash
   git clone https://github.com/zhihab-cor/nayowa-batik-backend.git
   cd nayowa-batik-backend
   ```

2. **Buat dan aktifkan *virtual environment* Python:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   *(Untuk pengguna Windows PowerShell: `venv\Scripts\Activate.ps1`)*

3. **Install dependensi utama Python:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install `detectron2`:**
   ```bash
   pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
   ```

5. **Jalankan server Backend VTO (Port `8000`):**
   Menggunakan skrip bawaan (macOS/Linux):
   ```bash
   chmod +x start.sh
   ./start.sh
   ```
   Atau jalankan langsung menggunakan Python:
   ```bash
   python server.py
   ```
   Atau menggunakan alternatif **FastAPI + Uvicorn**:
   ```bash
   python -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```

6. **Verifikasi Kesiapan Server:**
   Saat pertama kali dijalankan, tunggu hingga terminal menampilkan `[VTO] ✅ Model siap!`, lalu buka atau uji endpoint kesehatan server:
   ```bash
   curl http://localhost:8000/api/health
   ```
   Contoh respons ketika model siap:
   ```json
   {
     "status": "ready",
     "model_ready": true,
     "error": null,
     "available_batik": ["cendrawasih", "cendrawasih1", "tifa", "asmat", "komoro", "sentani", "raja_ampat"]
   }
   ```

> **Penyesuaian Performa (Opsional):** Resolusi inferensi bawaan adalah `VTO_INFER_WIDTH=512` (optimal untuk GPU/Apple Silicon MPS). Jika dijalankan pada perangkat CPU dengan spesifikasi terbatas, Anda dapat menurunkannya (misalnya `VTO_INFER_WIDTH=384 python server.py`) agar latensi tetap ringan.

> **Unduh Manual Bobot Model (Opsional):** Jika ingin mengunduh bobot model secara manual sebelum menjalankan server, simpan berkas berikut ke `models/model_final_162be9.pkl`:
> https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl

---

## Spesifikasi Endpoint API

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Memeriksa status kesiapan model DensePose (`loading` / `ready` / `error`), daftar motif batik yang tersedia, serta metrik performa inferensi. |
| `POST` | `/api/process` | Menerima JSON `{ "image": "<base64_jpeg>", "batik": "cendrawasih" }` dan mengembalikan *frame* hasil *Virtual Try-On* dalam format *base64* beserta telemetri waktu pemrosesan. |

---

## Struktur Direktori Utama

```text
nayowa-batik-backend/
├── server.py         # HTTP server ringan berbasis Python http.server (port 8000)
├── main.py           # Alternatif server REST API berbasis FastAPI + Uvicorn
├── vto_core.py       # Mesin inti inferensi DensePose, caching, normal mapping, & auto-download model
├── start.sh          # Skrip peluncur cepat server backend
├── requirements.txt  # Daftar dependensi paket Python
├── papua/            # Aset tekstur motif batik Papua (cendrawasih, tifa, asmat, komoro, sentani, raja_ampat)
├── configs/          # Konfigurasi arsitektur model DensePose R-50 FPN
├── densepose/        # Modul pemetaan permukaan tubuh 3D DensePose (Detectron2)
└── models/           # Lokasi penyimpanan bobot model_final_162be9.pkl (otomatis dibuat/diunduh)
```

---

## Lisensi & Kredit Komponen Pihak Ketiga

Proyek ini menggunakan pustaka dan modul *open-source* pihak ketiga sesuai dengan ketentuan lisensi masing-masing:

- **[Detectron2 & DensePose](https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose)** (termasuk modul pada direktori `densepose/` dan `configs/`, Copyright © Facebook, Inc. / Meta Platforms, Inc. and its affiliates) — **Apache License 2.0**
- **[OpenCV (`opencv-python`)](https://opencv.org/)** — **Apache License 2.0**
- **[PyTorch](https://pytorch.org/)** — **BSD-3-Clause License**
- **[NumPy](https://numpy.org/)** — **BSD-3-Clause License**
- **[FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), & [Pydantic](https://docs.pydantic.dev/)** — **MIT / BSD-3-Clause License**
- **[Pillow (PIL Fork)](https://python-pillow.org/)** — **MIT-CMU License**
