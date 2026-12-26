"""
Backend FastAPI untuk Virtual Try-On Batik Papua.
Menggunakan DensePose untuk mendeteksi tubuh dan mengoverlay tekstur batik.

Jalankan dengan:
    cd backend
    python -m uvicorn main:app --reload --port 8000
"""

import base64
import os
import threading
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import vto_core


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = threading.Thread(target=vto_core.init_model, daemon=True)
    t.start()
    yield


app = FastAPI(
    title="Nayowa VTO API",
    description="Virtual Try-On Batik Papua menggunakan DensePose",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessRequest(BaseModel):
    image: str
    batik: str = "cendrawasih"


class ProcessResponse(BaseModel):
    result: str
    detected: bool
    latency_ms: float


@app.get("/api/health")
def health():
    status = "ready" if vto_core.model_ready else ("error" if vto_core.model_error else "loading")
    return {
        "status": status,
        "model_ready": vto_core.model_ready,
        "error": vto_core.model_error,
        "available_batik": list(vto_core.BATIK_PATHS.keys()),
    }


@app.post("/api/process", response_model=ProcessResponse)
def process_frame(req: ProcessRequest):
    if not vto_core.model_ready:
        if vto_core.model_error:
            raise HTTPException(503, detail=f"Model error: {vto_core.model_error}")
        raise HTTPException(503, detail="Model sedang dimuat, coba lagi sebentar...")

    t0 = time.perf_counter()

    try:
        _, b64data = req.image.split(",", 1) if "," in req.image else ("", req.image)
        img_bytes = base64.b64decode(b64data)
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Gambar tidak valid")
    except Exception as e:
        raise HTTPException(400, detail=f"Invalid image: {e}")
    t_dec = time.perf_counter()

    try:
        result_frame, detected = vto_core.process_frame_image(frame, req.batik)
    except Exception as e:
        raise HTTPException(400, detail=f"Invalid batik: {e}")
    t_proc = time.perf_counter()

    _, buf = cv2.imencode(".jpg", result_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    result_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    t_end = time.perf_counter()

    decode_ms = (t_dec - t0) * 1000
    encode_ms = (t_end - t_proc) * 1000
    latency = round((t_end - t0) * 1000, 1)
    fps = (1000.0 / latency) if latency > 0 else 0.0
    tm = vto_core.last_timings
    print(
        f"[VTO][PERF] det={detected} | dec={decode_ms:.1f}ms res={tm['resize_ms']:.1f}ms "
        f"infer={tm['infer_ms']:.1f}ms ext={tm['extract_ms']:.1f}ms vto={tm['vto_ms']:.1f}ms "
        f"enc={encode_ms:.1f}ms | total={latency:.1f}ms ({fps:.1f} FPS)",
        flush=True,
    )

    return ProcessResponse(
        result=result_b64,
        detected=detected,
        latency_ms=latency,
    )
