"""
Backend untuk Virtual Try-On Batik Papua
Menggunakan Python built-in http.server (tanpa dependensi eksternal tambahan).

Jalankan dengan:
    cd backend
    python server.py
"""

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

import vto_core


class VTOHandler(BaseHTTPRequestHandler):
    """HTTP handler untuk endpoint /api/health dan /api/process."""

    def log_message(self, format, *args):
        pass

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/api/health", "/api/health/"):
            self._handle_health()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path in ("/api/process", "/api/process/"):
            self._handle_process()
        else:
            self.send_response(404)
            self.end_headers()

    def _json_response(self, status, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _handle_health(self):
        status = "ready" if vto_core.model_ready else ("error" if vto_core.model_error else "loading")
        self._json_response(200, {
            "status": status,
            "model_ready": vto_core.model_ready,
            "error": vto_core.model_error,
            "available_batik": list(vto_core.BATIK_PATHS.keys()),
        })

    def _handle_process(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            req = json.loads(body)
        except Exception as e:
            self._json_response(400, {"detail": f"Bad request: {e}"})
            return

        if not vto_core.model_ready:
            msg = f"Model error: {vto_core.model_error}" if vto_core.model_error else "Model sedang dimuat..."
            self._json_response(503, {"detail": msg})
            return

        t0 = time.perf_counter()

        try:
            image_b64 = req.get("image", "")
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(image_b64)
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Gambar tidak valid")
        except Exception as e:
            self._json_response(400, {"detail": f"Invalid image: {e}"})
            return
        t_dec = time.perf_counter()

        batik_name = req.get("batik", "cendrawasih")
        try:
            result_frame, detected = vto_core.process_frame_image(frame, batik_name)
        except Exception as e:
            self._json_response(400, {"detail": f"Invalid batik: {e}"})
            return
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

        self._json_response(200, {
            "result": result_b64,
            "detected": detected,
            "latency_ms": latency,
        })


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 8000))

    t = threading.Thread(target=vto_core.init_model, daemon=True)
    t.start()

    server = HTTPServer(("0.0.0.0", PORT), VTOHandler)
    print("═══════════════════════════════════════════════════════")
    print(f"  🦅  Nayowa VTO Server — http://localhost:{PORT}")
    print("═══════════════════════════════════════════════════════")
    print(f"  Health : http://localhost:{PORT}/api/health")
    print(f"  Process: POST http://localhost:{PORT}/api/process")
    print("  Model  : DensePose sedang dimuat di background...")
    print("═══════════════════════════════════════════════════════")
    print("  Tekan Ctrl+C untuk berhenti")
    print("")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[VTO] Server dihentikan.")
        server.server_close()
