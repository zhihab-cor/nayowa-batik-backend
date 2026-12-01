"""
Modul inti Virtual Try-On (VTO) Batik Papua berbasis DensePose.
Digunakan bersama oleh server.py (built-in HTTP) dan main.py (FastAPI).
"""

import os
import sys
import traceback
import urllib.request

import cv2
import numpy as np
import torch

# ── Path setup (mendukung repo mandiri maupun struktur workspace lama) ────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

DENSEPOSE_DIR = (
    BASE_DIR
    if os.path.isdir(os.path.join(BASE_DIR, "densepose"))
    else os.path.join(PROJECT_DIR, "detectron2", "projects", "DensePose")
)
DETECTRON2_DIR = os.path.join(PROJECT_DIR, "detectron2")

for path in (BASE_DIR, DENSEPOSE_DIR, DETECTRON2_DIR):
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from densepose import add_densepose_config
from densepose.vis.extractor import DensePoseResultExtractor

# ── Konfigurasi aset & model ─────────────────────────────────────────────────
MODEL_FILENAME = "model_final_162be9.pkl"
MODEL_URL = (
    "https://dl.fbaipublicfiles.com/densepose/"
    "densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl"
)

PAPUA_DIR = (
    os.path.join(BASE_DIR, "papua")
    if os.path.isdir(os.path.join(BASE_DIR, "papua"))
    else os.path.join(PROJECT_DIR, "papua")
)

CONFIG_PATH = (
    os.path.join(BASE_DIR, "configs", "densepose_rcnn_R_50_FPN_s1x.yaml")
    if os.path.exists(os.path.join(BASE_DIR, "configs", "densepose_rcnn_R_50_FPN_s1x.yaml"))
    else os.path.join(DENSEPOSE_DIR, "configs", "densepose_rcnn_R_50_FPN_s1x.yaml")
)

# ── Bagian tubuh untuk baju (1-2: Torso, 15-22: Lengan) ─────────────────────
CLOTH_PARTS = {1, 2, 15, 16, 17, 18, 19, 20, 21, 22}

# ── Parameter rendering ──────────────────────────────────────────────────────
BUMP_STRENGTH = 1.8
AMBIENT = 0.40
DIFFUSE = 0.65
SPECULAR = 0.18
SHININESS = 24
FABRIC_STR = 0.05
OPACITY = 0.95
SHADOW_MIX = 0.25
INFER_WIDTH = 320

LIGHT_DIR = np.array([0.4, -0.6, 1.0], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

# ── Daftar batik yang tersedia ───────────────────────────────────────────────
BATIK_PATHS = {
    "cendrawasih": os.path.join(PAPUA_DIR, "cendrawasih2.jpg"),
    "cendrawasih1": os.path.join(PAPUA_DIR, "cendrawasih.jpg"),
    "tifa": os.path.join(PAPUA_DIR, "tifa honai.jpg"),
    "asmat": os.path.join(PAPUA_DIR, "batik asmat.jpg"),
    "komoro": os.path.join(PAPUA_DIR, "batik komoro.jpg"),
}

# ── Global state ─────────────────────────────────────────────────────────────
predictor = None
extractor = None
batik_cache = {}
model_ready = False
model_error = None


def ensure_model_weights() -> str:
    """Pastikan file bobot DensePose tersedia; unduh otomatis jika belum ada."""
    local_weights = os.path.join(BASE_DIR, "models", MODEL_FILENAME)
    if os.path.exists(local_weights):
        return local_weights

    legacy_weights = os.path.join(PROJECT_DIR, "detectron2", "projects", "DensePose", MODEL_FILENAME)
    if os.path.exists(legacy_weights):
        return legacy_weights

    os.makedirs(os.path.dirname(local_weights), exist_ok=True)
    tmp_path = local_weights + ".tmp"
    print(f"[VTO] Bobot model belum ada, mengunduh dari {MODEL_URL} (~244 MB)...")

    def _progress(block_num, block_size, total_size):
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        if block_num % 200 == 0 or downloaded >= total_size:
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"[VTO] Unduh model: {pct:.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)")

    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path, reporthook=_progress)
        os.replace(tmp_path, local_weights)
        print(f"[VTO] ✓ Model tersimpan di {local_weights}")
        return local_weights
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def compute_normal_map(texture_rgb: np.ndarray, bump_strength: float = BUMP_STRENGTH) -> np.ndarray:
    """Hasilkan normal map dari tekstur batik menggunakan operator Sobel."""
    gray = cv2.cvtColor((texture_rgb * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * bump_strength
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * bump_strength
    norm_len = np.sqrt(dx**2 + dy**2 + 1.0) + 1e-8
    return np.stack([-dx / norm_len, -dy / norm_len, np.ones_like(dx) / norm_len], axis=-1).astype(np.float32)


def generate_fabric_grain(h: int, w: int, freq: int = 12, strength: float = FABRIC_STR) -> np.ndarray:
    """Hasilkan pola serat kain sintetis untuk realisme tekstur."""
    x = np.linspace(0, freq * 2 * np.pi, w, dtype=np.float32)
    y = np.linspace(0, freq * 2 * np.pi, h, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    return np.clip(1.0 + np.sin(X) * np.sin(Y) * strength, 0.8, 1.2).astype(np.float32)


def apply_lighting(warped_normal: np.ndarray) -> np.ndarray:
    """Hitung pencahayaan Blinn-Phong dari normal map yang sudah di-warp."""
    diffuse = np.clip((warped_normal * LIGHT_DIR).sum(axis=-1), 0, 1)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vec = LIGHT_DIR + view_dir
    half_vec /= np.linalg.norm(half_vec) + 1e-8
    spec_dot = np.clip((warped_normal * half_vec).sum(axis=-1), 0, 1)
    return np.clip(AMBIENT + DIFFUSE * diffuse + SPECULAR * (spec_dot**SHININESS), 0, 2.0).astype(np.float32)


def apply_vto(
    frame: np.ndarray,
    results,
    boxes_xywh,
    batik_texture: np.ndarray,
    normal_map: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Tempelkan tekstur batik ke area pakaian berdasarkan hasil UV DensePose."""
    if results is None or boxes_xywh is None:
        return frame

    result_frame = frame.copy()
    h, w = frame.shape[:2]
    bh, bw = batik_texture.shape[:2]

    for i, result_i in enumerate(results):
        box = boxes_xywh[i].cpu().numpy()
        bx = int(box[0] * scale)
        by = int(box[1] * scale)
        bw_box = int(box[2] * scale)
        bh_box = int(box[3] * scale)
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w, bx + bw_box), min(h, by + bh_box)
        aw, ah = x2 - x1, y2 - y1
        if aw <= 0 or ah <= 0:
            continue

        labels_raw = result_i.labels.cpu().numpy()
        uv_raw = result_i.uv.clamp(0, 1).cpu().numpy()
        labels = cv2.resize(labels_raw.astype(np.float32), (aw, ah), interpolation=cv2.INTER_NEAREST).astype(int)
        u_map = cv2.resize(uv_raw[0], (aw, ah), interpolation=cv2.INTER_LINEAR)
        v_map = cv2.resize(uv_raw[1], (aw, ah), interpolation=cv2.INTER_LINEAR)

        cloth_mask = np.zeros((ah, aw), dtype=bool)
        for part in CLOTH_PARTS:
            cloth_mask |= labels == part
        if not cloth_mask.any():
            continue

        map_x = (u_map * (bw - 1)).astype(np.float32)
        map_y = ((1.0 - v_map) * (bh - 1)).astype(np.float32)
        warped_batik = cv2.remap(batik_texture, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        warped_normal = cv2.remap(normal_map, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        lighting = apply_lighting(warped_normal)
        lit_batik = np.clip(warped_batik * np.stack([lighting] * 3, axis=-1), 0, 1)
        grain = generate_fabric_grain(ah, aw, strength=FABRIC_STR)
        lit_batik = np.clip(lit_batik * np.stack([grain] * 3, axis=-1), 0, 1)

        if SHADOW_MIX > 0:
            orig = frame[y1:y2, x1:x2].astype(np.float32) / 255.0
            shadow = cv2.GaussianBlur(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            multiplier = np.stack([shadow] * 3, axis=-1) * SHADOW_MIX + (1.0 - SHADOW_MIX)
            blended = np.clip(lit_batik * multiplier, 0, 1)
        else:
            blended = lit_batik

        soft_mask = np.clip(cv2.GaussianBlur(cloth_mask.astype(np.float32), (7, 7), 0) * OPACITY, 0, 1)
        soft_3ch = np.stack([soft_mask] * 3, axis=-1)
        result_region = result_frame[y1:y2, x1:x2].astype(np.float32) / 255.0
        result_frame[y1:y2, x1:x2] = np.clip(
            (blended * soft_3ch + result_region * (1.0 - soft_3ch)) * 255, 0, 255
        ).astype(np.uint8)

    return result_frame


def load_batik_texture(name: str):
    """Muat tekstur batik dan normal map dengan cache di memori."""
    if name in batik_cache:
        return batik_cache[name]
    path = BATIK_PATHS.get(name, BATIK_PATHS["cendrawasih"])
    if not os.path.exists(path):
        path = BATIK_PATHS["cendrawasih"]
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Tidak bisa membaca gambar batik: {path}")
    texture = img.astype(np.float32) / 255.0
    nmap = compute_normal_map(texture, BUMP_STRENGTH)
    batik_cache[name] = (texture, nmap)
    return texture, nmap


def init_model():
    """Inisialisasi model DensePose dan preload tekstur batik."""
    global predictor, extractor, model_ready, model_error
    try:
        weights_path = ensure_model_weights()

        print("[VTO] Memuat konfigurasi DensePose...")
        cfg = get_cfg()
        add_densepose_config(cfg)
        cfg.merge_from_file(CONFIG_PATH)
        cfg.MODEL.WEIGHTS = weights_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7

        if torch.backends.mps.is_available():
            print("[VTO] Menggunakan MPS (Apple Silicon)")
            cfg.MODEL.DEVICE = "mps"
        elif torch.cuda.is_available():
            print("[VTO] Menggunakan CUDA GPU")
            cfg.MODEL.DEVICE = "cuda"
        else:
            print("[VTO] Menggunakan CPU")
            cfg.MODEL.DEVICE = "cpu"

        print("[VTO] Memuat model DensePose (30-60 detik pertama kali)...")
        predictor = DefaultPredictor(cfg)
        extractor = DensePoseResultExtractor()

        print("[VTO] Preloading tekstur batik...")
        for name in BATIK_PATHS:
            try:
                load_batik_texture(name)
                print(f"  ✓ {name}")
            except Exception as exc:
                print(f"  ✗ {name}: {exc}")

        model_ready = True
        print("[VTO] ✅ Model siap!")
    except Exception as exc:
        model_error = str(exc)
        print(f"[VTO] ❌ Error: {exc}")
        traceback.print_exc()


def process_frame_image(frame: np.ndarray, batik_name: str):
    """Jalankan inferensi DensePose dan overlay batik pada frame BGR."""
    batik_texture, normal_map = load_batik_texture(batik_name)
    orig_h, orig_w = frame.shape[:2]
    scale_factor = INFER_WIDTH / orig_w
    infer_h = max(1, int(orig_h * scale_factor))
    small_frame = cv2.resize(frame, (INFER_WIDTH, infer_h))

    detected = False
    with torch.no_grad():
        outputs = predictor(small_frame)

    if "instances" in outputs:
        results, boxes_xywh = extractor(outputs["instances"])
        if results:
            detected = True
            result_frame = apply_vto(
                frame,
                results,
                boxes_xywh,
                batik_texture,
                normal_map,
                scale=1.0 / scale_factor,
            )
            return result_frame, detected

    return frame, detected
