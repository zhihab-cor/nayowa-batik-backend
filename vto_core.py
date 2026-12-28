"""
Modul inti Virtual Try-On (VTO) Batik Papua berbasis DensePose.
Digunakan bersama oleh server.py (built-in HTTP) dan main.py (FastAPI).
"""

import os
import sys
import time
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
TORSO_PARTS = (1, 2)
THIGH_PARTS = (7, 8, 9, 10)
CLOTH_LUT = np.zeros(25, dtype=np.uint8)
for _part in CLOTH_PARTS:
    CLOTH_LUT[_part] = 1
_MASK_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _flatten_torso_hem(labels_112: np.ndarray, cloth_112: np.ndarray, u_112: np.ndarray, v_112: np.ndarray):
    """Ratakan tepi bawah torso agar membentuk garis hem baju horizontal (bukan bentuk V selangkangan)."""
    torso = (labels_112 == 1) | (labels_112 == 2)
    thighs = (
        (labels_112 == 7)
        | (labels_112 == 8)
        | (labels_112 == 9)
        | (labels_112 == 10)
    )
    if not (torso.any() and thighs.any()):
        return cloth_112, u_112, v_112

    torso_rows = np.where(torso.any(axis=1))[0]
    torso_top, torso_bot = int(torso_rows[0]), int(torso_rows[-1])
    torso_h = torso_bot - torso_top + 1
    if torso_h < 12:
        return cloth_112, u_112, v_112

    # Cari baris pinggul (awal paha muncul di paruh bawah torso)
    lower_start = torso_top + torso_h // 2
    thigh_rows = np.where(thighs[lower_start:].any(axis=1))[0]
    if len(thigh_rows) == 0:
        return cloth_112, u_112, v_112

    y_hip = lower_start + int(thigh_rows[0])
    if y_hip >= torso_bot or y_hip <= torso_top + 2:
        return cloth_112, u_112, v_112

    # Garis hem baju horizontal sedikit di bawah lipatan pinggul (~35% kedalaman V)
    y_hem = y_hip + max(1, int((torso_bot - y_hip) * 0.35))
    y_hem = min(y_hem, torso_bot)

    cloth_out = cloth_112.copy()
    u_out = u_112.copy()
    v_out = v_112.copy()

    # 1) Potong ujung V torso di bawah y_hem (biarkan lengan tetap utuh)
    if y_hem + 1 < 112:
        v_tip = torso[y_hem + 1 :]
        cloth_out[y_hem + 1 :][v_tip] = 0

    # 2) Isi sudut pinggul kiri/kanan (area paha dalam lebar pinggang) antara y_hip..y_hem
    ref_row = max(torso_top, y_hip - 1)
    ref_cols = np.where(torso[ref_row])[0]
    if len(ref_cols) >= 4:
        x_left, x_right = int(ref_cols[0]), int(ref_cols[-1])
        # Estimasi gradien vertikal v agar motif lanjut alami ke bawah
        prev_row = max(torso_top, ref_row - 1)
        dv = float(np.median(v_112[ref_row, ref_cols] - v_112[prev_row, ref_cols]))
        if abs(dv) > 0.05:
            dv = -0.012
        for r in range(y_hip, y_hem + 1):
            fill_mask = np.zeros(112, dtype=bool)
            fill_mask[x_left : x_right + 1] = thighs[r, x_left : x_right + 1]
            if fill_mask.any():
                cloth_out[r, fill_mask] = 1
                u_out[r, fill_mask] = u_112[ref_row, fill_mask]
                v_out[r, fill_mask] = np.clip(
                    v_112[ref_row, fill_mask] + dv * (r - ref_row), 0.0, 1.0
                )

    return cloth_out, u_out, v_out

# ── Parameter rendering ──────────────────────────────────────────────────────
BUMP_STRENGTH = 1.8
AMBIENT = 0.40
DIFFUSE = 0.65
SPECULAR = 0.18
SHININESS = 24
FABRIC_STR = 0.05
OPACITY = 0.95
SHADOW_MIX = 0.25
INFER_WIDTH = int(os.environ.get("VTO_INFER_WIDTH", 512))
RPN_PRE_NMS_TOPK_TEST = 400
RPN_POST_NMS_TOPK_TEST = 150
MAX_DETECTIONS_PER_IMAGE = 2

LIGHT_DIR = np.array([0.4, -0.6, 1.0], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

# ── Daftar batik yang tersedia ───────────────────────────────────────────────
BATIK_PATHS = {
    "cendrawasih": os.path.join(PAPUA_DIR, "cendrawasih2.jpg"),
    "cendrawasih1": os.path.join(PAPUA_DIR, "cendrawasih.jpg"),
    "tifa": os.path.join(PAPUA_DIR, "tifa honai.jpg"),
    "asmat": os.path.join(PAPUA_DIR, "batik asmat.jpg"),
    "komoro": os.path.join(PAPUA_DIR, "batik komoro.jpg"),
    "sentani": os.path.join(PAPUA_DIR, "batik sentani.jpg"),
    "raja_ampat": os.path.join(PAPUA_DIR, "batik raja ampat.jpg"),
}

# ── Global state ─────────────────────────────────────────────────────────────
predictor = None
extractor = None
batik_cache = {}
model_ready = False
model_error = None
last_timings = {
    "resize_ms": 0.0,
    "infer_ms": 0.0,
    "extract_ms": 0.0,
    "vto_ms": 0.0,
}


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
    """Hasilkan pola serat kain sintetis untuk realisme tekstur (separable 1D)."""
    sin_x = np.sin(np.linspace(0, freq * 2 * np.pi, w, dtype=np.float32))
    sin_y = np.sin(np.linspace(0, freq * 2 * np.pi, h, dtype=np.float32))
    return np.clip(1.0 + np.outer(sin_y, sin_x) * strength, 0.8, 1.2).astype(np.float32)


def apply_lighting(warped_normal: np.ndarray) -> np.ndarray:
    """Hitung pencahayaan Blinn-Phong dari normal map."""
    diffuse = np.clip((warped_normal * LIGHT_DIR).sum(axis=-1), 0, 1)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vec = LIGHT_DIR + view_dir
    half_vec /= np.linalg.norm(half_vec) + 1e-8
    spec_dot = np.clip((warped_normal * half_vec).sum(axis=-1), 0, 1)
    return np.clip(AMBIENT + DIFFUSE * diffuse + SPECULAR * (spec_dot**SHININESS), 0, 2.0).astype(np.float32)


def extract_densepose_fast(instances):
    """Ekstrak label (uint8), UV (float32), dan boxes_xywh langsung di grid 112x112 secara vectorized."""
    if not (instances.has("pred_densepose") and instances.has("pred_boxes")) or len(instances) == 0:
        return None, None

    dp = instances.pred_densepose
    with torch.inference_mode():
        coarse_fg = dp.coarse_segm.argmax(dim=1) > 0
        fine_idx = dp.fine_segm.argmax(dim=1)
        labels = fine_idx * coarse_fg.to(fine_idx.dtype)
        idx = labels.unsqueeze(1)
        fg_f32 = (labels > 0).to(dp.u.dtype)
        u = torch.gather(dp.u, 1, idx).squeeze(1).clamp(0.0, 1.0) * fg_f32
        v = torch.gather(dp.v, 1, idx).squeeze(1).clamp(0.0, 1.0) * fg_f32

        boxes = instances.pred_boxes.tensor
        boxes_xywh = torch.stack(
            [boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]],
            dim=1,
        )

        # Satu transfer bulk ke CPU alih-alih sync per-part / per-orang
        labels_np = labels.to(torch.uint8).cpu().numpy()
        u_np = u.cpu().numpy()
        v_np = v.cpu().numpy()
        boxes_np = boxes_xywh.cpu().numpy()

    return (labels_np, u_np, v_np), boxes_np


def apply_vto(
    frame: np.ndarray,
    dp_arrays,
    boxes_xywh: np.ndarray,
    lit_batik_texture: np.ndarray,
    normal_map: np.ndarray = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Tempelkan tekstur batik (pre-baked lighting) ke area pakaian berdasarkan hasil UV DensePose."""
    if dp_arrays is None or boxes_xywh is None or len(boxes_xywh) == 0:
        return frame

    labels_all, u_all, v_all = dp_arrays
    result_frame = None
    h, w = frame.shape[:2]
    bh, bw = lit_batik_texture.shape[:2]
    inv_255 = np.float32(1.0 / 255.0)

    for i in range(len(boxes_xywh)):
        cloth_112 = CLOTH_LUT[labels_all[i]]
        if not cloth_112.any():
            continue

        cloth_112, u_112, v_112 = _flatten_torso_hem(
            labels_all[i], cloth_112, u_all[i], v_all[i]
        )

        box = boxes_xywh[i]
        bx = int(box[0] * scale)
        by = int(box[1] * scale)
        bw_box = int(box[2] * scale)
        bh_box = int(box[3] * scale)
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w, bx + bw_box), min(h, by + bh_box)
        aw, ah = x2 - x1, y2 - y1
        if aw <= 0 or ah <= 0:
            continue

        # Tutup celah tipis antar-part (dada-bahu) pada grid 112x112
        cloth_closed = cv2.morphologyEx(cloth_112, cv2.MORPH_CLOSE, _MASK_CLOSE_KERNEL)
        cloth_f32 = cloth_closed.astype(np.float32)

        # Normalized bilinear resize agar UV tepi tidak ketarik ke (0, 0)
        fg_112 = cloth_112.astype(np.float32)
        w_uv = cv2.resize(fg_112, (aw, ah), interpolation=cv2.INTER_LINEAR)
        inv_w = 1.0 / np.maximum(w_uv, 1e-4)
        u_map = np.clip(
            cv2.resize(u_112 * fg_112, (aw, ah), interpolation=cv2.INTER_LINEAR) * inv_w,
            0.0,
            1.0,
        )
        v_map = np.clip(
            cv2.resize(v_112 * fg_112, (aw, ah), interpolation=cv2.INTER_LINEAR) * inv_w,
            0.0,
            1.0,
        )

        # Resize mask dengan INTER_LINEAR (anti-jagged) lalu feathering halus
        cloth_mask = cv2.resize(cloth_f32, (aw, ah), interpolation=cv2.INTER_LINEAR)

        map_x = (u_map * (bw - 1)).astype(np.float32)
        map_y = ((1.0 - v_map) * (bh - 1)).astype(np.float32)
        warped_batik = cv2.remap(
            lit_batik_texture,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )

        if result_frame is None:
            result_frame = frame.copy()

        roi_f32 = result_frame[y1:y2, x1:x2].astype(np.float32) * inv_255
        shade_mul = generate_fabric_grain(ah, aw, strength=FABRIC_STR)

        if SHADOW_MIX > 0:
            shadow = cv2.GaussianBlur(cv2.cvtColor(roi_f32, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            shade_mul = shade_mul * (shadow * SHADOW_MIX + (1.0 - SHADOW_MIX))

        blended = np.clip(warped_batik * shade_mul[..., None], 0.0, 1.0)
        soft_mask = np.clip(
            cv2.GaussianBlur(cloth_mask, (5, 5), 0) * OPACITY,
            0.0,
            1.0,
        )[..., None]

        result_frame[y1:y2, x1:x2] = np.clip(
            (blended * soft_mask + roi_f32 * (1.0 - soft_mask)) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)

    return frame if result_frame is None else result_frame


def load_batik_texture(name: str):
    """Muat tekstur batik dengan lighting Blinn-Phong yang sudah di-prebake di memori."""
    if name in batik_cache:
        return batik_cache[name]
    path = BATIK_PATHS.get(name, BATIK_PATHS["cendrawasih"])
    if not os.path.exists(path):
        path = BATIK_PATHS["cendrawasih"]
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Tidak bisa membaca gambar batik: {path}")
    texture = img.astype(np.float32) * (1.0 / 255.0)
    nmap = compute_normal_map(texture, BUMP_STRENGTH)
    lighting = apply_lighting(nmap)
    lit_texture = np.clip(texture * lighting[..., None], 0.0, 1.0).astype(np.float32)
    batik_cache[name] = (lit_texture, nmap)
    return lit_texture, nmap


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
        # Nonaktifkan ResizeShortestEdge bawaan Detectron2 (default 800x1333)
        # agar frame yang sudah di-resize ke INFER_WIDTH tidak di-upscale balik.
        cfg.INPUT.MIN_SIZE_TEST = 0
        cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = RPN_PRE_NMS_TOPK_TEST
        cfg.MODEL.RPN.POST_NMS_TOPK_TEST = RPN_POST_NMS_TOPK_TEST
        cfg.TEST.DETECTIONS_PER_IMAGE = MAX_DETECTIONS_PER_IMAGE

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
    global last_timings
    t0 = time.perf_counter()
    lit_batik_texture, normal_map = load_batik_texture(batik_name)
    orig_h, orig_w = frame.shape[:2]
    if orig_w > INFER_WIDTH:
        scale_factor = INFER_WIDTH / orig_w
        infer_h = max(1, int(orig_h * scale_factor))
        small_frame = cv2.resize(frame, (INFER_WIDTH, infer_h), interpolation=cv2.INTER_AREA)
    else:
        scale_factor = 1.0
        small_frame = frame
    t1 = time.perf_counter()

    detected = False
    with torch.inference_mode():
        outputs = predictor(small_frame)
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    t2 = time.perf_counter()

    dp_arrays, boxes_xywh = (None, None)
    if "instances" in outputs:
        dp_arrays, boxes_xywh = extract_densepose_fast(outputs["instances"])
    t3 = time.perf_counter()

    result_frame = frame
    if dp_arrays is not None and boxes_xywh is not None and len(boxes_xywh) > 0:
        detected = True
        result_frame = apply_vto(
            frame,
            dp_arrays,
            boxes_xywh,
            lit_batik_texture,
            normal_map,
            scale=1.0 / scale_factor,
        )
    t4 = time.perf_counter()

    last_timings = {
        "resize_ms": round((t1 - t0) * 1000, 1),
        "infer_ms": round((t2 - t1) * 1000, 1),
        "extract_ms": round((t3 - t2) * 1000, 1),
        "vto_ms": round((t4 - t3) * 1000, 1),
    }
    return result_frame, detected
