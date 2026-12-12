"""Local Flask web app for 4-class Uzbekistan road sign YOLOv8 detection."""

from __future__ import annotations

import base64
from datetime import datetime
import json
import os
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "runs" / "detect" / "road_signs_4class" / "weights" / "best.pt"
UPLOADS_DIR = BASE_DIR / "uploads_history"

KNOWN_CLASSES = {
    0: {"key": "toxtash_taqiqlanadi", "uz": "To‘xtash taqiqlanadi (3.27)", "color": (60, 60, 245)},
    1: {"key": "toxtab_turish_taqiqlanadi", "uz": "To‘xtab turish taqiqlanadi (3.28)", "color": (45, 195, 85)},
    2: {"key": "crosswalk", "uz": "Piyodalar o‘tish joyi (Crosswalk)", "color": (245, 155, 45)},
    3: {"key": "priority", "uz": "Asosiy yo‘l (Priority)", "color": (25, 200, 245)},
}
UNKNOWN_CLASS_ID = 4
KNOWN_CONF_THRESHOLD = 0.20
UNKNOWN_CONF_THRESHOLD = 0.16

app = Flask(__name__)
_model: YOLO | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


def decode_image_from_request() -> np.ndarray | None:
    if "file" in request.files and request.files["file"].filename:
        data = np.frombuffer(request.files["file"].read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    image_url = (request.form.get("image_url") or "").strip()
    if image_url:
        resp = requests.get(
            image_url,
            headers={"User-Agent": "RoadSignDetector/1.0"},
            timeout=15,
        )
        resp.raise_for_status()
        data = np.frombuffer(resp.content, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    return None


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_ready=MODEL_PATH.exists())


def verify_sign_with_opencv(crop_bgr: np.ndarray, cls_id: int) -> tuple[bool, int, str]:
    """Verify YOLO prediction using lighting-tolerant OpenCV HSV color & 3.27/3.28 geometry.

    No minimum width/height/area restriction is applied so small corner/edge crops are accepted.
    """
    if crop_bgr.size == 0:
        return False, cls_id, "Bo‘sh hudud"

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = float(h.size)

    red_mask = ((h <= 14) | (h >= 162)) & (s >= 45) & (v >= 35)
    blue_mask = (h >= 88) & (h <= 142) & (s >= 45) & (v >= 35)
    yellow_mask = (h >= 14) & (h <= 38) & (s >= 55) & (v >= 55)
    white_mask = (s <= 75) & (v >= 130)

    red_ratio = float(np.count_nonzero(red_mask)) / total
    blue_ratio = float(np.count_nonzero(blue_mask)) / total
    yellow_ratio = float(np.count_nonzero(yellow_mask)) / total
    white_ratio = float(np.count_nonzero(white_mask)) / total

    if cls_id in (0, 1):
        if red_ratio < 0.05 or blue_ratio < 0.03:
            return False, cls_id, f"Qizil/ko‘k rang mos emas (r={red_ratio:.2f}, b={blue_ratio:.2f})"

        ch, cw = crop_bgr.shape[:2]
        inner = red_mask[int(ch * 0.22):max(int(ch * 0.22) + 1, int(ch * 0.78)),
                         int(cw * 0.22):max(int(cw * 0.22) + 1, int(cw * 0.78))]
        if inner.size > 0:
            inner_64 = cv2.resize(inner.astype(np.uint8) * 255, (64, 64), interpolation=cv2.INTER_NEAREST) > 127
            yy, xx = np.ogrid[:64, :64]
            d1 = float(np.mean(inner_64[np.abs(xx - yy) <= 6]))
            d2 = float(np.mean(inner_64[np.abs((xx + yy) - 63) <= 6]))
            min_d, max_d = min(d1, d2), max(d1, d2)
            if min_d >= 0.24 and min_d >= 0.42 * max_d:
                return True, 0, "OpenCV: Qizil+Ko‘k (X) tasdiqlandi"
            if max_d >= 0.24 and min_d < 0.20:
                return True, 1, "OpenCV: Qizil+Ko‘k (/) tasdiqlandi"

        return True, cls_id, "OpenCV: Qizil+Ko‘k tasdiqlandi"

    if cls_id == 2:  # crosswalk (blue square, yellow-bordered blue square, or 1.22 red triangle)
        if yellow_ratio >= 0.05 and blue_ratio >= 0.06 and white_ratio >= 0.04:
            return True, 2, "OpenCV: Sariq hoshiyali ko‘k piyodalar belgisi tasdiqlandi"
        if blue_ratio >= 0.06:
            return True, 2, "OpenCV: Ko‘k piyodalar belgisi tasdiqlandi"
        if red_ratio >= 0.06 and white_ratio >= 0.10:
            return True, 2, "OpenCV: Qizil uchburchak (piyoda) tasdiqlandi"
        return False, cls_id, f"Piyodalar belgisi rangi mos emas (b={blue_ratio:.2f}, y={yellow_ratio:.2f}, w={white_ratio:.2f})"

    if cls_id == 3:  # priority
        if blue_ratio >= 0.08 and white_ratio >= 0.05:
            return True, 2, "OpenCV: Sariq hoshiyali ko‘k piyodalar belgisi tasdiqlandi"
        if yellow_ratio < 0.06 or blue_ratio >= 0.08:
            return False, cls_id, f"Sariq romb mos emas (y={yellow_ratio:.2f}, b={blue_ratio:.2f})"
        return True, 3, "OpenCV: Sariq romb tasdiqlandi"

    return False, cls_id, "Noma'lum"


def _iou(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def run_yolo_with_padding_fallback(model: YOLO, img: np.ndarray) -> tuple[list[dict], int, np.ndarray]:
    """Inspect all detected sign regions one by one; keep matching 4-class signs and count others."""
    h_orig, w_orig = img.shape[:2]

    def parse_boxes(results, stage: str, scale_x: float = 1.0, scale_y: float = 1.0, off_x: int = 0, off_y: int = 0):
        known: list[dict] = []
        others: list[list[int]] = []
        boxes = list(results.boxes)
        print(f"[DEBUG][{stage}] Topilgan obyektlar soni: {len(boxes)}", flush=True)
        for idx, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            x1 = max(0, min(w_orig, int((bx1 - off_x) / scale_x)))
            y1 = max(0, min(h_orig, int((by1 - off_y) / scale_y)))
            x2 = max(0, min(w_orig, int((bx2 - off_x) / scale_x)))
            y2 = max(0, min(h_orig, int((by2 - off_y) / scale_y)))
            raw_name = model.names.get(cls_id, str(cls_id))

            if cls_id in KNOWN_CLASSES and conf >= KNOWN_CONF_THRESHOLD:
                crop = img[y1:y2, x1:x2]
                is_valid, refined_cls, cv_note = verify_sign_with_opencv(crop, cls_id)
                print(
                    f"[DEBUG][{stage}] #{idx} cls={raw_name} conf={conf:.2f} -> "
                    f"OpenCV={'PASS' if is_valid else 'FAIL'} ({cv_note})",
                    flush=True,
                )
                if is_valid:
                    info = KNOWN_CLASSES[refined_cls]
                    known.append({
                        "class_id": refined_cls,
                        "class_key": info["key"],
                        "class_uz": info["uz"],
                        "confidence": round(conf * 100.0, 1),
                        "cv_note": cv_note,
                        "box": [x1, y1, x2, y2],
                    })
                else:
                    others.append([x1, y1, x2, y2])
            elif (cls_id == UNKNOWN_CLASS_ID and conf >= UNKNOWN_CONF_THRESHOLD) or (
                cls_id in KNOWN_CLASSES and conf >= UNKNOWN_CONF_THRESHOLD
            ):
                print(f"[DEBUG][{stage}] #{idx} cls={raw_name} conf={conf:.2f} -> Boshqa/past ishonch", flush=True)
                others.append([x1, y1, x2, y2])
            else:
                print(f"[DEBUG][{stage}] #{idx} cls={raw_name} conf={conf:.2f} -> E'tiborsiz qoldirildi", flush=True)
        return known, others

    def merge_results(stage_known: list[dict], stage_others: list[list[int]]) -> None:
        for kd in stage_known:
            if not any(_iou(kd["box"], ex["box"]) > 0.45 for ex in known_dets):
                known_dets.append(kd)
        for ob in stage_others:
            if not any(_iou(ob, ex["box"]) > 0.45 for ex in known_dets) and not any(
                _iou(ob, eo) > 0.45 for eo in other_boxes
            ):
                other_boxes.append(ob)

    # 1. Inspect every candidate region in the full original image
    res_raw = model.predict(img, conf=0.16, iou=0.45, agnostic_nms=True, verbose=False)[0]
    known_dets, other_boxes = parse_boxes(res_raw, "raw")

    # 2. Corner & edge tile scan (60%x60% overlapping quadrants) to catch small/edge/cut-off signs
    if len(known_dets) == 0:
        tw, th = max(1, int(w_orig * 0.60)), max(1, int(h_orig * 0.60))
        tiles = [
            ("tile-top-left", 0, 0),
            ("tile-top-right", max(0, w_orig - tw), 0),
            ("tile-bottom-left", 0, max(0, h_orig - th)),
            ("tile-bottom-right", max(0, w_orig - tw), max(0, h_orig - th)),
        ]
        for tile_name, tx, ty in tiles:
            tile_img = img[ty:ty + th, tx:tx + tw]
            res_tile = model.predict(tile_img, conf=0.16, iou=0.45, agnostic_nms=True, verbose=False)[0]
            t_known, t_others = parse_boxes(res_tile, tile_name, off_x=-tx, off_y=-ty)
            merge_results(t_known, t_others)

    # 3. Padded scale fallback (120px, 180px) for close-up / full-frame sign icons
    if len(known_dets) == 0:
        canvas_size = 640
        for target_dim in (120, 180):
            scale = target_dim / max(h_orig, w_orig)
            nw, nh = max(1, int(w_orig * scale)), max(1, int(h_orig * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.full((canvas_size, canvas_size, 3), 128, dtype=np.uint8)
            ox = (canvas_size - nw) // 2
            oy = (canvas_size - nh) // 2
            canvas[oy:oy + nh, ox:ox + nw] = resized

            res_pad = model.predict(canvas, conf=0.16, iou=0.45, agnostic_nms=True, verbose=False)[0]
            pad_known, pad_others = parse_boxes(
                res_pad, f"pad-{target_dim}", scale_x=scale, scale_y=scale, off_x=ox, off_y=oy
            )
            merge_results(pad_known, pad_others)
            if len(known_dets) > 0:
                break

    # Draw only the matched target signs clearly on the output image
    annotated = img.copy()
    for det in known_dets:
        x1, y1, x2, y2 = det["box"]
        color = KNOWN_CLASSES[det["class_id"]]["color"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated, f"{det['class_key']} {det['confidence']}%", (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
        )

    known_dets.sort(key=lambda d: d["confidence"], reverse=True)
    return known_dets, len(other_boxes), annotated


@app.route("/predict", methods=["POST"])
def predict():
    try:
        img = decode_image_from_request()
    except Exception as exc:
        return jsonify({"error": f"Rasmni yuklab bo‘lmadi: {exc}"}), 400

    if img is None:
        return jsonify({"error": "Rasm fayli yoki URL yuborilmadi."}), 400

    model = get_model()
    known_detections, unknown_count, annotated = run_yolo_with_padding_fallback(model, img)

    # Determine status message strictly per multi-sign post-processing rules
    if len(known_detections) == 0:
        status = "reupload"
        headline = "Xatolik: rasmda maqsadli 4 ta belgidan birortasi topilmadi"
        subtext = (
            "Boshqa rasm yuklang (To‘xtash taqiqlanadi, To‘xtab turish taqiqlanadi, "
            "Crosswalk, Priority belgilaridan birortasi aniqlanmadi)."
        )
        has_unknown_note = False
    elif unknown_count > 0:
        status = "partial"
        headline = "Belgi aniqlandi"
        subtext = "Tanilgan belgilar ro‘yxati:"
        has_unknown_note = True
    else:
        status = "matched"
        headline = "Belgi aniqlandi"
        subtext = "Tanilgan belgilar ro‘yxati:"
        has_unknown_note = False

    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    # Save request history for monitoring (/history)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    orig_name = f"req_{ts}_orig.jpg"
    res_name = f"req_{ts}_res.jpg"
    cv2.imwrite(str(UPLOADS_DIR / orig_name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(UPLOADS_DIR / res_name), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    meta = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "orig_image": orig_name,
        "res_image": res_name,
        "status": status,
        "headline": headline,
        "detections": known_detections,
        "unknown_count": unknown_count,
    }
    (UPLOADS_DIR / f"req_{ts}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return jsonify({
        "status": status,
        "headline": headline,
        "subtext": subtext,
        "has_unknown_note": has_unknown_note,
        "unknown_note": "Noma'lum belgi bor" if has_unknown_note else "",
        "detections": known_detections,
        "unknown_count": unknown_count,
        "annotated_image": f"data:image/jpeg;base64,{img_b64}",
    })


@app.route("/uploads_history/<path:filename>")
def serve_history_image(filename: str):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/history", methods=["GET"])
def history():
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for jp in sorted(UPLOADS_DIR.glob("req_*.json"), reverse=True)[:30]:
        try:
            items.append(json.loads(jp.read_text(encoding="utf-8")))
        except Exception:
            continue

    cards_html = ""
    for it in items:
        dets_str = ", ".join(f"{d['class_key']} ({d['confidence']}%)" for d in it.get("detections", [])) or "Topilmadi"
        cards_html += f"""
        <div style="background:#141c30;border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:14px;margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:8px;color:#93c5fd;font-weight:600;">
            <span>{it.get('timestamp')}</span>
            <span>{it.get('headline')}</span>
          </div>
          <div style="margin-bottom:10px;color:#e2e8f0;font-size:0.92rem;">
            <b>Aniqlangan:</b> {dets_str} | <b>Noma'lum:</b> {it.get('unknown_count', 0)}
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap;">
            <img src="/uploads_history/{it.get('orig_image')}" style="max-height:220px;border-radius:10px;" />
            <img src="/uploads_history/{it.get('res_image')}" style="max-height:220px;border-radius:10px;" />
          </div>
        </div>"""

    if not cards_html:
        cards_html = "<p style='color:#94a3b8;'>Hozircha yuklangan rasmlar yo‘q.</p>"

    return (
        "<!DOCTYPE html><html lang='uz'><head><meta charset='UTF-8'>"
        "<meta http-equiv='refresh' content='10'>"
        "<title>Kuzatuv — Yuklangan rasmlar</title></head>"
        "<body style='font-family:Segoe UI,sans-serif;background:#0b1020;color:#eef2ff;padding:24px;'>"
        "<div style='max-width:960px;margin:0 auto;'>"
        "<h2>Kelib tushgan so‘rovlar va rasmlar (har 10 soniyada yangilanadi)</h2>"
        "<p style='color:#94a3b8;margin-bottom:18px;'>Papka: <code>C:\\anti\\uploads_history</code></p>"
        f"{cards_html}</div></body></html>"
    )


if __name__ == "__main__":
    if MODEL_PATH.exists():
        get_model()
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    app.run(host=host, port=port, debug=False)
