# main.py - Versi fix dengan route endpoint unik untuk setiap kamera

from flask import Flask, request, jsonify, Response
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import cv2
import io
import threading
import time
import logging
from datetime import datetime
import numpy as np
from flask_cors import CORS # Tambahkan baris ini

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

MODEL_FILE_PATH = "fine-best.pt"
_model_instance = None

# Kamera config
IP_CAMERA_URLS = {
    "A1": "http://192.168.18.139:4747/video",
    "A2": "http://192.168.18.4:4747/video",
}

areas_data = {
    area_id: {
        "latest_detection": {},
        "latest_frame": None,
        "processed_frame": None,
        "last_frame_time": None,
        "connection_status": False,
        "frame_lock": threading.Lock(),
    } for area_id in IP_CAMERA_URLS
}

app = Flask(__name__)
CORS(app) # Tambahkan baris ini untuk mengizinkan CORS pada semua rute
# Atau, jika Anda ingin lebih spesifik:
# CORS(app, resources={r"/*": {"origins": "*"}}) # Ini akan mengizinkan semua origin ke semua rute

stop_camera_thread = threading.Event()

def get_yolo_model():
    global _model_instance
    if _model_instance is None:
        try:
            logger.info(f"Loading YOLO model from: {MODEL_FILE_PATH}")
            _model_instance = YOLO(MODEL_FILE_PATH)
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise RuntimeError(e)
    return _model_instance

def read_camera_frames(area_id):
    url = IP_CAMERA_URLS[area_id]
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        logger.error(f"[{area_id}] Failed to open stream {url}")
        return

    logger.info(f"[{area_id}] Stream started")
    while not stop_camera_thread.is_set():
        ret, frame = cap.read()
        if not ret:
            logger.warning(f"[{area_id}] Failed to read frame")
            areas_data[area_id]["connection_status"] = False
            time.sleep(1)
            continue

        with areas_data[area_id]["frame_lock"]:
            areas_data[area_id]["latest_frame"] = frame.copy()
            areas_data[area_id]["last_frame_time"] = datetime.now()
            areas_data[area_id]["connection_status"] = True
        time.sleep(0.03)

    cap.release()
    logger.info(f"[{area_id}] Camera released")

def process_image_for_area(area_id, frame):
    if area_id not in areas_data:
        return

    model = get_yolo_model()
    try:
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = model(img)
        detections = []
        count = 0

        img_draw = img.copy()
        draw = ImageDraw.Draw(img_draw)

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                if class_name == "car":
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    if conf > 0.8:
                        count += 1
                        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                        draw.text((x1, y1 - 20), f"Car: {conf:.2f}", fill="red")
                        detections.append({"class": class_name, "confidence": conf, "bbox": [x1, y1, x2, y2]})

        buffer = io.BytesIO()
        img_draw.save(buffer, format="JPEG")

        with areas_data[area_id]["frame_lock"]:
            areas_data[area_id]["processed_frame"] = buffer.getvalue()

        areas_data[area_id]["latest_detection"] = {"detections": detections}
        logger.info(f"[{area_id}] Cars detected: {count}")

    except Exception as e:
        logger.error(f"[{area_id}] YOLO error: {e}")

def yolo_processing_thread_func(area_id):
    while not stop_camera_thread.is_set():
        with areas_data[area_id]["frame_lock"]:
            frame = areas_data[area_id]["latest_frame"]
        if frame is not None:
            process_image_for_area(area_id, frame.copy())
        time.sleep(0.05)

def generate_frames(area_id, processed=True):
    while True:
        with areas_data[area_id]["frame_lock"]:
            frame = areas_data[area_id]["processed_frame"] if processed else areas_data[area_id]["latest_frame"]

        if frame is not None:
            if not processed:
                ret, buffer = cv2.imencode('.jpg', frame)
                frame = buffer.tobytes() if ret else None

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + (frame or b'') + b'\r\n')
        time.sleep(0.06)

def get_detections_for_area(area_id):
    area = areas_data[area_id]
    detections = area["latest_detection"].get("detections", [])
    high_conf = [d for d in detections if d["confidence"] > 0.8]
    return jsonify({
        "area": area_id,
        "count": len(high_conf),
        "detections": high_conf,
        "status": area["connection_status"],
        "last_update": area["last_frame_time"].isoformat() if area["last_frame_time"] else None
    })

def get_status_for_area(area_id):
    area = areas_data[area_id]
    return jsonify({
        "connection_status": area["connection_status"],
        "has_frame": area["latest_frame"] is not None,
        "last_frame_time": area["last_frame_time"].isoformat() if area["last_frame_time"] else None
    })


def generate_routes(area_id):
    app.add_url_rule(
        f"/{area_id}/get_detections",
        endpoint=f"{area_id}_get_detections",
        view_func=lambda aid=area_id: get_detections_for_area(aid)
    )
    app.add_url_rule(
        f"/{area_id}/status",
        endpoint=f"{area_id}_status",
        view_func=lambda aid=area_id: get_status_for_area(aid)
    )
    app.add_url_rule(
        f"/{area_id}/video_feed",
        endpoint=f"{area_id}_video_feed",
        view_func=lambda aid=area_id: Response(generate_frames(aid, processed=True), mimetype='multipart/x-mixed-replace; boundary=frame')
    )
    app.add_url_rule(
        f"/{area_id}/raw_feed",
        endpoint=f"{area_id}_raw_feed",
        view_func=lambda aid=area_id: Response(generate_frames(aid, processed=False), mimetype='multipart/x-mixed-replace; boundary=frame')
    )

# Daftarkan semua route berdasarkan area
for area in IP_CAMERA_URLS:
    generate_routes(area)

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "areas": {
            aid: {"status": d["connection_status"]} for aid, d in areas_data.items()
        }
    })


if __name__ == "__main__":
    stop_camera_thread.clear()
    for area_id in IP_CAMERA_URLS:
        threading.Thread(target=read_camera_frames, args=(area_id,), daemon=True).start()
        threading.Thread(target=yolo_processing_thread_func, args=(area_id,), daemon=True).start()
        logger.info(f"Started threads for {area_id}")

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True)
    except KeyboardInterrupt:
        stop_camera_thread.set()
        logger.info("Shutting down...")