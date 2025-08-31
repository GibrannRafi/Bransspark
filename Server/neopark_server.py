from flask import Flask, request, jsonify, Response
from ultralytics import YOLO
from PIL import Image, ImageDraw
import cv2
import io
import threading
import time
import logging
from PIL import ImageFont
from datetime import datetime
import numpy as np
from flask_cors import CORS

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

MODEL_FILE_PATH = "fine-best.pt"
_model_instance = None

IP_CAMERA_URLS = {
    "a1": "http://192.168.18.4:4747/video",
    "a2": "http://192.168.18.139:4747/video",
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
CORS(app)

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
                    logger.info(f"[{area_id}] Detected CAR with confidence: {conf:.4f}")
                    font = ImageFont.truetype("arial.ttf", 32)
                    if conf > 0.8:
                        count += 1
                        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                        draw.text((x1, y1 - 30), f"Car: {conf:.2f}", fill="red", font=font)
                        detections.append({
                            "class": class_name,
                            "confidence": conf,
                            "bbox": [x1, y1, x2, y2]
                        })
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
            if not processed and isinstance(frame, np.ndarray):
                ret, buffer = cv2.imencode('.jpg', frame)
                frame = buffer.tobytes() if ret else None

            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.06)

def get_combined_detections():
    combined_data = {
        "total_cars": 0,
        "area_a1": None,
        "area_a2": None
    }

    for area_id in IP_CAMERA_URLS:
        info = areas_data[area_id]
        detections = info["latest_detection"].get("detections", [])
        car_count = len([d for d in detections if d["confidence"] > 0.8])
        combined_data[f"area_{area_id.lower()}"] = {
            "area": area_id,
            "car_count": car_count,
            "connection_status": info["connection_status"],
            "last_update": info["last_frame_time"].isoformat() if info["last_frame_time"] else None
        }
        combined_data["total_cars"] += car_count

    return jsonify(combined_data)

def get_status_for_area(area_id):
    area = areas_data.get(area_id, {})
    detections_data = area.get("detections", [])

    formatted_detections = [
        {
            "class": det["class"],
            "confidence": float(det["confidence"]),
            "bbox": det["bbox"]
        }
        for det in detections_data
    ]

    return jsonify({
        "connection_status": area.get("connection_status", False),
        "has_frame": area.get("latest_frame") is not None,
        "last_frame_time": area["last_frame_time"].isoformat() if area.get("last_frame_time") else None,
        "car_count": len(detections_data),
        "cars": formatted_detections
    })

def generate_routes(area_id):
    area_path = area_id.lower()
    logger.info(f"Registering routes for {area_id}")

    app.add_url_rule(
        f"/{area_path}/get_detections",
        endpoint=f"{area_id}_get_detections",
        view_func=lambda aid=area_id: get_status_for_area(aid)
    )
    app.add_url_rule(
        f"/{area_path}/video_feed",
        endpoint=f"{area_id}_video_feed",
        view_func=lambda aid=area_id: Response(generate_frames(aid, processed=True), mimetype='multipart/x-mixed-replace; boundary=frame')
    )
    app.add_url_rule(
        f"/{area_path}/raw_feed",
        endpoint=f"{area_id}_raw_feed",
        view_func=lambda aid=area_id: Response(generate_frames(aid, processed=False), mimetype='multipart/x-mixed-replace; boundary=frame')
    )

@app.route("/combined/get_detections")
def combined_detection():
    return get_combined_detections()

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
    for area_id in IP_CAMERA_URLS:
        generate_routes(area_id)
        threading.Thread(target=read_camera_frames, args=(area_id,), daemon=True).start()
        threading.Thread(target=yolo_processing_thread_func, args=(area_id,), daemon=True).start()
        logger.info(f"Started threads for {area_id}")

    try:

        app.run(host="0.0.0.0", port=5000, threaded=True)
    except KeyboardInterrupt:
        stop_camera_thread.set()
        logger.info("Shutting down...")