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

# from prometheus_flask_exporter import PrometheusMetrics
# from prometheus_client import Counter, Gauge, Histogram

logging.basicConfig(level=logging.DEBUG) # UBAH DARI INFO KE DEBUG
logger = logging.getLogger(__name__)

MODEL_FILE_PATH = "fine-best.pt"
_model_instance = None

# --- GLOBAL VARIABLES FOR CAMERA ---
# HANYA SATU OBJEK VideoCapture untuk Area A1
camera_capture = None
# Thread untuk membaca frame kamera secara kontinu
camera_read_thread = None
stop_camera_thread = threading.Event() # Event untuk memberi sinyal stop ke thread

# --- URL KAMERA IP DARI HP KAMU ---
# GANTI DENGAN IP DAN PORT DARI APLIKASI DI HP KAMU
# Pastikan ada tambahan "/video" atau "/mjpegfeed" jika diperlukan oleh aplikasi HP
IP_CAMERA_URL = "http://192.168.18.139:4747/video" # Ini adalah URL yang harus kamu sesuaikan!
# Jika EpocCam atau aplikasi lain memberikan URL berbeda (misal tanpa /video), sesuaikan.
# --- END GLOBAL VARIABLES ---


def get_yolo_model():
    global _model_instance
    if _model_instance is None:
        try:
            logger.info(f"Attempting to load YOLO model from: {MODEL_FILE_PATH}")
            _model_instance = YOLO(MODEL_FILE_PATH)
            logger.info("YOLO model loaded successfully for application runtime.")
        except Exception as e:
            logger.error(
                f"FATAL: Failed to load YOLO model from {MODEL_FILE_PATH}: {e}"
            )
            raise RuntimeError(f"Could not load YOLO model: {e}")
    return _model_instance


areas_data = {
    "A1": {
        "latest_detection": {},
        "latest_frame": None,
        "processed_frame": None,
        "last_frame_time": None,
        "connection_status": False,
        "frame_lock": threading.Lock(),
    },
}

app = Flask(__name__)

# # Bagian Prometheus Metrics (dikomentari jika tidak diperlukan untuk 1 area)
# metrics = PrometheusMetrics(app, group_by="endpoint")
# occupied_slots_a1 = Gauge(
#     "neopark_occupied_slots_area_a1", "Number of occupied parking slots in Area A1"
# )
# yolo_confidence_scores = Histogram(
#     "neopark_yolo_detection_confidence_score_histogram",
#     "Histogram of YOLO detection confidence scores for detected cars",
#     ["area"],
#     buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
# )
# yolo_car_detections_total = Counter(
#     "neopark_yolo_car_detections_total",
#     "Total number of car detections by YOLO model",
#     ["area"],
# )


# --- Fungsi untuk membaca frame kamera secara kontinu ---
def read_camera_frames():
    global camera_capture

    # Inisialisasi kamera dengan URL IP dari HP
    if camera_capture is None or not camera_capture.isOpened():
        # Gunakan cv2.CAP_FFMPEG untuk koneksi ke IP stream agar lebih robust
        camera_capture = cv2.VideoCapture(IP_CAMERA_URL, cv2.CAP_FFMPEG)
        
        # Optional: Set resolution for camera (this might not work reliably for IP cameras
        # as resolution is often set in the phone app itself)
        # camera_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        # camera_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not camera_capture.isOpened():
            logger.error(f"Failed to open IP Camera stream from {IP_CAMERA_URL}. Please check:")
            logger.error("- Is your phone app running and streaming?")
            logger.error("- Is your phone on the same Wi-Fi network as your PC?")
            logger.error("- Is the IP address and port correct?")
            logger.error("- Is your firewall blocking the connection?")
            stop_camera_thread.set()
            return

    logger.info(f"IP Camera stream from {IP_CAMERA_URL} started.")

    while not stop_camera_thread.is_set():
        ret, frame = camera_capture.read()
        if not ret:
            logger.warning("Failed to grab frame from IP Camera. Retrying...")
            areas_data["A1"]["connection_status"] = False
            time.sleep(1) # Beri jeda lebih lama saat gagal
            # Coba inisialisasi ulang kamera jika sering gagal
            # if not camera_capture.isOpened():
            #     camera_capture = cv2.VideoCapture(IP_CAMERA_URL, cv2.CAP_FFMPEG)
            continue # Try again
        
        # logger.debug(f"READ_CAM: Grabbed frame (shape: {frame.shape}, dtype: {frame.dtype}) from IP Camera.")
        
        with areas_data["A1"]["frame_lock"]:
            areas_data["A1"]["latest_frame"] = frame.copy()
            areas_data["A1"]["last_frame_time"] = datetime.now()
            areas_data["A1"]["connection_status"] = True
        
        # logger.debug(f"READ_CAM: latest_frame for A1 updated.")
        time.sleep(0.03) # Jeda untuk mengontrol frame rate (sekitar 30 FPS)
    
    # Release camera when thread stops
    if camera_capture and camera_capture.isOpened():
        camera_capture.release()
        logger.info("IP Camera released.")
    logger.info("Camera capture thread stopped.")


# --- Fungsi ini akan dipanggil secara internal, bukan dari HTTP POST ---
def process_image_for_area(area_id, frame_from_camera):
    if area_id != "A1":
        return

    area_data = areas_data["A1"]
    model_to_use = get_yolo_model()

    try:
        img = Image.fromarray(cv2.cvtColor(frame_from_camera, cv2.COLOR_BGR2RGB))
        
        results = model_to_use(img)
        car_detections_list = []
        num_cars_in_frame = 0

        img_with_boxes = img.copy()
        draw = ImageDraw.Draw(img_with_boxes)

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = model_to_use.names[class_id]
                    if class_name == "car":
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0])

                        if conf > 0.8:
                            num_cars_in_frame += 1
                            # if 'yolo_confidence_scores' in globals():
                            #     yolo_confidence_scores.labels(area=area_id).observe(conf)
                            # if 'yolo_car_detections_total' in globals():
                            #     yolo_car_detections_total.labels(area=area_id).inc()

                            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                            label_text_area = f"Area {area_id}"
                            label_text_car = f"Car: {conf:.2f}"
                            try:
                                font = ImageFont.truetype("arial.ttf", 36)
                                draw.text(
                                    (x1, y1 - 55),
                                    label_text_area,
                                    fill="blue",
                                    font=font,
                                )
                                draw.text(
                                    (x1, y1 - 35), label_text_car, fill="red", font=font
                                )
                            except IOError:
                                draw.text((x1, y1 - 30), label_text_area, fill="blue")
                                draw.text((x1, y1 - 10), label_text_car, fill="red")

                            car_detections_list.append(
                                {
                                    "class": class_name,
                                    "confidence": conf,
                                    "bounding_box": [x1, y1, x2, y2],
                                    "area": area_id,
                                }
                            )
        
        # # Update Prometheus metrics (dikomentari jika tidak diperlukan)
        # if 'occupied_slots_a1' in globals():
        #     occupied_slots_a1.set(num_cars_in_frame)

        img_byte_arr = io.BytesIO()
        img_with_boxes.save(img_byte_arr, format="JPEG", quality=85)

        with area_data["frame_lock"]:
            area_data["processed_frame"] = img_byte_arr.getvalue()

        area_data["latest_detection"] = {"detections": car_detections_list}

        logger.info(
            f"Area {area_id}: Found {num_cars_in_frame} cars."
        )

    except Exception as e:
        logger.error(f"Error processing image for Area {area_id}: {str(e)}")


# --- Thread untuk memproses frame dengan YOLO ---
def yolo_processing_thread_func(area_id):
    if area_id != "A1":
        return

    while not stop_camera_thread.is_set():
        frame_to_process = None
        with areas_data[area_id]["frame_lock"]:
            if areas_data[area_id]["latest_frame"] is not None:
                frame_to_process = areas_data[area_id]["latest_frame"].copy()

        if frame_to_process is not None:
            process_image_for_area(area_id, frame_to_process)
        
        time.sleep(0.05)


# --- Rute Flask (Hanya untuk A1) ---
@app.route("/a1/get_detections", methods=["GET"])
def get_detections_a1():
    return get_detections_for_area("A1")


@app.route("/a1/status", methods=["GET"])
def get_status_a1():
    return get_status_for_area("A1")


@app.route("/a1/video_feed")
# @metrics.do_not_track() # Komentari jika Prometheus tidak digunakan
def video_feed_a1():
    return Response(
        generate_frames_for_area("A1"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/a1/raw_feed")
# @metrics.do_not_track() # Komentari jika Prometheus tidak digunakan
def raw_feed_a1():
    return Response(
        generate_raw_frames_for_area("A1"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

# ... (Rute-rute A2, Combined, Custom Metrics yang tidak digunakan sudah dikomentari/dihapus di versi sebelumnya)


def get_detections_for_area(area_id):
    if area_id != "A1":
        return jsonify({"error": "Area not supported"}), 404

    area_data = areas_data["A1"]
    if area_data["last_frame_time"]:
        time_diff = (datetime.now() - area_data["last_frame_time"]).total_seconds()
        if time_diff > 10: 
            area_data["connection_status"] = False
    
    if not area_data["latest_detection"] or not area_data["latest_detection"].get(
        "detections"
    ):
        return jsonify(
            {
                "status": "No detections yet",
                "object_counts": {"car": 0},
                "connection_status": area_data["connection_status"],
                "area": area_id,
            }
        )
    
    high_confidence_cars = [
        d
        for d in area_data["latest_detection"]["detections"]
        if d["class"] == "car" and d["confidence"] > 0.8
    ]
    car_count_high_conf = len(high_confidence_cars)
    return jsonify(
        {
            "object_counts": {"car": car_count_high_conf},
            "high_confidence_detections": high_confidence_cars,
            "total_detections_in_frame": len(
                area_data["latest_detection"]["detections"]
            ),
            "confidence_threshold": 0.8,
            "connection_status": area_data["connection_status"],
            "last_update": area_data["last_frame_time"].isoformat()
            if area_data["last_frame_time"]
            else None,
            "area": area_id,
        }
    )


def get_status_for_area(area_id):
    if area_id != "A1":
        return jsonify({"error": "Area not supported"}), 404

    area_data = areas_data["A1"]
    if area_data["last_frame_time"]:
        time_diff = (datetime.now() - area_data["last_frame_time"]).total_seconds()
        if time_diff > 10:
            area_data["connection_status"] = False
    return jsonify(
        {
            "connection_status": area_data["connection_status"],
            "last_frame_time": area_data["last_frame_time"].isoformat()
            if area_data["last_frame_time"]
            else None,
            "has_frame": areas_data["A1"]["latest_frame"] is not None,
            "area": area_id,
        }
    )


def get_area_detection_data(area_id):
    if area_id != "A1":
        return {"car_count": 0, "detections": [], "connection_status": False}

    area_data = areas_data["A1"]
    if area_data["last_frame_time"]:
        time_diff = (datetime.now() - area_data["last_frame_time"]).total_seconds()
        if time_diff > 10:
            area_data["connection_status"] = False
    if not area_data["latest_detection"] or not area_data["latest_detection"].get(
        "detections"
    ):
        return {
            "car_count": 0,
            "detections": [],
            "connection_status": area_data["connection_status"],
        }
    high_confidence_cars = [
        d
        for d in area_data["latest_detection"]["detections"]
        if d["class"] == "car" and d["confidence"] > 0.8
    ]
    return {
        "car_count": len(high_confidence_cars),
        "detections": high_confidence_cars,
        "connection_status": area_data["connection_status"],
    }


def get_status_data(area_id):
    if area_id != "A1":
        return {"connection_status": False, "last_frame_time": None, "has_frame": False}

    area_data = areas_data["A1"]
    if area_data["last_frame_time"]:
        time_diff = (datetime.now() - area_data["last_frame_time"]).total_seconds()
        if time_diff > 10:
            area_data["connection_status"] = False
    return {
        "connection_status": area_data["connection_status"],
        "last_frame_time": area_data["last_frame_time"].isoformat()
        if area_data["last_frame_time"]
        else None,
        "has_frame": areas_data["A1"]["latest_frame"] is not None,
    }


def generate_frames_for_area(area_id):
    if area_id != "A1":
        placeholder = create_placeholder_image(area_id)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
        )
        return

    area_data = areas_data["A1"]
    while True:
        with area_data["frame_lock"]:
            if area_data["processed_frame"] is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + area_data["processed_frame"]
                    + b"\r\n"
                )
            else:
                placeholder = create_placeholder_image(area_id)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
                )
        time.sleep(0.06)


def generate_raw_frames_for_area(area_id):
    if area_id != "A1":
        placeholder = create_placeholder_image(area_id)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
        )
        return

    area_data = areas_data["A1"]
    while True:
        with area_data["frame_lock"]:
            if area_data["latest_frame"] is not None:
                ret, buffer = cv2.imencode('.jpg', area_data["latest_frame"])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + frame_bytes
                        + b"\r\n"
                    )
                else:
                    logger.error(f"Failed to encode raw frame for Area {area_id} to JPEG.")
                    placeholder = create_placeholder_image(area_id)
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
                    )
            else:
                logger.warning(f"No raw frame available for Area {area_id}. Sending placeholder.")
                placeholder = create_placeholder_image(area_id)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
                )
        time.sleep(0.1)


def create_placeholder_image(area_id):
    img = Image.new("RGB", (640, 480), color="gray")
    draw = ImageDraw.Draw(img)
    text = f"Area {area_id} - Camera Disconnected"
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        position = ((640 - text_width) // 2, (480 - text_height) // 2)
        draw.text(position, text, fill="white", font=font)
    except IOError:
        draw.text((180, 230), text, fill="white")
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="JPEG")
    return img_byte_arr.getvalue()


@app.after_request
def after_request(response):
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type,Authorization")
    response.headers.add("Access-Control-Allow-Methods", "GET,PUT,POST,DELETE")
    return response


@app.route("/health", methods=["GET"])
# @metrics.do_not_track()
def health_check():
    return (
        jsonify(
            {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "service": "neopark-server",
                "areas": {
                    "A1": {
                        "connection_status": areas_data["A1"]["connection_status"],
                        "has_frame": areas_data["A1"]["latest_frame"] is not None,
                    },
                },
            }
        ),
        200,
    )


@app.route("/custom_metrics", methods=["GET"])
# @metrics.do_not_track()
def custom_metrics_info():
    return (
        jsonify(
            {
                "available_metrics": [
                    "neopark_occupied_slots_area_a1",
                    "neopark_yolo_detection_confidence_score_histogram",
                    "neopark_yolo_car_detections_total",
                ],
                "metrics_endpoint": "/metrics",
                "note": "Access /metrics endpoint for Prometheus scraping",
            }
        ),
        200,
    )


# Fungsi teardown_camera_and_threads tidak lagi menggunakan dekorator
def teardown_camera_and_threads(exception=None):
    global stop_camera_thread, camera_read_thread

    if stop_camera_thread.is_set() and not (camera_read_thread and camera_read_thread.is_alive()):
        return # Sudah berhenti atau sedang berhenti

    logger.info("Signaling camera thread to stop...")
    stop_camera_thread.set()

    if camera_read_thread and camera_read_thread.is_alive():
        camera_read_thread.join(timeout=5)
        if camera_read_thread.is_alive():
            logger.warning("Camera read thread did not terminate gracefully.")
    
    logger.info("Camera and YOLO threads stopped and resources released.")


if __name__ == "__main__":
    logger.info(
        "Starting Combined Car Detection Server with Prometheus metrics enabled on /metrics"
    )
    
    stop_camera_thread.clear() 
    
    # Start camera reading thread
    camera_read_thread = threading.Thread(target=read_camera_frames, daemon=True)
    camera_read_thread.start()
    logger.info("Main camera read thread initiated.")

    # Start YOLO processing thread for A1
    yolo_thread_a1 = threading.Thread(target=yolo_processing_thread_func, args=("A1",), daemon=True)
    yolo_thread_a1.start()
    logger.info("YOLO processing thread for A1 initiated.")

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
    except KeyboardInterrupt:
        logger.info("Server received KeyboardInterrupt. Shutting down threads gracefully...")
    finally:
        teardown_camera_and_threads()