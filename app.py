"""
Smart Traffic Management System - Modular Architecture
======================================================
Learn: Image Processing, OCR, Vehicle Tracking, Flask API

Features:
- Demo Mode (works without camera)
- ROI-based OCR
- Simple Vehicle Tracking
- Modular Architecture
- Security: Auth, CSRF, Rate Limiting, Input Validation
"""

import cv2
import threading
import time
import easyocr
from ultralytics import YOLO
from flask import Flask, render_template, Response, jsonify, request, session
import numpy as np
from datetime import datetime
import os
import re
import logging
import sqlite3
import secrets
import json

try:
    import serial
    ARDUINO_AVAILABLE = True
except Exception:
    ARDUINO_AVAILABLE = False

from config import get_config
from auth import (
    login_required, csrf_protect, check_rate_limit,
    generate_csrf_token, validator, limiter, log_security_event
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

config = get_config()

app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = config.SESSION_COOKIE_SAMESITE

if config.DEBUG:
    app.config["SESSION_COOKIE_SECURE"] = False
else:
    app.config["SESSION_COOKIE_SECURE"] = True

# ============================================================
# TEMPLATE CONTEXT
# ============================================================

@app.context_processor
def inject_csrf_token():
    """Inject CSRF token into all templates."""
    return dict(csrf_token=generate_csrf_token)


# ============================================================
# CONFIGURATION
# ============================================================

ADMIN_PASSWORD = config.ADMIN_PASSWORD
DEMO_MODE = config.DEMO_MODE

DEMO_IMAGES = config.DEMO_IMAGES
VIOLATION_FINES = config.VIOLATION_FINES

# ============================================================
# MODEL INITIALIZATION
# ============================================================

yolo_model = None
reader = None

def load_models():
    """Load YOLO and OCR models at startup"""
    global yolo_model, reader
    try:
        yolo_model = YOLO("yolov8n.pt")
        logger.info("YOLO model loaded")
    except Exception as e:
        logger.warning(f"YOLO failed: {e}")

    try:
        reader = easyocr.Reader(['en'], gpu=False)
        logger.info("EasyOCR loaded")
    except Exception as e:
        logger.warning(f"EasyOCR failed: {e}")

load_models()

# ============================================================
# IMAGE PROCESSING - LEARN: OpenCV Basics
# ============================================================

def preprocess_image(image):
    """
    LEARN: Image preprocessing
    - Grayscale conversion
    - Contrast enhancement (CLAHE)
    """
    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    return enhanced

def detect_roi(image, min_area=1000):
    """
    LEARN: Region of Interest Detection
    - Find contours
    - Filter by area and aspect ratio
    """
    if image is None:
        return []

    blurred = cv2.bilateralFilter(image, 11, 17, 17)
    edged = cv2.Canny(blurred, 30, 200)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0
        if area > min_area and 1.0 < aspect_ratio < 8:
            rois.append((x, y, w, h))

    return rois

# ============================================================
# VEHICLE DETECTION - LEARN: YOLO Object Detection
# ============================================================

def detect_vehicles(frame):
    """
    LEARN: Object Detection with YOLO
    - Uses pre-trained COCO model
    - Detects: car, truck, bus, motorcycle
    """
    if not yolo_model or frame is None:
        return "", 0, None

    try:
        results = yolo_model(frame, verbose=False)[0]
        best_vehicle = ""
        best_conf = 0
        best_box = None

        vehicle_classes = {
            2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 1: 'bicycle',
        }

        for box in results.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            label = results.names[cls]

            if label in vehicle_classes.values() and conf > best_conf:
                best_vehicle = label
                best_conf = conf
                best_box = box.xyxy[0].cpu().numpy()

        return best_vehicle, best_conf, best_box
    except Exception as e:
        logger.error(f"Vehicle detection error: {e}")
        return "", 0, None

def draw_detection(frame, vehicle, plate, violations, conf):
    """
    LEARN: Drawing on OpenCV frames
    - Bounding boxes
    - Text annotations
    """
    if frame is None:
        return frame

    height, width = frame.shape[:2]

    if vehicle:
        cv2.rectangle(frame, (10, 10), (300, 80), (0, 255, 0), 2)
        cv2.putText(frame, f"Vehicle: {vehicle}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {conf:.1f}%", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if plate:
        cv2.rectangle(frame, (width - 250, 10), (width - 10, 50), (0, 255, 255), -1)
        cv2.putText(frame, f"Plate: {plate}", (width - 240, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    if violations:
        y_offset = 100
        for v in violations:
            cv2.rectangle(frame, (10, y_offset), (400, y_offset + 30), (0, 0, 255), -1)
            cv2.putText(frame, f"VIOLATION: {v}", (15, y_offset + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 40

    mode_text = "DEMO MODE" if DEMO_MODE else "LIVE CAMERA"
    cv2.rectangle(frame, (width - 120, height - 40), (width - 10, height - 10), (255, 0, 0), -1)
    cv2.putText(frame, mode_text, (width - 115, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return frame

# ============================================================
# LICENSE PLATE OCR - LEARN: OCR with EasyOCR
# ============================================================

def clean_plate_text(text):
    """LEARN: Text cleaning for license plates"""
    cleaned = re.sub(r'[^A-Za-z0-9]', '', text.upper())
    if 4 <= len(cleaned) <= 12:
        return cleaned
    return ""

def preprocess_plate_region(crop):
    """LEARN: Preprocessing for plate images"""
    if crop is None or crop.size == 0:
        return None

    try:
        if len(crop.shape) == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        return thresh
    except Exception as e:
        logger.error(f"Plate preprocessing error: {e}")
        return None

def detect_plate(frame):
    """
    LEARN: OCR Pipeline
    1. Preprocess image
    2. Detect ROI regions
    3. Run OCR on regions
    4. Validate results
    """
    if not reader or frame is None:
        return ""

    try:
        processed = preprocess_image(frame)
        if processed is None:
            return ""

        rois = detect_roi(processed, min_area=config.MIN_ROI_AREA)
        best_text = ""
        best_conf = 0

        results = reader.readtext(processed, detail=1)
        for bbox, text, conf in results:
            if conf > config.MIN_OCR_CONFIDENCE:
                cleaned = clean_plate_text(text)
                if cleaned and len(cleaned) >= 4 and conf > best_conf:
                    best_text = cleaned
                    best_conf = conf

        for x, y, w, h in rois[:5]:
            roi = processed[y:y+h, x:x+w]
            if roi.size > 0:
                preprocessed_roi = preprocess_plate_region(roi)
                if preprocessed_roi is not None:
                    roi_results = reader.readtext(preprocessed_roi, detail=1)
                    for bbox, text, conf in roi_results:
                        if conf > 0.4:
                            cleaned = clean_plate_text(text)
                            if cleaned and len(cleaned) >= 4 and conf > best_conf:
                                best_text = cleaned
                                best_conf = conf

        return best_text
    except Exception as e:
        logger.error(f"Plate detection error: {e}")
        return ""

# ============================================================
# VIOLATION & FINE - LEARN: Rule-based Detection
# ============================================================

def detect_violations(vehicle, plate, speed):
    """LEARN: Rule-based violation detection"""
    violations = []

    if vehicle == "motorcycle":
        violations.append("Check Helmet")

    if speed > config.SPEED_LIMIT:
        violations.append(f"Over Speeding ({int(speed)} km/h)")

    if plate and len(plate) < 6:
        violations.append("Invalid Plate")

    return violations

def calculate_fine(violations):
    """LEARN: Fine calculation"""
    total = 0
    for v in violations:
        for key, amount in VIOLATION_FINES.items():
            if key.lower() in v.lower():
                total += amount
                break
    return total if total > 0 else 100

# ============================================================
# VEHICLE TRACKING - LEARN: Simple Tracking
# ============================================================

class VehicleTracker:
    """LEARN: Simple vehicle tracking"""
    def __init__(self, max_history=30):
        self.tracked = {}
        self.max_history = max_history

    def update(self, plate, position):
        if not plate:
            return
        current_time = time.time()
        if plate not in self.tracked:
            self.tracked[plate] = []
        self.tracked[plate].append((current_time, position))
        if len(self.tracked[plate]) > self.max_history:
            self.tracked[plate] = self.tracked[plate][-self.max_history:]

    def get_count(self):
        return len(self.tracked)

    def get_all(self):
        return list(self.tracked.keys())

# ============================================================
# DATABASE
# ============================================================

def get_db_connection():
    """Create a database connection with row factory."""
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    """LEARN: SQLite initialization"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS challans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                challan_id TEXT UNIQUE,
                owner_name TEXT,
                vehicle_type TEXT,
                plate_number TEXT,
                violations TEXT,
                fine_amount REAL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                photo_path TEXT,
                admin_notes TEXT DEFAULT ''
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                event_type TEXT,
                description TEXT
            )
        ''')

        conn.commit()
        conn.close()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Database error: {e}")

def log_event(event_type, description):
    """Log an event to the database."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO system_logs (event_type, description) VALUES (?, ?)",
            (event_type, description)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Failed to log event: {e}")

# ============================================================
# GLOBAL STATE
# ============================================================

camera = None
camera_lock = threading.Lock()
current_frame = None
tracker = VehicleTracker()

detection_data = {
    "mode": "demo" if DEMO_MODE else "camera",
    "vehicle_type": "",
    "plate_number": "",
    "violations": [],
    "fine_amount": 0,
    "confidence": 0,
    "speed": 0,
    "timestamp": "",
    "status": "offline",
    "vehicles_tracked": 0,
}

signal_state_lock = threading.Lock()
signal_state = {"signal": "G", "last_changed": time.time()}

# ============================================================
# CAMERA/DEMO THREAD
# ============================================================

def camera_thread():
    """Start camera or demo processing thread."""
    if DEMO_MODE:
        run_demo_mode()
    else:
        run_camera_mode()

def run_demo_mode():
    """
    LEARN: Demo mode - process sample images
    Works without camera hardware
    """
    global current_frame, detection_data

    logger.info("Running in DEMO MODE")
    log_event("system", "Demo mode started")

    image_index = 0

    while True:
        with camera_lock:
            if detection_data["status"] == "stopping":
                break

        image_path = DEMO_IMAGES[image_index % len(DEMO_IMAGES)]

        if os.path.exists(image_path):
            frame = cv2.imread(image_path)

            if frame is not None:
                vehicle, conf, box = detect_vehicles(frame)
                plate = detect_plate(frame)
                violations = detect_violations(vehicle, plate, config.DEMO_SPEED)
                fine = calculate_fine(violations)
                tracker.update(plate, box)

                processed_frame = draw_detection(frame, vehicle, plate, violations, conf * 100)

                with camera_lock:
                    current_frame = processed_frame
                    detection_data.update({
                        "vehicle_type": vehicle,
                        "plate_number": plate,
                        "violations": violations,
                        "fine_amount": fine,
                        "confidence": round(conf * 100, 1),
                        "speed": config.DEMO_SPEED,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "status": "online",
                        "vehicles_tracked": tracker.get_count()
                    })

                if plate:
                    log_event("detection", f"Plate: {plate}, Vehicle: {vehicle}")

        image_index += 1
        time.sleep(3)

def run_camera_mode():
    """Real camera processing"""
    global camera, current_frame, detection_data

    camera_found = False
    for i in range(5):
        try:
            camera = cv2.VideoCapture(i)
            if camera.isOpened():
                ret, _ = camera.read()
                if ret:
                    logger.info(f"Camera {i} working")
                    camera_found = True
                    break
                camera.release()
        except Exception as e:
            logger.warning(f"Camera {i} error: {e}")
            continue

    if not camera_found:
        logger.warning("No camera found, switching to demo mode")
        with camera_lock:
            detection_data["status"] = "demo_fallback"
        run_demo_mode()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0

    while True:
        with camera_lock:
            if detection_data["status"] == "stopping":
                break

        ret, frame = camera.read()
        if not ret:
            time.sleep(0.1)
            continue

        with camera_lock:
            current_frame = frame.copy()
            detection_data["status"] = "online"

        frame_count += 1
        if frame_count % 10 == 0:
            vehicle, conf, box = detect_vehicles(frame)
            plate = detect_plate(frame)
            violations = detect_violations(vehicle, plate, config.DEMO_SPEED)
            fine = calculate_fine(violations)
            tracker.update(plate, box)

            with camera_lock:
                detection_data.update({
                    "vehicle_type": vehicle,
                    "plate_number": plate,
                    "violations": violations,
                    "fine_amount": fine,
                    "confidence": round(conf * 100, 1),
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "vehicles_tracked": tracker.get_count()
                })

        time.sleep(0.05)

    if camera:
        camera.release()

# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def index():
    """Render the main monitoring page."""
    return render_template("index.html")

@app.route("/admin")
def admin_panel():
    """Render the admin dashboard."""
    return render_template("admin.html")

@app.route("/start_camera", methods=["POST"])
@csrf_protect
def start_camera():
    """Start the camera or demo processing."""
    with camera_lock:
        if detection_data["status"] in ["online", "starting"]:
            return jsonify({"status": "info", "message": "Already running"})
        detection_data["status"] = "starting"

    thread = threading.Thread(target=camera_thread, daemon=True)
    thread.start()

    time.sleep(2)
    return jsonify({"status": "success", "message": "Started", "mode": detection_data["mode"]})

@app.route("/stop_camera", methods=["POST"])
@csrf_protect
def stop_camera():
    """Stop the camera or demo processing."""
    with camera_lock:
        detection_data["status"] = "stopping"
    time.sleep(1)
    return jsonify({"status": "success"})

@app.route("/get_details")
def get_details():
    """Get current detection details."""
    with camera_lock:
        return jsonify(detection_data.copy())

@app.route("/video_feed")
def video_feed():
    """Stream video feed as MJPEG."""
    def generate():
        while True:
            with camera_lock:
                frame = current_frame

            if frame is None:
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, "Starting...", (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                frame = placeholder

            try:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except Exception as e:
                logger.error(f"Video feed error: {e}")
            time.sleep(0.1)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/generate_challan", methods=["POST"])
@csrf_protect
def generate_challan():
    """Generate a new e-challan with input validation."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        # Validate inputs
        plate_valid, plate = validator.validate_plate(data.get("plate_number", ""))
        if not plate_valid:
            return jsonify({"status": "error", "message": plate}), 400

        name_valid, name = validator.validate_name(data.get("owner_name", ""))
        if not name_valid:
            return jsonify({"status": "error", "message": name}), 400

        vehicle_type = validator.sanitize_string(data.get("vehicle_type", ""), 50)

        # Validate violations
        violations_raw = data.get("violations", "")
        violations_valid, violations = validator.validate_violations(violations_raw)
        if not violations_valid:
            return jsonify({"status": "error", "message": "Invalid violations"}), 400

        # Calculate fine
        fine = calculate_fine(violations)

        # Generate unique challan ID with random suffix to avoid collisions
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        random_suffix = secrets.token_hex(2).upper()
        challan_id = f"CH{timestamp}{random_suffix}"

        # Capture violation photo
        photo_path = ""
        with camera_lock:
            if current_frame is not None:
                photo_path = f"static/violation_{int(time.time())}.jpg"
                cv2.imwrite(photo_path, current_frame)

        # Save to database
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO challans (challan_id, owner_name, vehicle_type, plate_number,
                                violations, fine_amount, photo_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            challan_id,
            name,
            vehicle_type,
            plate,
            json.dumps(violations),
            fine,
            photo_path
        ))
        conn.commit()
        conn.close()

        log_event("challan", f"Generated: {challan_id}")
        return jsonify({
            "status": "success", "challan_id": challan_id, "fine": fine,
            "challan": {
                "challan_id": challan_id,
                "owner_name": name,
                "vehicle_type": vehicle_type,
                "plate_number": plate,
                "violations": violations,
                "fine_amount": fine,
                "timestamp": datetime.now().strftime("%H:%M:%S")
            }
        })
    except Exception as e:
        logger.error(f"Challan generation error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/admin/stats")
@login_required
def admin_stats():
    """Get admin dashboard statistics."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM challans")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'pending'")
        pending = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'paid'")
        paid = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'sent'")
        sent = cursor.fetchone()[0]

        cursor.execute("SELECT COALESCE(SUM(fine_amount), 0) FROM challans WHERE status = 'pending'")
        pending_amount = cursor.fetchone()[0]

        cursor.execute("SELECT COALESCE(SUM(fine_amount), 0) FROM challans WHERE status = 'paid'")
        collected = cursor.fetchone()[0]

        cursor.execute("SELECT vehicle_type, COUNT(*) FROM challans WHERE vehicle_type != '' GROUP BY vehicle_type")
        vd_rows = cursor.fetchall()

        conn.close()

        vehicle_distribution = {r[0]: r[1] for r in vd_rows}

        return jsonify({
            "total_challans": total,
            "pending_challans": pending,
            "paid_challans": paid,
            "sent_challans": sent,
            "total_pending_amount": pending_amount,
            "total_collected": collected,
            "vehicle_distribution": vehicle_distribution,
            "vehicles_tracked": tracker.get_count()
        })
    except Exception as e:
        logger.error(f"Admin stats error: {e}")
        return jsonify({
            "total_challans": 0, "pending_challans": 0, "paid_challans": 0,
            "sent_challans": 0, "total_pending_amount": 0, "total_collected": 0,
            "vehicle_distribution": {}, "vehicles_tracked": 0
        })

@app.route("/api/admin/challans")
@login_required
def admin_challans():
    """Get all challan records."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM challans ORDER BY created_at DESC LIMIT 100")
        rows = cursor.fetchall()
        conn.close()

        challans = []
        for row in rows:
            challans.append({
                "id": row["id"],
                "challan_id": row["challan_id"],
                "owner_name": row["owner_name"],
                "vehicle_type": row["vehicle_type"],
                "plate_number": row["plate_number"],
                "violations": row["violations"],
                "fine_amount": row["fine_amount"],
                "status": row["status"],
                "created_at": row["created_at"],
                "photo_path": row["photo_path"] or "",
                "admin_notes": row["admin_notes"] or ""
            })
        return jsonify(challans)
    except Exception as e:
        logger.error(f"Admin challans error: {e}")
        return jsonify([])

@app.route("/api/login", methods=["POST"])
@check_rate_limit()
def login():
    """Admin login with rate limiting."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        password = data.get("password", "")

        if not ADMIN_PASSWORD:
            return jsonify({"status": "error", "message": "Admin password not configured"}), 500

        if password == ADMIN_PASSWORD:
            session["admin_authenticated"] = True
            session.permanent = True
            log_event("auth", f"Login successful from {request.remote_addr}")
            return jsonify({"status": "success"})

        log_security_event("AUTH_FAILURE", "Invalid password attempt", request.remote_addr)
        return jsonify({"status": "error", "message": "Invalid password"})
    except Exception as e:
        logger.error(f"Login error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/check_auth")
def check_auth():
    """Check authentication status."""
    return jsonify({"authenticated": session.get("admin_authenticated", False)})

@app.route("/api/calculate_fine", methods=["POST"])
def api_calculate_fine():
    """Calculate fine for given violations."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        violations = data.get("violations", [])
        fine = calculate_fine(violations)
        breakdown = {}
        for v in violations:
            for key, amount in VIOLATION_FINES.items():
                if key.lower() in v.lower():
                    breakdown[key] = breakdown.get(key, 0) + amount
        return jsonify({"status": "success", "fine_amount": fine, "breakdown": breakdown})
    except Exception as e:
        logger.error(f"Fine calculation error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/signal/control", methods=["POST"])
@csrf_protect
def signal_control():
    """Control traffic signal color."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        color = data.get("color", "G")
        valid, msg = validator.validate_signal_color(color)
        if not valid:
            return jsonify({"status": "error", "message": msg}), 400

        with signal_state_lock:
            signal_state["signal"] = color
            signal_state["last_changed"] = time.time()

        log_event("camera", f"Signal changed to {color}")
        return jsonify({"status": "success", "signal": color})
    except Exception as e:
        logger.error(f"Signal control error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/signal/status")
def signal_status():
    """Get current signal status."""
    with signal_state_lock:
        return jsonify({"signal": signal_state["signal"], "last_changed": signal_state["last_changed"]})

@app.route("/restart_system", methods=["POST"])
@csrf_protect
def restart_system():
    """Restart the camera/demo processing."""
    with camera_lock:
        detection_data["status"] = "stopping"
    time.sleep(1)
    with camera_lock:
        detection_data["status"] = "starting"
    thread = threading.Thread(target=camera_thread, daemon=True)
    thread.start()
    time.sleep(1)
    return jsonify({"status": "success", "message": "System restarted"})

@app.route("/api/admin/logs")
@login_required
def admin_logs():
    """Get system logs."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM system_logs ORDER BY timestamp DESC LIMIT 50")
        rows = cursor.fetchall()
        conn.close()
        logs = []
        for row in rows:
            logs.append({
                "id": row["id"],
                "timestamp": row["timestamp"],
                "event_type": row["event_type"],
                "description": row["description"]
            })
        return jsonify(logs)
    except Exception as e:
        logger.error(f"Admin logs error: {e}")
        return jsonify([])

@app.route("/api/admin/send_challan", methods=["POST"])
@login_required
@csrf_protect
def admin_send_challan():
    """Mark a challan as sent."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        challan_id = data.get("challan_id")
        valid, msg = validator.validate_challan_id(challan_id)
        if not valid:
            return jsonify({"status": "error", "message": msg}), 400

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE challans SET status='sent' WHERE challan_id=?", (challan_id,))
        conn.commit()
        conn.close()
        log_event("challan", f"Sent challan {challan_id}")
        return jsonify({"status": "success"})
    except Exception as e:
        logger.error(f"Send challan error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/admin/delete_challan", methods=["POST"])
@login_required
@csrf_protect
def admin_delete_challan():
    """Delete a challan."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        challan_id = data.get("challan_id")
        valid, msg = validator.validate_challan_id(challan_id)
        if not valid:
            return jsonify({"status": "error", "message": msg}), 400

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM challans WHERE challan_id=?", (challan_id,))
        conn.commit()
        conn.close()
        log_event("challan", f"Deleted challan {challan_id}")
        return jsonify({"status": "success"})
    except Exception as e:
        logger.error(f"Delete challan error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/admin/update_challan", methods=["POST"])
@login_required
@csrf_protect
def admin_update_challan():
    """Update challan status and notes."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400

        challan_id = data.get("challan_id")
        valid, msg = validator.validate_challan_id(challan_id)
        if not valid:
            return jsonify({"status": "error", "message": msg}), 400

        status = data.get("status", "")
        if status not in ("pending", "paid", "sent", "cancelled"):
            return jsonify({"status": "error", "message": "Invalid status"}), 400

        notes = validator.sanitize_string(data.get("admin_notes", ""), 500)

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE challans SET status=?, admin_notes=? WHERE challan_id=?",
                       (status, notes, challan_id))
        conn.commit()
        conn.close()
        log_event("challan", f"Updated {challan_id} to {status}")
        return jsonify({"status": "success"})
    except Exception as e:
        logger.error(f"Update challan error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/admin/export_csv")
@login_required
def admin_export_csv():
    """Export challans as CSV."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM challans ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()

        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Challan ID", "Owner", "Vehicle", "Plate", "Violations", "Fine", "Status", "Created"])
        for r in rows:
            writer.writerow([
                r["id"], r["challan_id"], r["owner_name"], r["vehicle_type"],
                r["plate_number"], r["violations"], r["fine_amount"],
                r["status"], r["created_at"]
            ])

        from flask import make_response
        response = make_response(output.getvalue())
        output.close()
        response.headers["Content-Type"] = "text/csv"
        response.headers["Content-Disposition"] = "attachment; filename=challans_export.csv"
        return response
    except Exception as e:
        logger.error(f"CSV export error: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

@app.route("/api/logout", methods=["POST"])
@csrf_protect
def logout():
    """Logout and clear session."""
    session.clear()
    return jsonify({"status": "success"})

# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/api/health")
def health_check():
    """System health check endpoint."""
    return jsonify({
        "status": "healthy",
        "models_loaded": {
            "yolo": yolo_model is not None,
            "ocr": reader is not None
        },
        "camera_status": detection_data["status"],
        "demo_mode": DEMO_MODE,
        "timestamp": datetime.now().isoformat()
    })

# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Not found"}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"status": "error", "message": "Method not allowed"}), 405

@app.errorhandler(429)
def rate_limit_exceeded(e):
    return jsonify({"status": "error", "message": "Rate limit exceeded"}), 429

@app.errorhandler(500)
def internal_error(e):
    return jsonify({"status": "error", "message": "Internal server error"}), 500

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("  Smart Traffic Management System")
    print("=" * 50)
    print(f"  Mode: {'DEMO' if DEMO_MODE else 'CAMERA'}")
    print(f"  Monitor: http://{config.HOST}:{config.PORT}/")
    print(f"  Admin: http://{config.HOST}:{config.PORT}/admin")
    print("=" * 50)

    init_database()
    app.run(debug=config.DEBUG, host=config.HOST, port=config.PORT, threaded=True)
