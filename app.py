"""
Smart Traffic Management System - Modular Architecture
=======================================================
Learn: Image Processing, OCR, Vehicle Tracking, Flask API

Features:
- Demo Mode (works without camera)
- ROI-based OCR
- Simple Vehicle Tracking
- Modular Architecture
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

try:
    import serial
    ARDUINO_AVAILABLE = True
except:
    ARDUINO_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'traffic_secret_key_2026'

# ============================================================
# CONFIGURATION
# ============================================================
ADMIN_PASSWORD = "hackathon2026"
DEMO_MODE = True  # Set False to use camera

DEMO_IMAGES = [
    "dataset/traffic1.jpg",
    "dataset/traffic 2.jpg",
    "dataset/traffic 3.jpg",
    "dataset/no_helmet.jpg",
    "dataset/red_traffic_light.jpg",
    "dataset/wrong_side.jpg",
]

VIOLATION_FINES = {
    "No Helmet": 500,
    "Over Speeding": 1000,
    "Red Light": 1000,
    "Signal Jump": 1000,
    "Triple Riding": 500,
    "Wrong Lane": 500,
    "Using Mobile": 1000,
    "No Seatbelt": 200,
}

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
        if area > min_area and 1.5 < aspect_ratio < 6:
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
    except:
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
        
        rois = detect_roi(processed, min_area=500)
        best_text = ""
        best_conf = 0
        
        results = reader.readtext(processed, detail=1)
        for bbox, text, conf in results:
            if conf > 0.5:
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
        return ""

# ============================================================
# VIOLATION & FINE - LEARN: Rule-based Detection
# ============================================================

def detect_violations(vehicle, plate, speed):
    """LEARN: Rule-based violation detection"""
    violations = []
    
    if vehicle == "motorcycle":
        violations.append("Check Helmet")
    
    if speed > 50:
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

def init_database():
    """LEARN: SQLite initialization"""
    try:
        conn = sqlite3.connect('traffic_system.db')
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
                photo_path TEXT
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
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO system_logs (event_type, description) VALUES (?, ?)",
            (event_type, description)
        )
        conn.commit()
        conn.close()
    except:
        pass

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

# ============================================================
# CAMERA/DEMO THREAD
# ============================================================

def camera_thread():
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
                violations = detect_violations(vehicle, plate, 30)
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
                        "speed": 30,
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
        except:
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
            violations = detect_violations(vehicle, plate, 30)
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
    return render_template("index.html")

@app.route("/admin")
def admin_panel():
    return render_template("admin.html")

@app.route("/start_camera")
def start_camera():
    with camera_lock:
        if detection_data["status"] in ["online", "starting"]:
            return jsonify({"status": "info", "message": "Already running"})
        detection_data["status"] = "starting"
    
    thread = threading.Thread(target=camera_thread, daemon=True)
    thread.start()
    
    time.sleep(2)
    return jsonify({"status": "success", "message": "Started", "mode": detection_data["mode"]})

@app.route("/stop_camera")
def stop_camera():
    with camera_lock:
        detection_data["status"] = "stopping"
    time.sleep(1)
    return jsonify({"status": "success"})

@app.route("/get_details")
def get_details():
    with camera_lock:
        return jsonify(detection_data.copy())

@app.route("/video_feed")
def video_feed():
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
            except:
                pass
            time.sleep(0.1)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/generate_challan", methods=["POST"])
def generate_challan():
    try:
        data = request.get_json()
        challan_id = f"CH{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        violations = data.get("violations", "")
        fine = float(data.get("fine_amount", 0))
        if fine == 0 and violations:
            violation_list = violations.split(", ") if isinstance(violations, str) else violations
            fine = calculate_fine(violation_list)
        
        photo_path = ""
        with camera_lock:
            if current_frame is not None:
                photo_path = f"static/violation_{int(time.time())}.jpg"
                cv2.imwrite(photo_path, current_frame)
        
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO challans (challan_id, owner_name, vehicle_type, plate_number,
                                violations, fine_amount, photo_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            challan_id,
            data.get("owner_name", ""),
            data.get("vehicle_type", ""),
            data.get("plate_number", ""),
            violations,
            fine,
            photo_path
        ))
        conn.commit()
        conn.close()
        
        log_event("challan", f"Generated: {challan_id}")
        return jsonify({"status": "success", "challan_id": challan_id, "fine": fine})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/api/admin/stats")
def admin_stats():
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM challans")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'pending'")
        pending = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'paid'")
        paid = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'sent'")
        sent = cursor.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            "total_challans": total,
            "pending_challans": pending,
            "paid_challans": paid,
            "sent_challans": sent,
            "vehicles_tracked": tracker.get_count()
        })
    except:
        return jsonify({"total_challans": 0, "pending_challans": 0, "paid_challans": 0, "sent_challans": 0, "vehicles_tracked": 0})

@app.route("/api/admin/challans")
def admin_challans():
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM challans ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        
        challans = []
        for row in rows:
            challans.append({
                "id": row[0],
                "challan_id": row[1],
                "owner_name": row[2],
                "vehicle_type": row[3],
                "plate_number": row[4],
                "violations": row[5],
                "fine_amount": row[6],
                "status": row[7],
                "created_at": row[8]
            })
        return jsonify(challans)
    except:
        return jsonify([])

@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json()
    if data.get("password") == ADMIN_PASSWORD:
        session["admin"] = True
        return jsonify({"status": "success"})
    return jsonify({"status": "error", "message": "Invalid password"})

@app.route("/api/check_auth")
def check_auth():
    return jsonify({"authenticated": session.get("admin", False)})

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("  Smart Traffic Management System")
    print("=" * 50)
    print(f"  Mode: {'DEMO' if DEMO_MODE else 'CAMERA'}")
    print(f"  Monitor: http://127.0.0.1:5000/")
    print(f"  Admin: http://127.0.0.1:5000/admin")
    print(f"  Password: {ADMIN_PASSWORD}")
    print("=" * 50)
    
    init_database()
    app.run(debug=False, host="127.0.0.1", port=5000, threaded=True)
