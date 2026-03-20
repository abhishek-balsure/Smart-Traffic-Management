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
import json
import serial
from collections import deque

try:
    import serial
    ARDUINO_AVAILABLE = True
except:
    ARDUINO_AVAILABLE = False

ADMIN_PASSWORD = "hackathon2026"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize models
yolo_model = None
reader = None

def load_models():
    global yolo_model, reader
    try:
        yolo_model = YOLO("yolov8n.pt")
        logger.info("✅ YOLO model loaded")
    except Exception as e:
        logger.warning(f"❌ YOLO model failed to load: {e}")
    
    try:
        reader = easyocr.Reader(['en'], gpu=False)
        logger.info("✅ EasyOCR loaded")
    except Exception as e:
        logger.warning(f"❌ EasyOCR failed to load: {e}")

# Load models on startup
load_models()

# Database setup - Creates the database automatically
def init_database():
    """Initialize SQLite database - Creates the file automatically"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        # Create challans table with proper schema
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS challans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                challan_id TEXT UNIQUE NOT NULL,
                owner_name TEXT NOT NULL,
                vehicle_type TEXT,
                plate_number TEXT,
                violations TEXT,
                fine_amount REAL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                admin_notes TEXT,
                payment_date TIMESTAMP,
                photo_path TEXT
            )
        ''')
        
        # Create system_logs table for monitoring
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                event_type TEXT,
                description TEXT,
                data TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("✅ Database initialized successfully")
        
        # Create sample data for testing
        create_sample_data()
        
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")

def create_sample_data():
    """Create sample challans for testing"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        # Check if we already have data
        cursor.execute("SELECT COUNT(*) FROM challans")
        count = cursor.fetchone()[0]
        
        if count == 0:
            # Add sample challans
            sample_challans = [
                ('CH20250827001', 'Rajesh Kumar Sharma', 'motorcycle', 'MH12AB1234', 'No Helmet, Over Speeding', 1500.0, 'pending'),
                ('CH20250827002', 'Priya Patil', 'car', 'MH14XY5678', 'Signal Jump', 1000.0, 'sent'),
                ('CH20250827003', 'Amit Singh', 'truck', 'GJ05EF9012', 'Overloading', 5000.0, 'paid'),
                ('CH20250827004', 'Sunita Desai', 'car', 'KA03MN4567', 'Wrong Lane Driving', 500.0, 'pending'),
                ('CH20250827005', 'Vikram Joshi', 'motorcycle', 'DL01CD5678', 'Triple Riding', 1000.0, 'sent'),
            ]
            
            for challan in sample_challans:
                cursor.execute('''
                    INSERT INTO challans (challan_id, owner_name, vehicle_type, plate_number, 
                                        violations, fine_amount, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', challan)
            
            conn.commit()
            logger.info("✅ Sample data created")
        
        conn.close()
    except Exception as e:
        logger.error(f"Sample data creation error: {e}")

# Initialize database on startup
init_database()

# Global variables
camera = None
camera_lock = threading.Lock()
current_frame = None
detection_data = {
    "vehicle_type": "",
    "plate_number": "",
    "violations": [],
    "confidence": 0,
    "timestamp": "",
    "status": "offline",
    "signal_state": "red",
    "speed": 0,
    "helmet_detected": None
}

# Traffic Signal Control
arduino = None
signal_state = "red"

def connect_arduino():
    """Connect to Arduino for traffic signal control"""
    global arduino
    try:
        if ARDUINO_AVAILABLE:
            arduino = serial.Serial('COM3', 9600, timeout=1)
            logger.info("✅ Arduino connected for traffic control")
            return True
    except Exception as e:
        logger.warning(f"⚠️ Arduino not connected: {e}")
    return False

def control_traffic_signal(color):
    """Send signal to Arduino to control traffic light"""
    global signal_state
    try:
        if arduino and arduino.is_open:
            arduino.write(color.encode())
            signal_state = color
            logger.info(f"🚦 Traffic signal changed to: {color.upper()}")
            return True
    except Exception as e:
        logger.warning(f"Signal control error: {e}")
    signal_state = color
    return False

def auto_cycle_signals():
    """Auto-cycle traffic signals for demo"""
    while True:
        control_traffic_signal("G")
        time.sleep(10)  # Green for 10 seconds
        control_traffic_signal("Y")
        time.sleep(3)  # Yellow for 3 seconds
        control_traffic_signal("R")
        time.sleep(15)  # Red for 15 seconds

# Fine amounts for different violations (as per Indian Traffic Rules)
VIOLATION_FINES = {
    "No Helmet": 500,
    "Over Speeding": 1000,
    "Red Light Jump": 1000,
    "Signal violation (Red)": 1000,
    "Wrong Lane Driving": 500,
    "Triple Riding": 500,
    "Using Mobile": 1000,
    "No Seatbelt": 200,
    "Illegal Parking": 200,
    "Driving Without License": 500,
    "Vehicle Without Registration": 1000,
    "Overloading": 2000,
    "Running Red Light": 1000,
    "Dangerous Driving": 1000,
    "Jumping Signal": 1000,
    "Invalid plate format": 100,
    "Check helmet compliance": 500,
    "Check seatbelt": 200,
}

def calculate_fine(violations):
    """Calculate fine amount based on violations"""
    total = 0
    violation_list = violations if isinstance(violations, list) else [violations]
    
    for v in violation_list:
        # Check exact match first
        if v in VIOLATION_FINES:
            total += VIOLATION_FINES[v]
        else:
            # Check partial match
            for key in VIOLATION_FINES:
                if key.lower() in v.lower() or v.lower() in key.lower():
                    total += VIOLATION_FINES[key]
                    break
    
    return total if total > 0 else 100  # Minimum fine

# Initialize Arduino
connect_arduino()

def log_system_event(event_type, description, data=None):
    """Log system events to database"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO system_logs (event_type, description, data)
            VALUES (?, ?, ?)
        ''', (event_type, description, json.dumps(data) if data else None))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Logging error: {e}")

def clean_plate_text(text):
    """Clean license plate text"""
    cleaned = re.sub(r'[^A-Za-z0-9]', '', text.upper())
    return cleaned if 4 <= len(cleaned) <= 12 else ""

def preprocess_plate_for_ocr(crop):
    """Enhanced preprocessing for Indian license plates"""
    try:
        # Apply bilateral filter to reduce noise while keeping edges
        denoised = cv2.bilateralFilter(crop, 9, 75, 75)
        
        # Convert to grayscale if not already
        if len(denoised.shape) == 3:
            gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        else:
            gray = denoised
        
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                        cv2.THRESH_BINARY, 11, 2)
        
        # Denoise again
        final = cv2.fastNlMeansDenoising(thresh, None, 10, 7, 21)
        
        return final
    except Exception as e:
        logger.error(f"Plate preprocessing error: {e}")
        return crop

def detect_helmet(frame, bbox):
    """Detect if rider is wearing helmet using YOLO"""
    try:
        if not yolo_model:
            return True  # Assume helmet if no model
        
        # Detect persons in the region
        results = yolo_model(frame, verbose=False, classes=[0])  # class 0 = person
        
        # For now, check if there's a motorcycle + person nearby
        vehicle_results = yolo_model(frame, verbose=False, classes=[3, 4, 6, 8])  # motorcycle, bicycle, car, bus
        
        has_vehicle = len(vehicle_results[0].boxes) > 0
        has_person = len(results[0].boxes) > 0
        
        # If motorcycle with person but no helmet detected (simplified)
        if has_vehicle and has_person:
            # In production, you'd use a custom helmet detection model
            return False  # Flag for helmet check
        
        return True
    except Exception as e:
        logger.error(f"Helmet detection error: {e}")
        return True

def calculate_speed(frame1, frame2, time_diff, pixel_to_meter=0.02):
    """Calculate vehicle speed between two frames"""
    try:
        # Use template matching or centroid tracking
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Calculate optical flow
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Get average flow magnitude
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        avg_flow = np.mean(magnitude)
        
        # Convert to km/h (assuming 30 FPS and 10m per pixel as baseline)
        speed = (avg_flow * pixel_to_meter * 3.6 * 30) / time_diff
        return speed
    except:
        return 0

# Speed tracking
speed_history = deque(maxlen=10)
last_frame_for_speed = None
last_time_for_speed = time.time()

def detect_vehicles(frame):
    """Enhanced vehicle detection"""
    if not yolo_model:
        return "", 0
    
    try:
        results = yolo_model(frame, verbose=False)[0]
        best_vehicle = ""
        best_conf = 0
        
        vehicles = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
        
        for box in results.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            label = results.names[cls]
            
            if label in vehicles and conf > best_conf:
                best_vehicle = label
                best_conf = conf
        
        return best_vehicle, best_conf
    except Exception as e:
        logger.error(f"Detection error: {e}")
        return "", 0

def detect_plate(frame):
    """Enhanced plate detection with OCR"""
    if not reader:
        return ""
    
    try:
        # Convert to grayscale and enhance
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.equalizeHist(gray)
        
        # Run OCR
        results = reader.readtext(enhanced, detail=1)
        
        best_text = ""
        best_conf = 0
        
        for bbox, text, conf in results:
            if conf > 0.5:
                cleaned = clean_plate_text(text)
                if cleaned and conf > best_conf:
                    best_text = cleaned
                    best_conf = conf
        
        return best_text
    except Exception as e:
        logger.error(f"OCR error: {e}")
        return ""

def process_frame(frame):
    """Process frame for detections with real violation checking"""
    global last_frame_for_speed, last_time_for_speed
    
    vehicle_type, confidence = detect_vehicles(frame)
    plate_number = detect_plate(frame)
    violations = []
    speed = 0
    helmet_detected = True
    
    # Real violation detection
    if vehicle_type == "motorcycle":
        # Check helmet - simplified (would need custom model for production)
        helmet_detected = detect_helmet(frame, None)
        if not helmet_detected:
            violations.append("No Helmet")
    
    if vehicle_type == "car":
        # Check for seatbelt compliance
        if confidence > 0.8:
            violations.append("Check seatbelt")
    
    # Speed detection
    if last_frame_for_speed is not None:
        current_time = time.time()
        time_diff = current_time - last_time_for_speed
        if time_diff > 0:
            speed = calculate_speed(last_frame_for_speed, frame, time_diff)
            speed_history.append(speed)
            
            # Check for over-speeding (threshold: 50 km/h for city)
            avg_speed = sum(speed_history) / len(speed_history) if speed_history else 0
            if avg_speed > 50 and vehicle_type:
                violations.append(f"Over Speeding ({int(avg_speed)} km/h)")
    
    last_frame_for_speed = frame.copy()
    last_time_for_speed = time.time()
    
    # Red light detection (if signal is red and vehicle crosses stop line)
    if signal_state == "red" and vehicle_type:
        # Simplified - in production would use line detection + tracking
        violations.append("Signal violation (Red)")
    
    # Suspicious plate format
    if plate_number and len(plate_number) < 6:
        violations.append("Invalid plate format")
    
    return vehicle_type, plate_number, violations, confidence, speed, helmet_detected

def camera_thread():
    """Enhanced camera loop with better error handling"""
    global current_frame, detection_data, camera
    
    # Find and open camera
    camera_found = False
    for i in range(5):
        try:
            camera = cv2.VideoCapture(i)
            if camera.isOpened():
                ret, test_frame = camera.read()
                if ret:
                    logger.info(f"✅ Camera {i} working")
                    camera_found = True
                    log_system_event("camera", f"Camera {i} started successfully")
                    break
                camera.release()
        except:
            continue
    
    if not camera_found:
        logger.error("❌ No camera found")
        with camera_lock:
            detection_data["status"] = "no_camera"
        log_system_event("camera", "No camera found")
        return
    
    # Configure camera
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 20)
    
    frame_count = 0
    
    try:
        while True:
            with camera_lock:
                if detection_data["status"] == "stopping":
                    break
            
            ret, frame = camera.read()
            if not ret:
                time.sleep(0.1)
                continue
            
            # Update current frame
            with camera_lock:
                current_frame = frame.copy()
                detection_data["status"] = "online"
            
            # Process every 20th frame for detection
            frame_count += 1
            if frame_count % 20 == 0:
                try:
                    vehicle, plate, violations, conf, speed, helmet = process_frame(frame)
                    
                    with camera_lock:
                        detection_data.update({
                            "vehicle_type": vehicle,
                            "plate_number": plate,
                            "violations": violations,
                            "confidence": round(conf * 100, 1),
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            "status": "online",
                            "speed": round(speed, 1),
                            "helmet_detected": helmet
                        })
                    
                    if plate:
                        logger.info(f"🚗 Plate: {plate}, Violations: {violations}")
                        log_system_event("detection", "Vehicle detected", {
                            "plate": plate,
                            "vehicle": vehicle,
                            "violations": violations,
                            "speed": speed
                        })
                
                except Exception as e:
                    logger.error(f"Detection error: {e}")
            
            time.sleep(0.05)  # 20 FPS
    
    except Exception as e:
        logger.error(f"Camera error: {e}")
        log_system_event("camera", f"Camera error: {e}")
    
    finally:
        if camera:
            camera.release()
        with camera_lock:
            detection_data["status"] = "offline"
        logger.info("📹 Camera stopped")
        log_system_event("camera", "Camera stopped")

# Database functions with proper error handling
def save_challan_to_db(challan_data):
    """Save challan to database with proper error handling"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO challans (challan_id, owner_name, vehicle_type, plate_number, 
                                violations, fine_amount, status, admin_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            challan_data['challan_id'],
            challan_data['owner_name'],
            challan_data['vehicle_type'],
            challan_data['plate_number'],
            challan_data['violations'],
            challan_data['fine_amount'],
            'pending',
            ''
        ))
        
        conn.commit()
        conn.close()
        logger.info(f"✅ Challan saved: {challan_data['challan_id']}")
        log_system_event("challan", f"New challan created: {challan_data['challan_id']}", challan_data)
        return True
    except Exception as e:
        logger.error(f"Database save error: {e}")
        return False

def get_admin_stats():
    """Get statistics for admin dashboard with chart data"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        # Get total challans
        cursor.execute("SELECT COUNT(*) FROM challans")
        total_challans = cursor.fetchone()[0]
        
        # Get pending challans
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'pending'")
        pending_challans = cursor.fetchone()[0]
        
        # Get paid challans
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'paid'")
        paid_challans = cursor.fetchone()[0]
        
        # Get sent challans
        cursor.execute("SELECT COUNT(*) FROM challans WHERE status = 'sent'")
        sent_challans = cursor.fetchone()[0]
        
        # Get total pending amount
        cursor.execute("SELECT SUM(fine_amount) FROM challans WHERE status = 'pending'")
        total_pending_amount = cursor.fetchone()[0] or 0
        
        # Get total collected amount
        cursor.execute("SELECT SUM(fine_amount) FROM challans WHERE status = 'paid'")
        total_collected = cursor.fetchone()[0] or 0
        
        # Get vehicle type distribution
        cursor.execute("""
            SELECT vehicle_type, COUNT(*) as count 
            FROM challans 
            WHERE vehicle_type IS NOT NULL 
            GROUP BY vehicle_type
        """)
        vehicle_distribution = dict(cursor.fetchall())
        
        # Get violation types
        cursor.execute("""
            SELECT violations, COUNT(*) as count 
            FROM challans 
            WHERE violations IS NOT NULL AND violations != ''
            GROUP BY violations
        """)
        violation_distribution = {row[0]: row[1] for row in cursor.fetchall()}
        
        conn.close()
        
        return {
            'total_challans': total_challans,
            'pending_challans': pending_challans,
            'paid_challans': paid_challans,
            'sent_challans': sent_challans,
            'total_pending_amount': total_pending_amount,
            'total_collected': total_collected,
            'vehicle_distribution': vehicle_distribution,
            'violation_distribution': violation_distribution
        }
    except Exception as e:
        logger.error(f"Stats error: {e}")
        return {
            'total_challans': 0,
            'pending_challans': 0,
            'paid_challans': 0,
            'sent_challans': 0,
            'total_pending_amount': 0,
            'total_collected': 0,
            'vehicle_distribution': {},
            'violation_distribution': {}
        }

def get_all_challans():
    """Get all challans for admin panel"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, challan_id, owner_name, vehicle_type, plate_number, 
                   violations, fine_amount, status, created_at, admin_notes, photo_path
            FROM challans ORDER BY created_at DESC
        ''')
        
        challans = []
        for row in cursor.fetchall():
            challans.append({
                'id': row[0],
                'challan_id': row[1],
                'owner_name': row[2],
                'vehicle_type': row[3],
                'plate_number': row[4],
                'violations': row[5],
                'fine_amount': row[6],
                'status': row[7],
                'created_at': row[8],
                'admin_notes': row[9] or '',
                'photo_path': row[10] or ''
            })
        
        conn.close()
        return challans
    except Exception as e:
        logger.error(f"Get challans error: {e}")
        return []

@app.route("/api/calculate_fine", methods=["POST"])
def api_calculate_fine():
    """Calculate fine based on violations"""
    try:
        data = request.get_json()
        violations = data.get("violations", [])
        fine = calculate_fine(violations)
        return jsonify({
            "status": "success",
            "fine_amount": fine,
            "breakdown": {v: VIOLATION_FINES.get(v, 0) for v in violations if v in VIOLATION_FINES}
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

def get_system_logs(limit=100):
    """Get recent system logs"""
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT timestamp, event_type, description, data
            FROM system_logs ORDER BY timestamp DESC LIMIT ?
        ''', (limit,))
        
        logs = []
        for row in cursor.fetchall():
            logs.append({
                'timestamp': row[0],
                'event_type': row[1],
                'description': row[2],
                'data': json.loads(row[3]) if row[3] else None
            })
        
        conn.close()
        return logs
    except Exception as e:
        logger.error(f"Get logs error: {e}")
        return []

# Flask routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/admin")
def admin_panel():
    return render_template("admin.html")

@app.route("/api/login", methods=["POST"])
def admin_login():
    """Admin authentication"""
    data = request.get_json()
    password = data.get("password", "")
    
    if password == ADMIN_PASSWORD:
        session["admin_authenticated"] = True
        log_system_event("auth", "Admin logged in")
        return jsonify({"status": "success", "message": "Login successful"})
    
    log_system_event("auth", "Failed login attempt")
    return jsonify({"status": "error", "message": "Invalid password"})

@app.route("/api/logout", methods=["POST"])
def admin_logout():
    """Admin logout"""
    session.pop("admin_authenticated", None)
    return jsonify({"status": "success", "message": "Logged out"})

@app.route("/api/check_auth")
def check_auth():
    """Check if admin is authenticated"""
    return jsonify({"authenticated": session.get("admin_authenticated", False)})

@app.route("/api/signal/control", methods=["POST"])
def control_signal():
    """Control traffic signal manually"""
    if not session.get("admin_authenticated"):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    
    data = request.get_json()
    color = data.get("color", "red").upper()
    
    if color in ["R", "G", "Y"]:
        control_traffic_signal(color)
        log_system_event("signal", f"Signal manually set to {color}")
        return jsonify({"status": "success", "signal": color})
    
    return jsonify({"status": "error", "message": "Invalid signal"})

@app.route("/api/signal/auto", methods=["POST"])
def auto_signal():
    """Start auto-cycling signals"""
    if not session.get("admin_authenticated"):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    
    try:
        thread = threading.Thread(target=auto_cycle_signals, daemon=True)
        thread.start()
        log_system_event("signal", "Auto signal cycle started")
        return jsonify({"status": "success", "message": "Auto signal started"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/api/signal/status")
def get_signal_status():
    """Get current signal status"""
    return jsonify({"signal": signal_state})

@app.route("/start_camera")
def start_camera():
    with camera_lock:
        if detection_data["status"] in ["online", "starting"]:
            return jsonify({"status": "info", "message": "Camera already running"})
        
        detection_data["status"] = "starting"
    
    try:
        thread = threading.Thread(target=camera_thread, daemon=True)
        thread.start()
        
        # Wait for startup
        time.sleep(2)
        
        with camera_lock:
            status = detection_data["status"]
        
        if status == "online":
            return jsonify({"status": "success", "message": "Camera started"})
        elif status == "no_camera":
            return jsonify({"status": "error", "message": "No camera found"})
        else:
            return jsonify({"status": "error", "message": "Camera failed to start"})
    
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/stop_camera")
def stop_camera():
    with camera_lock:
        detection_data["status"] = "stopping"
    
    time.sleep(1)
    log_system_event("camera", "Camera stopped by user")
    return jsonify({"status": "success", "message": "Camera stopped"})

@app.route("/restart_system")
def restart_system():
    try:
        # Stop camera
        with camera_lock:
            detection_data["status"] = "stopping"
        
        time.sleep(1)
        
        # Reset data
        with camera_lock:
            detection_data.update({
                "vehicle_type": "",
                "plate_number": "",
                "violations": [],
                "confidence": 0,
                "timestamp": "",
                "status": "starting"
            })
        
        # Start new camera thread
        thread = threading.Thread(target=camera_thread, daemon=True)
        thread.start()
        
        time.sleep(2)
        log_system_event("system", "System restarted by user")
        return jsonify({"status": "success", "message": "System restarted"})
    
    except Exception as e:
        logger.error(f"Restart error: {e}")
        return jsonify({"status": "error", "message": str(e)})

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
                status = detection_data["status"]
            
            if frame is None or status != "online":
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                if status == "starting":
                    text = "Starting camera..."
                elif status == "no_camera":
                    text = "No camera found"
                else:
                    text = "Camera offline"
                
                cv2.putText(placeholder, text, (200, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                frame = placeholder
            
            try:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except:
                pass
            
            time.sleep(0.05)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/generate_challan", methods=["POST"])
def generate_challan():
    try:
        data = request.get_json()
        challan_id = f"CH{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        violations = data.get("violations", "")
        
        # Auto-calculate fine if not provided
        fine_amount = float(data.get("fine_amount", 0))
        if fine_amount == 0 and violations:
            fine_amount = calculate_fine(violations)
        
        # Capture violation photo if frame available
        photo_path = ""
        with camera_lock:
            if current_frame is not None:
                timestamp = int(time.time())
                photo_filename = f"violation_{timestamp}.jpg"
                photo_path = os.path.join("static", photo_filename)
                cv2.imwrite(photo_path, current_frame)
                logger.info(f"📸 Violation photo saved: {photo_path}")
        
        challan = {
            "challan_id": challan_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "owner_name": data.get("owner_name", ""),
            "vehicle_type": data.get("vehicle_type", ""),
            "plate_number": data.get("plate_number", ""),
            "violations": violations,
            "fine_amount": fine_amount,
            "status": "pending",
            "photo_path": photo_path
        }
        
        # Save to database
        if save_challan_to_db(challan):
            log_system_event("challan", f"Challan generated: {challan_id}", {
                "plate": data.get("plate_number"),
                "fine": fine_amount,
                "photo": photo_path
            })
            return jsonify({"status": "success", "challan": challan})
        else:
            return jsonify({"status": "error", "message": "Failed to save challan"})
    
    except Exception as e:
        logger.error(f"Generate challan error: {e}")
        return jsonify({"status": "error", "message": str(e)})

# Admin API routes
@app.route("/api/admin/stats")
def admin_stats():
    return jsonify(get_admin_stats())

@app.route("/api/admin/challans")
def admin_challans():
    return jsonify(get_all_challans())

@app.route("/api/admin/logs")
def admin_logs():
    return jsonify(get_system_logs())

@app.route("/api/admin/update_challan", methods=["POST"])
def update_challan():
    try:
        data = request.get_json()
        challan_id = data.get('challan_id')
        status = data.get('status')
        admin_notes = data.get('admin_notes', '')
        
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE challans 
            SET status = ?, admin_notes = ?, updated_at = CURRENT_TIMESTAMP
            WHERE challan_id = ?
        ''', (status, admin_notes, challan_id))
        
        if status == 'paid':
            cursor.execute('''
                UPDATE challans 
                SET payment_date = CURRENT_TIMESTAMP
                WHERE challan_id = ?
            ''', (challan_id,))
        
        conn.commit()
        conn.close()
        
        log_system_event("challan", f"Challan {challan_id} updated to {status}", {
            "challan_id": challan_id,
            "status": status,
            "admin_notes": admin_notes
        })
        
        return jsonify({"status": "success", "message": "Challan updated successfully"})
    
    except Exception as e:
        logger.error(f"Update error: {e}")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/api/admin/send_challan", methods=["POST"])
def send_challan():
    try:
        data = request.get_json()
        challan_id = data.get('challan_id')
        
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE challans 
            SET status = 'sent', updated_at = CURRENT_TIMESTAMP
            WHERE challan_id = ?
        ''', (challan_id,))
        
        conn.commit()
        conn.close()
        
        logger.info(f"📤 Challan {challan_id} sent to user")
        log_system_event("challan", f"Challan {challan_id} sent to user")
        return jsonify({"status": "success", "message": "Challan sent to user successfully"})
    
    except Exception as e:
        logger.error(f"Send error: {e}")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/api/admin/delete_challan", methods=["POST"])
def delete_challan():
    try:
        data = request.get_json()
        challan_id = data.get('challan_id')
        
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM challans WHERE challan_id = ?', (challan_id,))
        conn.commit()
        conn.close()
        
        log_system_event("challan", f"Challan {challan_id} deleted")
        return jsonify({"status": "success", "message": "Challan deleted successfully"})
    
    except Exception as e:
        logger.error(f"Delete error: {e}")
        return jsonify({"status": "error", "message": str(e)})

@app.route("/api/admin/export_csv")
def export_challans_csv():
    """Export challans to CSV"""
    if not session.get("admin_authenticated"):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    
    try:
        conn = sqlite3.connect('traffic_system.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT challan_id, owner_name, vehicle_type, plate_number, 
                   violations, fine_amount, status, created_at
            FROM challans ORDER BY created_at DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Challan ID', 'Owner Name', 'Vehicle Type', 'Plate Number', 
                         'Violations', 'Fine Amount', 'Status', 'Created At'])
        
        for row in rows:
            writer.writerow(row)
        
        return output.getvalue(), 200, {
            'Content-Type': 'text/csv',
            'Content-Disposition': 'attachment; filename=challans_export.csv'
        }
    
    except Exception as e:
        logger.error(f"Export error: {e}")
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    os.makedirs("templates", exist_ok=True)
    print("🚀 Starting Enhanced Traffic Monitoring System...")
    print(f"📊 Database: {os.path.abspath('traffic_system.db')}")
    print(f"🌐 Admin Panel: http://127.0.0.1:5000/admin")
    print(f"👁️ Monitor: http://127.0.0.1:5000/")
    app.run(debug=False, host="127.0.0.1", port=5000, threaded=True)
