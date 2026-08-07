# Smart Traffic Management System

🚦 **Pune Police Traffic Monitoring & E-Challan System**

> ⚠️ **Project Status: INCOMPLETE** - Learning project, requires further development.

## Overview

An AI-powered traffic monitoring system using computer vision to detect violations, recognize license plates, and generate e-challans.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

- **Monitor**: http://127.0.0.1:5000/
- **Admin**: http://127.0.0.1:5000/admin (set via `ADMIN_PASSWORD` env var, default: `hackathon2026`)

## Features

### Implemented ✅
- [x] **Demo Mode** - Works without camera (uses sample images)
- [x] YOLOv8 vehicle detection
- [x] EasyOCR license plate recognition with ROI extraction
- [x] Vehicle tracking (simple)
- [x] E-Challan generation (SQLite)
- [x] Admin dashboard with Chart.js
- [x] Auto fine calculation
- [x] Violation photo capture
- [x] CSV export
- [x] Mobile responsive UI

### TODO 🔧
- Custom helmet detection model
- Better speed detection
- SMS/Email integration
- Multi-camera support
- PDF reports
- Payment gateway

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Flask (Python) |
| AI/ML | YOLOv8, EasyOCR |
| Database | SQLite |
| Frontend | HTML5, CSS3, JS |
| Charts | Chart.js |

## Learning Topics

This project teaches:

### 1. OpenCV Image Processing
- Grayscale conversion
- Contrast enhancement (CLAHE)
- Edge detection
- Contour finding
- Region of Interest (ROI) extraction
- Drawing on frames

### 2. YOLO Object Detection
- Pre-trained models
- Bounding boxes
- Confidence scores
- Class detection (car, motorcycle, etc.)

### 3. OCR with EasyOCR
- Text recognition
- Image preprocessing
- Confidence scoring
- Text cleaning/validation

### 4. Vehicle Tracking
- Position tracking
- History management
- Speed calculation basics

### 5. Flask Web Development
- REST API design
- Route handling
- JSON responses
- Template rendering
- Session management

### 6. SQLite Database
- Table creation
- CRUD operations
- Query optimization

## Fine Structure

| Violation | Fine (₹) |
|-----------|----------|
| No Helmet | 500 |
| Over Speeding | 1000 |
| Red Light | 1000 |
| Triple Riding | 500 |
| Wrong Lane | 500 |
| Using Mobile | 1000 |

## Project Structure

```
Smart-Traffic-Management/
├── app.py              # Main application (modular)
├── requirements.txt
├── yolov8n.pt         # YOLO model
├── traffic_system.db   # SQLite
├── templates/
│   ├── index.html     # Monitor page
│   └── admin.html     # Dashboard
├── static/
│   └── vehicle_database.json
└── dataset/           # Sample images
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/start_camera` | GET | Start demo/camera |
| `/stop_camera` | GET | Stop processing |
| `/get_details` | GET | Get detection data |
| `/generate_challan` | POST | Create challan |
| `/restart_system` | GET | Restart processing |
| `/video_feed` | GET | MJPEG stream |
| `/api/calculate_fine` | POST | Auto-calculate fine |
| `/api/signal/control` | POST | Set traffic signal (G/Y/R) |
| `/api/signal/status` | GET | Get signal status |
| `/api/admin/stats` | GET | Dashboard statistics |
| `/api/admin/challans` | GET | All challan records |
| `/api/admin/logs` | GET | System logs |
| `/api/admin/send_challan` | POST | Mark challan as sent |
| `/api/admin/delete_challan` | POST | Delete a challan |
| `/api/admin/update_challan` | POST | Update challan status/notes |
| `/api/admin/export_csv` | GET | Export challans as CSV |
| `/api/login` | POST | Admin login |
| `/api/logout` | POST | Admin logout |
| `/api/check_auth` | GET | Check auth status |

## Demo Mode

Set `DEMO_MODE = True` in `app.py` to use sample images instead of camera.

Sample images in `dataset/`:
- `traffic1.jpg`
- `traffic 2.jpg`
- `traffic 3.jpg`
- `no_helmet.jpg`
- `red_traffic_light.jpg`
- `wrong_side.jpg`

## Key Functions (Learn These!)

| Function | Topic |
|----------|-------|
| `preprocess_image()` | OpenCV basics |
| `detect_roi()` | Contour detection |
| `detect_vehicles()` | YOLO detection |
| `detect_plate()` | OCR pipeline |
| `draw_detection()` | OpenCV drawing |
| `VehicleTracker` | Tracking class |

## Dependencies

```
flask
opencv-python
ultralytics
easyocr
numpy<2
```

## Known Issues

- NumPy version: use `numpy<2`
- EasyOCR slow on first run
- YOLO better with GPU

## Contributors

- [Abhishek Balsure](https://github.com/abhishek-balsure)

## License

MIT License
