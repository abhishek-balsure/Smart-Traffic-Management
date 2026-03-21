# Smart Traffic Management System

🚦 **Pune Police Traffic Monitoring & E-Challan System**

> ⚠️ **Project Status: INCOMPLETE** - This project is a work in progress and requires further development.

## Overview

An AI-powered traffic monitoring system that uses computer vision to detect traffic violations, recognize vehicle license plates, and generate electronic challans (e-challans) automatically.

## Features

### Implemented ✅
- [x] Real-time camera feed with vehicle detection (YOLOv8)
- [x] License plate recognition (EasyOCR) with Indian plate preprocessing
- [x] E-Challan generation and database storage (SQLite)
- [x] Admin dashboard with statistics and charts (Chart.js)
- [x] Auto fine calculation based on violation type
- [x] Violation photo capture
- [x] CSV export for challans
- [x] Admin authentication
- [x] Traffic signal control (Arduino integration)
- [x] Mobile responsive UI
- [x] System logging

### TODO / Incomplete 🔧
- [ ] Custom helmet detection model training
- [ ] Better speed detection accuracy
- [ ] Real SMS/Email notification integration
- [ ] Multi-camera support
- [ ] Vehicle tracking across frames
- [ ] PDF report generation
- [ ] User authentication (for citizens to view challans)
- [ ] Payment gateway integration
- [ ] Real-time ANPR (Automatic Number Plate Recognition)
- [ ] Traffic light violation detection
- [ ] Parking violation detection

## Tech Stack

- **Backend**: Flask (Python)
- **AI/ML**: YOLOv8, EasyOCR
- **Database**: SQLite
- **Frontend**: HTML5, CSS3, JavaScript
- **Charts**: Chart.js
- **Hardware**: Arduino (optional)

## Installation

### Prerequisites
- Python 3.8+
- Webcam or IP Camera
- Arduino (optional, for traffic signal control)

### Setup

```bash
# Clone the repository
git clone https://github.com/abhishek-balsure/Smart-Traffic-Management.git
cd Smart-Traffic-Management

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

### Dependencies
```
flask
opencv-python
ultralytics
easyocr
numpy<2
pyserial
```

## Usage

1. **Start the application**: `python app.py`
2. **Open browser**: Go to `http://127.0.0.1:5000/`
3. **Admin Panel**: Go to `http://127.0.0.1:5000/admin`
   - Default password: `hackathon2026`

### Main Dashboard
- Start/stop camera
- View real-time detection
- Search vehicles by plate number
- Generate e-challans

### Admin Panel
- View challan statistics
- Manage challans (edit, delete, send)
- Export to CSV
- View system logs
- Control traffic signals

## Fine Structure

| Violation | Fine (₹) |
|-----------|----------|
| No Helmet | 500 |
| Over Speeding | 1000 |
| Red Light Jump | 1000 |
| Using Mobile | 1000 |
| Triple Riding | 500 |
| Wrong Lane Driving | 500 |
| No Seatbelt | 200 |
| Illegal Parking | 200 |

## Project Structure

```
Smart-Traffic-Management/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── yolov8n.pt         # YOLO model weights
├── traffic_system.db  # SQLite database
├── templates/
│   ├── index.html     # Main monitoring page
│   └── admin.html     # Admin dashboard
├── static/
│   └── vehicle_database.json  # Sample vehicle data
└── dataset/           # Sample images
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main monitoring page |
| `/admin` | GET | Admin dashboard |
| `/start_camera` | GET | Start camera feed |
| `/stop_camera` | GET | Stop camera feed |
| `/get_details` | GET | Get detection data |
| `/generate_challan` | POST | Create new challan |
| `/api/admin/stats` | GET | Dashboard statistics |
| `/api/admin/challans` | GET | Get all challans |
| `/api/admin/export_csv` | GET | Export challans CSV |
| `/api/login` | POST | Admin login |
| `/api/signal/control` | POST | Control traffic signal |

## Known Issues

- NumPy version compatibility (use `numpy<2`)
- EasyOCR may be slow on first run (model download)
- YOLO model needs GPU for better performance
- No real-time database sync

## Future Enhancements

1. **ML Improvements**
   - Train custom helmet/seatbelt detection model
   - Better OCR accuracy for blurry plates
   - Vehicle re-identification

2. **Features**
   - WhatsApp bot for challan notifications
   - Payment integration (Razorpay/UPI)
   - Mobile app
   - Government database integration (parivahan.gov.in)

3. **Hardware**
   - Raspberry Pi deployment
   - Solar-powered road unit
   - LED display boards

## Contributors

- [Abhishek Balsure](https://github.com/abhishek-balsure)

## License

MIT License - Hackathon Project

## Acknowledgments

- YOLOv8 by Ultralytics
- EasyOCR by JaidedAI
- Pune Police Traffic Department
