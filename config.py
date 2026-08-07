"""
Smart Traffic Management System - Configuration
================================================
Environment-based configuration with secure defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Base configuration."""

    # Security
    SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(32).hex()
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Rate limiting
    LOGIN_RATE_LIMIT = int(os.environ.get("LOGIN_RATE_LIMIT", "5"))
    LOGIN_RATE_WINDOW = int(os.environ.get("LOGIN_RATE_WINDOW", "60"))

    # Application
    DEMO_MODE = os.environ.get("DEMO_MODE", "true").lower() == "true"
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5000"))
    DEBUG = os.environ.get("DEBUG", "false").lower() == "true"

    # Database
    DATABASE_PATH = os.environ.get("DATABASE_PATH", "traffic_system.db")

    # File uploads
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max
    UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "static")

    # Demo images
    DEMO_IMAGES = [
        "dataset/traffic1.jpg",
        "dataset/traffic 2.jpg",
        "dataset/traffic 3.jpg",
        "dataset/no_helmet.jpg",
        "dataset/red_traffic_light.jpg",
        "dataset/wrong_side.jpg",
    ]

    # Violation fines (in INR)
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

    # Detection thresholds
    MIN_OCR_CONFIDENCE = float(os.environ.get("MIN_OCR_CONFIDENCE", "0.5"))
    MIN_ROI_AREA = int(os.environ.get("MIN_ROI_AREA", "500"))
    SPEED_LIMIT = int(os.environ.get("SPEED_LIMIT", "50"))
    DEMO_SPEED = int(os.environ.get("DEMO_SPEED", "30"))


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    SESSION_COOKIE_SECURE = True


class TestingConfig(Config):
    """Testing configuration."""
    TESTING = True
    DATABASE_PATH = ":memory:"


config_by_name = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config():
    """Get configuration based on environment."""
    env = os.environ.get("FLASK_ENV", "development")
    return config_by_name.get(env, DevelopmentConfig)
