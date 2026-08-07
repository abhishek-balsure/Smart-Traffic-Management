"""
Smart Traffic Management System - Authentication & Security
===========================================================
Security utilities: auth decorators, rate limiting, CSRF, input validation.
"""

import time
import secrets
import hashlib
import re
from functools import wraps
from collections import defaultdict
from flask import session, request, jsonify, abort, g


# ============================================================
# RATE LIMITING
# ============================================================

class RateLimiter:
    """Simple in-memory rate limiter."""

    def __init__(self):
        self._requests = defaultdict(list)

    def is_rate_limited(self, key: str, max_requests: int, window_seconds: int) -> bool:
        """Check if a key has exceeded the rate limit."""
        now = time.time()
        cutoff = now - window_seconds

        self._requests[key] = [t for t in self._requests[key] if t > cutoff]

        if len(self._requests[key]) >= max_requests:
            return True

        self._requests[key].append(now)
        return False

    def get_remaining(self, key: str, max_requests: int, window_seconds: int) -> int:
        """Get remaining requests for a key."""
        now = time.time()
        cutoff = now - window_seconds
        self._requests[key] = [t for t in self._requests[key] if t > cutoff]
        return max(0, max_requests - len(self._requests[key]))


limiter = RateLimiter()


# ============================================================
# CSRF PROTECTION
# ============================================================

def generate_csrf_token() -> str:
    """Generate a CSRF token and store it in the session."""
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(32)
    return session["_csrf_token"]


def validate_csrf_token() -> bool:
    """Validate the CSRF token from the request."""
    token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
    if not token or token != session.get("_csrf_token"):
        return False
    return True


def csrf_protect(f):
    """Decorator to protect endpoints with CSRF validation."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            if not validate_csrf_token():
                return jsonify({"status": "error", "message": "Invalid CSRF token"}), 403
        return f(*args, **kwargs)
    return decorated_function


# ============================================================
# AUTHENTICATION
# ============================================================

def login_required(f):
    """Decorator to require admin authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("admin_authenticated"):
            return jsonify({"status": "error", "message": "Authentication required"}), 401
        return f(*args, **kwargs)
    return decorated_function


def check_rate_limit(max_requests: int = None, window_seconds: int = None):
    """Decorator to check rate limiting on login attempts."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            from config import get_config
            config = get_config()

            max_req = max_requests or config.LOGIN_RATE_LIMIT
            window = window_seconds or config.LOGIN_RATE_WINDOW

            key = f"login:{request.remote_addr}"
            if limiter.is_rate_limited(key, max_req, window):
                remaining = limiter.get_remaining(key, max_req, window)
                return jsonify({
                    "status": "error",
                    "message": "Too many login attempts. Please try again later.",
                    "retry_after": window
                }), 429
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ============================================================
# INPUT VALIDATION
# ============================================================

class InputValidator:
    """Input validation utilities."""

    PLATE_PATTERN = re.compile(r'^[A-Z0-9]{4,12}$')
    NAME_PATTERN = re.compile(r'^[a-zA-Z\s\-\'\.]{1,100}$')
    CHALLAN_ID_PATTERN = re.compile(r'^CH\d{14}$')

    @staticmethod
    def validate_plate(plate: str) -> tuple[bool, str]:
        """Validate license plate format."""
        if not plate:
            return True, ""  # Empty is ok (optional field)
        plate = plate.upper().strip()
        if not InputValidator.PLATE_PATTERN.match(plate):
            return False, "Invalid plate format (4-12 alphanumeric characters)"
        return True, plate

    @staticmethod
    def validate_name(name: str) -> tuple[bool, str]:
        """Validate owner name."""
        if not name:
            return True, ""
        name = name.strip()
        if not InputValidator.NAME_PATTERN.match(name):
            return False, "Invalid name format"
        return True, name

    @staticmethod
    def validate_challan_id(challan_id: str) -> tuple[bool, str]:
        """Validate challan ID format."""
        if not challan_id:
            return False, "Challan ID is required"
        if not InputValidator.CHALLAN_ID_PATTERN.match(challan_id):
            return False, "Invalid challan ID format"
        return True, challan_id

    @staticmethod
    def validate_fine_amount(amount) -> tuple[bool, str]:
        """Validate fine amount."""
        try:
            amount = float(amount)
            if amount < 0 or amount > 100000:
                return False, "Fine amount must be between 0 and 100000"
            return True, amount
        except (TypeError, ValueError):
            return False, "Invalid fine amount"

    @staticmethod
    def validate_violations(violations) -> tuple[bool, list]:
        """Validate violations list."""
        if isinstance(violations, str):
            violations = [v.strip() for v in violations.split(",") if v.strip()]
        elif not isinstance(violations, list):
            return False, []

        valid_violations = []
        allowed = {"No Helmet", "Over Speeding", "Red Light", "Signal Jump",
                    "Triple Riding", "Wrong Lane", "Using Mobile", "No Seatbelt",
                    "Check Helmet", "Invalid Plate"}
        for v in violations:
            v = v.strip()
            if v and v in allowed:
                valid_violations.append(v)
        return True, valid_violations

    @staticmethod
    def sanitize_string(value: str, max_length: int = 500) -> str:
        """Sanitize a string input."""
        if not isinstance(value, str):
            return ""
        value = value.strip()[:max_length]
        # Remove potentially dangerous characters
        value = re.sub(r'[<>"\';]', '', value)
        return value

    @staticmethod
    def validate_signal_color(color: str) -> tuple[bool, str]:
        """Validate traffic signal color."""
        if color not in ("G", "Y", "R"):
            return False, "Invalid signal color (must be G, Y, or R)"
        return True, color


validator = InputValidator()


# ============================================================
# SECURITY HEADERS
# ============================================================

def security_headers():
    """Add security headers to responses."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            response = f(*args, **kwargs)
            if hasattr(response, 'headers'):
                response.headers['X-Content-Type-Options'] = 'nosniff'
                response.headers['X-Frame-Options'] = 'SAMEORIGIN'
                response.headers['X-XSS-Protection'] = '1; mode=block'
                response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
            return response
        return decorated_function
    return decorator


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_client_ip() -> str:
    """Get the client's IP address."""
    if request.headers.get("X-Forwarded-For"):
        return request.headers["X-Forwarded-For"].split(",")[0].strip()
    return request.remote_addr or "unknown"


def log_security_event(event_type: str, description: str, ip: str = None):
    """Log a security-related event."""
    import logging
    logger = logging.getLogger("security")
    ip = ip or get_client_ip()
    logger.warning(f"[SECURITY] {event_type}: {description} (IP: {ip})")
