"""
Server-side auth for the KMRL induction planner.

Replaces the old frontend/login.html flow, which validated 11 role passwords
entirely in client-side JS (and displayed them on the page). Passwords below
are stored as salted PBKDF2-SHA256 hashes, never in plaintext, and every
state-changing/data-reading API route requires a valid session token.

Sessions are kept in memory and expire after SESSION_TTL. That's fine for a
single-process prototype; a real deployment would move this to a persistent
user store and a process-shared session backend.
"""
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Header, HTTPException

SESSION_TTL = timedelta(hours=12)

_USERS = {
    "admin": {"salt": "d2e89995fb3f7e5f02fdc9e52ef0d94d", "hash": "e46c461a1ae4e056bc83d4e49137b16a5f471c018477f07492c10cdc114357d7", "role": "administrator", "name": "Administrator", "dashboard": "dashboard.html"},
    "mechanic": {"salt": "fd269035a789c619219703e4f8a5c9fb", "hash": "54f28c0a2bca1d9dd3a684093b75aab963616c0635ddddfec212e75480b40eaa", "role": "trainmechanic", "name": "Train Mechanic", "dashboard": "mechanic_dashboard.html"},
    "maintenance": {"salt": "959726684260b28a3ad1fb9f9e2c8603", "hash": "a094cb966b9af2bc108c5a48ea94a61fa2e60ead019400abed407fb95f806915", "role": "maintenanceengineer", "name": "Maintenance Engineer", "dashboard": "maintenance_dashboard.html"},
    "operations": {"salt": "de5dcd129b62256c1ac0d6df7a7b2db4", "hash": "b45f7887f1231b346dd8ef34631ff4918f4d63a66996db25d2d00468511c9356", "role": "operationsmanager", "name": "Operations Manager", "dashboard": "operations_dashboard.html"},
    "station": {"salt": "26fa90f74417a4c30377822ae928a3cd", "hash": "6417c8080378f30eb40ea46a746259ae000589e505fb414082793abd59f68b0a", "role": "stationstaff", "name": "Station Staff", "dashboard": "station_dashboard.html"},
    "cleaning": {"salt": "d027d0589784a21c11184e4b89585f9d", "hash": "fa07372bbcf83a1eb022982ce8c00fd3b250edc5cd29142a0fae901c357941ca", "role": "cleaningteam", "name": "Cleaning Team", "dashboard": "cleaning_dashboard.html"},
    "telecom": {"salt": "b60894d63ae9dfca2cf736318f1bfd52", "hash": "12c269c99f4555612c792f35e942a19973594cf99665f7aee06cb3a6abee8eee", "role": "telecomengineer", "name": "Telecom Engineer", "dashboard": "telecom_dashboard.html"},
    "signalling": {"salt": "a20a8bd9f66cd5e4b6f2347f22487244", "hash": "43c3b227f927a89c0f5b1d080645f9b94095a5364db2ad6e071ac8cabe28196e", "role": "signallingengineer", "name": "Signalling Engineer", "dashboard": "signalling_dashboard.html"},
    "rolling": {"salt": "b7b904a6bb2e380a9d8f7c8547e660fa", "hash": "857781601faa06b4326296406c75ad862934a5a7a6e5fa0f9515bf0a343918ea", "role": "rollingstockengineer", "name": "Rolling Stock Engineer", "dashboard": "rolling_dashboard.html"},
    "branding": {"salt": "7260e9f418940e6c50a4e9a43c3ba419", "hash": "d4fe6ac06ca80b8d1fb24fe80e08a0bd5b4c450e5bbc65a51a9b5a6a783dbbda", "role": "brandingteam", "name": "Branding Team", "dashboard": "branding_dashboard.html"},
    "shunting": {"salt": "b706069be9a2b4334ef361a5a255cc05", "hash": "c03c000375fa32352e338440ecaa6f8369a162e79da14768ad64089523c3da14", "role": "shuntingteam", "name": "Shunting Team", "dashboard": "shunting_dashboard.html"},
    "occ": {"salt": "1e3e3e578bd1271e7d1b1ed6130cdf52", "hash": "682375cbba3d9d2f1ec21951140e3741fdade396d298a3e14f673c8c473af898", "role": "occsupervisor", "name": "OCC Supervisor", "dashboard": "occ_dashboard.html"},
}

_sessions: dict = {}


def _hash_password(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 100_000).hex()


def authenticate(username: str, password: str) -> Optional[dict]:
    user = _USERS.get(username.strip().lower())
    if not user:
        return None
    candidate = _hash_password(password, user["salt"])
    if not hmac.compare_digest(candidate, user["hash"]):
        return None
    return user


def create_session(username: str, user: dict) -> str:
    token = secrets.token_urlsafe(32)
    _sessions[token] = {
        "username": username,
        "role": user["role"],
        "name": user["name"],
        "expires": datetime.utcnow() + SESSION_TTL,
    }
    return token


def destroy_session(token: str) -> None:
    _sessions.pop(token, None)


def _get_session(token: str) -> Optional[dict]:
    session = _sessions.get(token)
    if not session:
        return None
    if datetime.utcnow() > session["expires"]:
        _sessions.pop(token, None)
        return None
    return session


def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    token = authorization[len("Bearer "):]
    session = _get_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Session expired or invalid, please log in again")
    return session
