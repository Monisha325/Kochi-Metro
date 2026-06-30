import pytest
from fastapi import HTTPException

import auth


@pytest.fixture(autouse=True)
def clean_sessions():
    auth._sessions.clear()
    yield
    auth._sessions.clear()


def test_authenticate_valid_credentials():
    user = auth.authenticate("admin", "Admin123")
    assert user is not None
    assert user["role"] == "administrator"


def test_authenticate_wrong_password():
    assert auth.authenticate("admin", "wrong-password") is None


def test_authenticate_unknown_user():
    assert auth.authenticate("nobody", "whatever") is None


def test_authenticate_is_case_insensitive_on_username():
    assert auth.authenticate("ADMIN", "Admin123") is not None


def test_create_and_validate_session():
    user = auth.authenticate("occ", "Occ123")
    token = auth.create_session("occ", user)
    session = auth._get_session(token)
    assert session is not None
    assert session["role"] == "occsupervisor"


def test_destroy_session_invalidates_token():
    user = auth.authenticate("mechanic", "Mechanic123")
    token = auth.create_session("mechanic", user)
    auth.destroy_session(token)
    assert auth._get_session(token) is None


def test_get_current_user_rejects_missing_header():
    with pytest.raises(HTTPException) as exc_info:
        auth.get_current_user(authorization=None)
    assert exc_info.value.status_code == 401


def test_get_current_user_rejects_malformed_header():
    with pytest.raises(HTTPException):
        auth.get_current_user(authorization="not-a-bearer-token")


def test_get_current_user_rejects_unknown_token():
    with pytest.raises(HTTPException):
        auth.get_current_user(authorization="Bearer this-token-does-not-exist")


def test_get_current_user_accepts_valid_token():
    user = auth.authenticate("admin", "Admin123")
    token = auth.create_session("admin", user)
    session = auth.get_current_user(authorization=f"Bearer {token}")
    assert session["role"] == "administrator"


def test_every_demo_account_logs_in_with_its_own_password():
    accounts = {
        "admin": "Admin123", "mechanic": "Mechanic123", "maintenance": "Maintenance123",
        "operations": "Operations123", "station": "Station123", "cleaning": "Cleaning123",
        "telecom": "Telecom123", "signalling": "Signalling123", "rolling": "Rolling123",
        "branding": "Branding123", "shunting": "Shunting123", "occ": "Occ123",
    }
    for username, password in accounts.items():
        assert auth.authenticate(username, password) is not None
        assert auth.authenticate(username, password + "x") is None
