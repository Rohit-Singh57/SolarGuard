"""Admin user management and disabled accounts, through the API with the real database.

Creates three temporary users (random addresses under example.test), makes one an admin directly
in the database, and removes all of them at the end.

Run from the backend folder:
    ..\\.venv\\Scripts\\python -m pytest tests/test_users.py -q
"""
import secrets

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.models import User
from app.models.enums import UserRole

API = settings.api_prefix


@pytest.fixture(scope="module")
def ctx():
    client, made = TestClient(app), {}

    def user(admin=False):
        email, pw = f"test-{secrets.token_hex(6)}@example.test", secrets.token_urlsafe(16)
        r = client.post(f"{API}/auth/register", json={"name": "User Test", "email": email, "password": pw})
        assert r.status_code == 201, r.text
        if admin:
            with SessionLocal() as db:
                db.scalar(select(User).where(User.email == email)).role = UserRole.ADMIN
                db.commit()
        made[email] = pw
        return {"email": email, "password": pw, "id": r.json()["user"]["id"],
                "h": {"Authorization": f"Bearer {r.json()['access_token']}"}}

    yield client, user(admin=True), user(admin=True), user()
    with SessionLocal() as db:
        db.execute(delete(User).where(User.email.in_(list(made))))
        db.commit()


def login(client, u):
    return client.post(f"{API}/auth/login", data={"username": u["email"], "password": u["password"]})


def test_only_admins_see_users(ctx):
    client, admin, _, inspector = ctx
    assert client.get(f"{API}/admin/users", headers=inspector["h"]).status_code == 403
    r = client.get(f"{API}/admin/users", headers=admin["h"])
    assert r.status_code == 200
    row = next(u for u in r.json() if u["id"] == inspector["id"])
    assert row["role"] == "user" and row["is_active"] is True and row["farms"] == 0


def test_role_change_and_self_protection(ctx):
    client, admin, _, inspector = ctx
    url = f"{API}/admin/users/{inspector['id']}"
    assert client.patch(url, json={"role": "admin"}, headers=admin["h"]).json()["role"] == "admin"
    assert client.get(f"{API}/admin/users", headers=inspector["h"]).status_code == 200     # now an admin
    assert client.patch(url, json={"role": "user"}, headers=admin["h"]).json()["role"] == "user"
    assert client.get(f"{API}/admin/users", headers=inspector["h"]).status_code == 403
    r = client.patch(f"{API}/admin/users/{admin['id']}", json={"role": "user"}, headers=admin["h"])
    assert r.status_code == 400                                                           # not your own account
    assert client.patch(url, json={"role": "owner"}, headers=admin["h"]).status_code == 422


def test_disable_blocks_login_and_old_token(ctx):
    client, admin, _, inspector = ctx
    url = f"{API}/admin/users/{inspector['id']}"
    assert client.patch(url, json={"is_active": False}, headers=admin["h"]).json()["is_active"] is False
    assert login(client, inspector).status_code == 403
    assert client.get(f"{API}/auth/me", headers=inspector["h"]).status_code == 401       # old token stops working
    assert client.patch(url, json={"is_active": True}, headers=admin["h"]).status_code == 200
    assert login(client, inspector).status_code == 200


def test_another_admin_can_be_disabled(ctx):
    client, admin, admin2, _ = ctx
    url = f"{API}/admin/users/{admin2['id']}"
    assert client.patch(url, json={"is_active": False}, headers=admin["h"]).status_code == 200
    assert client.get(f"{API}/admin/users", headers=admin2["h"]).status_code == 401
    assert client.patch(url, json={"is_active": True}, headers=admin["h"]).status_code == 200
