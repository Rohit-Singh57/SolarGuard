"""Upload-to-result round trip through the API, with the real pipeline and the real database.

Creates two temporary users (random addresses under example.test) and removes everything it
created at the end. Skipped if the DM-PV sample scenes are not on this machine.

Run from the backend folder:
    ..\\.venv\\Scripts\\python -m pytest tests/test_roundtrip.py -q
"""
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import ROOT_DIR, settings
from app.database import SessionLocal
from app.main import app
from app.models import Farm, User

DMPV = ROOT_DIR / "ml" / "data" / "raw" / "local" / "dm_pv"
SCENE = "000288"            # test-split scene with labelled hotspots and shading
pytestmark = pytest.mark.skipif(not (DMPV / "images_vis" / f"{SCENE}.jpg").exists(), reason="DM-PV not available")
API = settings.api_prefix


@pytest.fixture(scope="module")
def ctx():
    client, made = TestClient(app), []

    def user():
        email = f"test-{secrets.token_hex(6)}@example.test"
        r = client.post(f"{API}/auth/register", json={"name": "Round Trip", "email": email, "password": secrets.token_urlsafe(16)})
        assert r.status_code == 201, r.text
        made.append(email)
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    yield client, user(), user()
    with SessionLocal() as db:           # clean up: farms (cascades to inspections, panels, files), then users
        from app.services.inspection_runner import remove_files
        for u in db.scalars(select(User).where(User.email.in_(made))).all():
            for farm in db.scalars(select(Farm).where(Farm.owner_id == u.id)).all():
                for insp in farm.inspections:
                    remove_files(insp)
                db.delete(farm)
            db.flush()
            db.delete(u)
        db.commit()


def upload(client, auth, farm_id, mode, **files):
    data = {k: (p.name, p.read_bytes(), "image/jpeg") for k, p in files.items()}
    return client.post(f"{API}/inspections", headers=auth, data={"farm_id": farm_id, "mode": mode}, files=data)


def test_round_trip(ctx):
    client, auth, other = ctx
    rgb, thermal = DMPV / "images_vis" / f"{SCENE}.jpg", DMPV / "images_ir" / f"{SCENE}.jpg"

    assert client.get(f"{API}/farms").status_code == 401                       # no token
    assert client.get(f"{API}/auth/me", headers=auth).json()["name"] == "Round Trip"
    farm = client.post(f"{API}/farms", headers=auth, json={"name": "Test farm", "panel_type": 60})
    assert farm.status_code == 201, farm.text
    farm_id = farm.json()["id"]
    assert client.get(f"{API}/farms/{farm_id}", headers=other).status_code == 404   # someone else's farm

    # missing image for the mode
    assert upload(client, auth, farm_id, "fusion", rgb=rgb).status_code == 400

    # fusion inspection: the background job runs before TestClient returns
    r = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal)
    assert r.status_code == 202, r.text
    iid = r.json()["id"]
    st = client.get(f"{API}/inspections/{iid}/status", headers=auth).json()
    assert st["status"] == "done", st
    assert client.get(f"{API}/inspections/{iid}", headers=other).status_code == 404

    res = client.get(f"{API}/inspections/{iid}", headers=auth).json()
    assert res["total_panels"] == len(res["panels"]) > 10
    assert res["class_counts"].get("hotspot", 0) >= 1                           # the scene has labelled hotspots
    assert {im["modality"] for im in res["images"]} == {"rgb", "thermal"}
    assert client.get(res["images"][0]["annotated_url"]).status_code == 200     # stored file is served

    amap = client.get(f"{API}/inspections/{iid}/map", headers=auth).json()
    assert len(amap["panels"]) == res["total_panels"] and len(amap["panels"][0]["quad"]) == 4

    pr = client.get(f"{API}/inspections/{iid}/priority", headers=auth).json()
    scores = [p["priority_score"] for p in pr["ranked"]]
    assert scores == sorted(scores, reverse=True) and scores

    panel = client.get(f"{API}/panels/{pr['ranked'][0]['id']}", headers=auth).json()
    assert abs(sum(panel["probabilities"].values()) - 1) < 0.01
    assert panel["fusion_alpha"] and panel["affected_cells"] is not None
    for key in ("crop_rgb", "crop_thermal", "gradcam_rgb", "gradcam_thermal", "cells"):
        assert client.get(panel["images"][key]).status_code == 200, key
    assert client.get(f"{API}/panels/{panel['id']}", headers=other).status_code == 404

    # same scene again: every fault is now "persistent" (trend same) and gets the bonus
    r2 = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal)
    pr2 = client.get(f"{API}/inspections/{r2.json()['id']}/priority", headers=auth).json()
    first, second = {p["panel_code"]: p for p in pr["ranked"]}, {p["panel_code"]: p for p in pr2["ranked"]}
    assert first.keys() == second.keys()
    assert all(p["trend"] == "same" and p["priority_score"] >= first[c]["priority_score"] for c, p in second.items())

    # an RGB photo sent as thermal is rejected with a clear message
    bad = upload(client, auth, farm_id, "thermal", thermal=rgb)
    st = client.get(f"{API}/inspections/{bad.json()['id']}/status", headers=auth).json()
    assert st["status"] == "failed" and "RGB" in st["error"]

    assert len(client.get(f"{API}/farms/{farm_id}/inspections", headers=auth).json()) == 3
    assert client.delete(f"{API}/farms/{farm_id}", headers=auth).status_code == 204
    assert client.get(f"{API}/inspections/{iid}", headers=auth).status_code == 404
