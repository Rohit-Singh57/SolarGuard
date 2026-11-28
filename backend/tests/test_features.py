"""Task status, feedback + admin review, history / compare, reports and model metrics.

Uses the same temporary users and clean-up as test_roundtrip.py (real pipeline, real database).
Set SOLARGUARD_TEST_KEEP=<folder> to keep a copy of the generated report files for a look.
"""
import io
import os
import zipfile
from pathlib import Path

from sqlalchemy import select

from app.database import SessionLocal
from app.models import User
from app.models.enums import UserRole
from tests.test_roundtrip import API, DMPV, SCENE, ctx, pytestmark, upload  # noqa: F401  (ctx is a fixture)


def test_features(ctx):  # noqa: F811
    client, auth, other = ctx
    rgb, thermal = DMPV / "images_vis" / f"{SCENE}.jpg", DMPV / "images_ir" / f"{SCENE}.jpg"
    farm_id = client.post(f"{API}/farms", headers=auth, json={"name": "Feature farm", "location": "Test site"}).json()["id"]
    first = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal).json()["id"]
    second = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal).json()["id"]
    ranked = client.get(f"{API}/inspections/{second}/priority", headers=auth).json()["ranked"]
    panel = ranked[0]

    # ---- maintenance task
    r = client.patch(f"{API}/panels/{panel['id']}/task", headers=auth, json={"status": "scheduled", "assigned_to": "Team A"})
    assert r.status_code == 200 and r.json()["status"] == "scheduled"
    assert client.patch(f"{API}/panels/{panel['id']}/task", headers=auth, json={"status": "done"}).status_code == 422
    assert client.patch(f"{API}/panels/{panel['id']}/task", headers=other, json={"status": "open"}).status_code == 404
    assert client.get(f"{API}/panels/{panel['id']}", headers=auth).json()["task"]["assigned_to"] == "Team A"

    # ---- feedback
    same = client.post(f"{API}/panels/{panel['id']}/feedback", headers=auth, json={"corrected_class": panel["predicted_class"]})
    assert same.status_code == 422
    fb = client.post(f"{API}/panels/{panel['id']}/feedback", headers=auth,
                     json={"corrected_class": "normal", "comment": "Looked fine on site"})
    assert fb.status_code == 201 and fb.json()["status"] == "pending"
    fb2 = client.post(f"{API}/panels/{ranked[-1]['id']}/feedback", headers=auth, json={"not_a_panel": True})
    assert fb2.status_code == 201
    # the prediction itself is untouched
    assert client.get(f"{API}/panels/{panel['id']}", headers=auth).json()["predicted_class"] == panel["predicted_class"]

    # ---- admin review
    assert client.get(f"{API}/admin/feedback", headers=auth).status_code == 403
    with SessionLocal() as db:           # promote the SECOND test user (what app.make_admin does)
        me = client.get(f"{API}/auth/me", headers=other).json()
        db.scalar(select(User).where(User.id == me["id"])).role = UserRole.ADMIN
        db.commit()
    pending = client.get(f"{API}/admin/feedback", headers=other, params={"status_filter": "pending"}).json()
    mine = {f["id"] for f in pending} & {fb.json()["id"], fb2.json()["id"]}
    assert len(mine) == 2
    assert client.patch(f"{API}/admin/feedback/{fb.json()['id']}", headers=other, json={"status": "approved"}).json()["status"] == "approved"
    assert client.patch(f"{API}/admin/feedback/{fb2.json()['id']}", headers=other, json={"status": "rejected"}).json()["status"] == "rejected"
    stats = client.get(f"{API}/admin/feedback/stats", headers=other).json()
    assert stats["by_status"].get("approved", 0) >= 1 and stats["confused_pairs"]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"{API}/admin/feedback/export", headers=other).content))
    names = z.namelist()
    assert "labels.csv" in names and any(n.startswith("images/normal/") for n in names)
    assert f"fb{fb2.json()['id']}_" not in " ".join(names)                    # rejected feedback is not exported

    # ---- history and comparison
    hist = client.get(f"{API}/farms/{farm_id}/history", headers=auth).json()
    assert [i["id"] for i in hist["inspections"]] == [first, second]
    cmp_ = client.get(f"{API}/farms/{farm_id}/compare", headers=auth, params={"a": second, "b": first}).json()
    assert cmp_["a"] == first and cmp_["warning"] is None and cmp_["changes"] == []
    assert cmp_["counts"]["unchanged"] == cmp_["matched_panels"] > 10
    assert client.get(f"{API}/farms/{farm_id}/compare", headers=auth, params={"a": first, "b": first}).status_code == 400
    ph = client.get(f"{API}/panels/{panel['id']}/history", headers=auth).json()
    assert len(ph) == 2 and ph[-1]["is_current"]

    # ---- reports
    keep = os.environ.get("SOLARGUARD_TEST_KEEP")
    magic = {"pdf": b"%PDF", "zip": b"PK", "json": b"{", "csv": b"\xef\xbb\xbfpanel"}
    for fmt in ("pdf", "csv", "json", "zip"):
        r = client.post(f"{API}/inspections/{second}/reports", headers=auth, params={"format": fmt})
        assert r.status_code == 201, r.text
        d = client.get(r.json()["download_url"], headers=auth)
        assert d.status_code == 200 and d.content.startswith(magic[fmt]), fmt
        assert client.get(r.json()["download_url"], headers={}).status_code == 401
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            (Path(keep) / f"report.{fmt}").write_bytes(d.content)
        if fmt == "zip":
            inside = zipfile.ZipFile(io.BytesIO(d.content)).namelist()
            assert {"report.pdf", "panels.csv", "result.json", "annotated_rgb.jpg"} <= set(inside)
    assert len(client.get(f"{API}/inspections/{second}/reports", headers=auth).json()) == 4

    # ---- model information
    m = client.get(f"{API}/models/metrics", headers=auth).json()
    assert m["in_use"]["fusion"] and "fusion" in m["whole_scene_test"]["models"]
