"""Dashboard task list (/tasks): latest inspection only, level filter, resolved tasks hidden,
other users' farms hidden. Real pipeline and database, same temporary users and clean-up as
test_roundtrip.py."""
from tests.test_roundtrip import API, DMPV, SCENE, ctx, pytestmark, upload  # noqa: F401  (ctx is a fixture)

ALL = "healthy,low,medium,high,critical,unknown"


def test_tasks(ctx):  # noqa: F811
    client, auth, other = ctx
    rgb, thermal = DMPV / "images_vis" / f"{SCENE}.jpg", DMPV / "images_ir" / f"{SCENE}.jpg"
    farm_id = client.post(f"{API}/farms", headers=auth, json={"name": "Task farm"}).json()["id"]
    first = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal).json()["id"]
    second = upload(client, auth, farm_id, "fusion", rgb=rgb, thermal=thermal).json()["id"]

    r = client.get(f"{API}/tasks", headers=auth, params={"levels": ALL, "limit": 100})
    assert r.status_code == 200, r.text
    body = r.json()
    mine = [t for t in body["tasks"] if t["farm_id"] == farm_id]
    # a task for every panel that is faulty or unknown, from the latest inspection only
    panels = client.get(f"{API}/inspections/{second}", headers=auth).json()["panels"]
    expected = {p["id"] for p in panels if p["predicted_class"] != "normal"}
    assert {t["panel_id"] for t in mine} == expected
    assert all(t["inspection_id"] == second for t in mine) and first != second
    # highest priority first; counts cover every level
    pri = [t["priority_score"] for t in body["tasks"]]
    assert pri == sorted(pri, reverse=True)
    assert set(body["counts"]) == set(ALL.split(","))

    if mine:
        # level filter
        level = mine[0]["severity_level"]
        only = client.get(f"{API}/tasks", headers=auth, params={"levels": level, "limit": 100}).json()
        assert only["levels"] == [level] and all(t["severity_level"] == level for t in only["tasks"])
        # a resolved task disappears
        pid = mine[0]["panel_id"]
        assert client.patch(f"{API}/panels/{pid}/task", headers=auth, json={"status": "resolved"}).status_code == 200
        after = client.get(f"{API}/tasks", headers=auth, params={"levels": ALL, "limit": 100}).json()
        assert pid not in {t["panel_id"] for t in after["tasks"]}
        assert after["counts"][level] == body["counts"][level] - 1

    # another user sees nothing of this farm
    theirs = client.get(f"{API}/tasks", headers=other, params={"levels": ALL, "limit": 100}).json()
    assert all(t["farm_id"] != farm_id for t in theirs["tasks"])
    # unknown level names fall back to the default
    assert client.get(f"{API}/tasks", headers=auth, params={"levels": "nonsense"}).json()["levels"] == ["critical", "high"]
