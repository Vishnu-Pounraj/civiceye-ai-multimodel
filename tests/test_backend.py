import io

from PIL import Image

from app.ai_pipeline.fusion_engine import fuse_modalities
from app.ai_pipeline.severity_engine import compute_severity_and_priority
from app.services.geo_service import haversine_meters


def _login(client, email: str, password: str) -> str:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (120, 90), color=(90, 90, 90))
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_fusion_and_severity_units():
    fusion = fuse_modalities(
        image_result={
            "present": True,
            "top_category": "pothole",
            "confidence": 0.9,
            "class_scores": {"pothole": 0.9},
        },
        text_result={
            "present": True,
            "top_category": "pothole",
            "confidence": 0.75,
            "class_scores": {"pothole": 0.75},
        },
    )
    assert fusion["category"] == "pothole"
    assert fusion["modality_conflict"] is False
    assert fusion["confidence"] > 0.8

    score, priority, breakdown = compute_severity_and_priority(
        category="drainage_issue",
        fused_confidence=0.85,
        visual_area_ratio=0.35,
        detection_count=2,
        nlp_urgency_score=0.75,
        report_count=3,
    )
    assert score >= 75.0
    assert priority == "critical"
    assert breakdown["components"]["duplicate_boost"]["score"] == 10.0

    # Haversine sanity check (~111m per 0.001 deg latitude)
    dist = haversine_meters(12.9716, 77.5946, 12.9726, 77.5946)
    assert 105 < dist < 118


def test_end_to_end_multimodal_duplicate_and_resolution_flow(test_env):
    client, _ = test_env

    # 1. Register a new citizen
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Alice Citizen",
            "email": "alice@example.com",
            "password": "Password@123",
        },
    )
    assert reg.status_code == 201, reg.text
    citizen_token = reg.json()["access_token"]
    citizen_headers = {"Authorization": f"Bearer {citizen_token}"}

    # 2. Reject empty complaint (no modalities)
    bad = client.post("/api/v1/complaints", data={"latitude": "12.97", "longitude": "77.59"}, headers=citizen_headers)
    assert bad.status_code == 400

    # 3. Submit first pothole complaint with image + urgent text + GPS
    c1_res = client.post(
        "/api/v1/complaints",
        data={
            "description_text": "Huge dangerous pothole near school causing bike accident on main road",
            "latitude": "12.971600",
            "longitude": "77.594600",
        },
        files={"image": ("pothole1.jpg", _make_jpeg_bytes(), "image/jpeg")},
        headers=citizen_headers,
    )
    assert c1_res.status_code == 202, c1_res.text
    c1_id = c1_res.json()["id"]
    c1_code = c1_res.json()["tracking_code"]

    # Check processed status
    st1 = client.get(f"/api/v1/complaints/{c1_id}/status", headers=citizen_headers)
    assert st1.status_code == 200
    body1 = st1.json()
    assert body1["processing_status"] == "completed"
    assert body1["predicted_category"] == "pothole"
    assert body1["report_count"] == 1
    assert body1["score_breakdown"]["total_score"] > 35

    # 4. Submit near-identical duplicate complaint (~11m away)
    c2_res = client.post(
        "/api/v1/complaints",
        data={
            "description_text": "Huge dangerous pothole near school causing bike accident on main road",
            "latitude": "12.971700",
            "longitude": "77.594600",
        },
        headers=citizen_headers,
    )
    assert c2_res.status_code == 202
    c2_id = c2_res.json()["id"]

    st2 = client.get(f"/api/v1/complaints/{c2_id}/status", headers=citizen_headers)
    assert st2.json()["workflow_status"] == "duplicate_linked"
    assert st2.json()["parent_complaint_id"] == c1_id

    # Verify parent report_count incremented!
    parent_after = client.get(f"/api/v1/complaints/{c1_id}", headers=citizen_headers)
    assert parent_after.json()["report_count"] == 2
    assert parent_after.json()["ai_analysis"] is not None

    # 5. Public tracking & map pins
    track = client.get(f"/api/v1/complaints/track/{c1_code}")
    assert track.status_code == 200
    pins = client.get("/api/v1/complaints/map")
    assert pins.status_code == 200
    assert len(pins.json()) == 1

    # 6. Admin assigns task to Roads staff
    admin_token = _login(client, "admin@civiceye.ai", "Admin@123")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    staff_list = client.get("/api/v1/admin/staff", headers=admin_headers).json()
    roads_staff = next(s for s in staff_list if "roads" in s["email"])

    assign = client.patch(
        f"/api/v1/admin/complaints/{c1_id}/assign",
        json={"assigned_staff_id": roads_staff["id"], "remarks": "Dispatch repair crew"},
        headers=admin_headers,
    )
    assert assign.status_code == 200
    assert assign.json()["workflow_status"] == "assigned"

    # 7. Staff starts & submits resolution proof photo
    staff_token = _login(client, "roads.staff@civiceye.ai", "Staff@123")
    staff_headers = {"Authorization": f"Bearer {staff_token}"}
    tasks = client.get("/api/v1/staff/tasks", headers=staff_headers).json()
    assert any(t["id"] == c1_id for t in tasks)

    start = client.post(f"/api/v1/staff/tasks/{c1_id}/start", headers=staff_headers)
    assert start.status_code == 200
    assert start.json()["workflow_status"] == "in_progress"

    resolve = client.post(
        f"/api/v1/staff/tasks/{c1_id}/resolve",
        data={"remarks": "Filled pothole with hot-mix asphalt."},
        files={"proof_image": ("fixed.jpg", _make_jpeg_bytes(), "image/jpeg")},
        headers=staff_headers,
    )
    assert resolve.status_code == 200
    assert resolve.json()["ai_analysis"]["resolution_verification"] is not None

    # 8. Admin closes ticket & checks analytics
    close = client.patch(
        f"/api/v1/admin/complaints/{c1_id}/status",
        json={"workflow_status": "resolved", "remarks": "Verified complete"},
        headers=admin_headers,
    )
    assert close.status_code == 200
    assert close.json()["workflow_status"] == "resolved"

    summary = client.get("/api/v1/analytics/summary", headers=admin_headers)
    assert summary.status_code == 200
    s_json = summary.json()
    assert s_json["total_complaints"] == 2
    assert s_json["duplicates_merged"] == 1
    assert s_json["resolved_complaints"] == 2  # parent + linked duplicate auto-resolved

    trends = client.get("/api/v1/analytics/trends", headers=admin_headers)
    assert trends.status_code == 200
    assert trends.json()["by_category"]["pothole"] == 2

    # 9. Notifications exist for citizen
    notes = client.get("/api/v1/notifications", headers=citizen_headers)
    assert notes.status_code == 200
    assert len(notes.json()) >= 1
