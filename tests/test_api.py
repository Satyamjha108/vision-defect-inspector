import io

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.detector import DefectDetector
from app.main import app

client = TestClient(app)


def _sample_defect_png() -> bytes:
    img = Image.new("RGB", (160, 120), color=(185, 185, 185))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 50, 125, 58], fill=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_detector_finds_synthetic_scratch() -> None:
    detector = DefectDetector()
    detections, latency_ms, _ = detector.detect_bytes(_sample_defect_png())
    assert latency_ms >= 0.0
    assert len(detections) >= 1
    assert detections[0].label == "scratch"


def test_inspect_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    png_bytes = _sample_defect_png()
    resp = client.post(
        "/inspect",
        files={"file": ("plate.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["defect_count"] >= 1
    assert body["annotated_image_base64"]

    img_resp = client.post(
        "/inspect/image",
        files={"file": ("plate.png", png_bytes, "image/png")},
    )
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
