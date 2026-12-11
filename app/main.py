"""FastAPI REST service for Vision Defect Inspector."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Response, UploadFile

from app.annotator import annotate_image, image_to_base64_png, image_to_png_bytes
from app.detector import DefectDetector

app = FastAPI(
    title="Vision Defect Inspector",
    version="0.1.0",
    description="Real-time surface defect detection API with ONNX Runtime & CV fallback.",
)

_detector = DefectDetector()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": _detector.backend}


@app.post("/inspect")
async def inspect_image(file: Annotated[UploadFile, File()]) -> dict[str, object]:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    try:
        detections, latency_ms, image = _detector.detect_bytes(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    annotated = annotate_image(image, detections)
    return {
        "filename": file.filename or "upload.png",
        "backend": _detector.backend,
        "inference_ms": latency_ms,
        "defect_count": len(detections),
        "detections": [d.to_dict() for d in detections],
        "annotated_image_base64": image_to_base64_png(annotated),
    }


@app.post("/inspect/image")
async def inspect_image_png(file: Annotated[UploadFile, File()]) -> Response:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    try:
        detections, _, image = _detector.detect_bytes(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    annotated = annotate_image(image, detections)
    return Response(content=image_to_png_bytes(annotated), media_type="image/png")
